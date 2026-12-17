"""Qa module."""

from __future__ import annotations

import gc
from pathlib import Path
import numpy as np
import torch
from .config import SPEECH_QA_MAX_ATTEMPTS, SPEECH_QA_MIN_SIMILARITY, DEFAULT_MAX_NEW_TOKENS_TRANSLATE, FINAL_QA_MAX_ATTEMPTS, TEMPO_MAX_SHIFT
from .util import log
from .translate import _load_translation_model, _generate, _retry_translation_messages
from .tts import _load_tts_model, _synthesize_text, step_synthesize
from .asr import _load_asr_model, _transcribe_audio
from .text import _text_similarity
from .track import _assemble_track


def step_speech_qa(translated: list[str], source_chunks: list[str],
                   langs: tuple[str, str], speaker: str, ref_audio: str | None,
                   translate_model_path: Path, asr_model_path: Path,
                   tts_model_paths: tuple[Path, Path], device: str, dtype,
                   verbose: bool, brief: str = "") -> tuple[list[str], list[tuple[np.ndarray, int]], list[int]]:
    """Verify synthesized audio with an ASR round-trip; retry chunks that don't match.

    Each round: every chunk's current text is synthesized, transcribed back with ASR
    (in the target language), and scored against the intended text. Chunks scoring
    below SPEECH_QA_MIN_SIMILARITY are re-translated with explicit feedback about what
    was misheard and re-synthesized, for up to SPEECH_QA_MAX_ATTEMPTS rounds.

    Models are loaded one at a time and freed before the next is needed (MPS memory).

    Returns (translated, chunk_audios, kept_indices): the (possibly improved) texts and
    the matching list of (wav, sr) tuples. Empty/failed chunks are dropped, so
    kept_indices records which original chunk positions survived — callers must use it
    to keep timings (chunk_ranges, subtitles) aligned with the returned lists.
    """
    source_lang, target_lang = langs
    n = len(translated)

    # Current state: text per chunk, and its synthesized audio (None if not synthesized).
    cur_text: list[str] = list(translated)
    cur_audio: list[tuple[np.ndarray, int] | None] = [None] * n
    heard_text: list[str] = [""] * n

    for attempt in range(1, SPEECH_QA_MAX_ATTEMPTS + 1):
        log(f"Speech QA round {attempt}/{SPEECH_QA_MAX_ATTEMPTS}: "
            f"synthesizing + verifying {n} chunk(s) ...", verbose)

        # 1) Synthesize each chunk's current text (TTS model, then free it).
        tts_model = _load_tts_model(tts_model_paths[0], tts_model_paths[1], speaker, device, dtype, verbose)
        if tts_model is None:
            log("  WARNING: TTS model failed to load — skipping speech QA", verbose)
            break
        try:
            for i, text in enumerate(cur_text):
                if not text.strip():
                    continue
                log(f"  [chunk {i+1}/{n}] synthesizing ...", verbose)
                cur_audio[i] = _synthesize_text(tts_model, text, speaker, target_lang,
                                                ref_audio, verbose)
        finally:
            del tts_model
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

        # 2) Transcribe each synthesized chunk back (ASR model, then free it).
        asr_model = _load_asr_model(asr_model_path, device, dtype, verbose)
        if asr_model is None:
            log("  WARNING: ASR model failed to load — skipping verification", verbose)
            break
        try:
            for i, (text, audio) in enumerate(zip(cur_text, cur_audio)):
                if not text.strip() or audio is None:
                    continue
                log(f"  [chunk {i+1}/{n}] transcribing ...", verbose)
                heard = _transcribe_audio(asr_model, audio[0], audio[1], target_lang, verbose)
                heard_text[i] = heard
                log(f"    ASR heard: {heard[:120]!r}", verbose)
        finally:
            del asr_model
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

        # 3) Score each chunk: intended text vs. what was actually heard.
        failed: list[int] = []
        for i, (text, heard) in enumerate(zip(cur_text, heard_text)):
            if not text.strip():
                continue
            score = _text_similarity(text, heard) if heard else 0.0
            log(f"  [chunk {i+1}/{n}] round-trip similarity: {score:.2f}", verbose)
            if score < SPEECH_QA_MIN_SIMILARITY:
                failed.append(i)

        if not failed:
            log("Speech QA: all chunks verified", verbose)
            break

        if attempt >= SPEECH_QA_MAX_ATTEMPTS:
            log(f"Speech QA: {len(failed)} chunk(s) still failing after "
                f"{SPEECH_QA_MAX_ATTEMPTS} rounds — using best effort", verbose)
            break

        # 4) Re-translate the failed chunks with feedback about what was misheard.
        log(f"Speech QA round {attempt}: {len(failed)} chunk(s) failed, "
            f"re-translating with feedback ...", verbose)
        trans_model, trans_tok = _load_translation_model(translate_model_path, device, dtype, verbose)
        if trans_model is None:
            log("  WARNING: translation model failed to load — keeping previous text", verbose)
            break
        try:
            for i in failed:
                messages = _retry_translation_messages(source_chunks[i], source_lang,
                                                       target_lang, heard_text[i], brief)
                retry = _generate(trans_model, trans_tok, messages, device,
                                  DEFAULT_MAX_NEW_TOKENS_TRANSLATE)
                if retry and retry.strip():
                    cur_text[i] = retry.strip()
                    cur_audio[i] = None  # force re-synthesis in the next round
                else:
                    log(f"  WARNING: re-translation produced no new text for chunk {i+1}, "
                        "keeping previous", verbose)
        finally:
            del trans_model
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

    # Drop chunks that produced no audio at all; report which originals survived.
    kept_idx = [i for i in range(n) if cur_audio[i] is not None]
    out_text = [cur_text[i] for i in kept_idx]
    out_audios = [cur_audio[i] for i in kept_idx]
    log(f"Speech QA: {len(out_text)}/{n} chunk(s) verified", verbose)
    return out_text, out_audios, kept_idx

def step_track_qa(
    full_wav: np.ndarray,
    sr: int,
    chunk_audios: list,
    translated: list[str],
    source_chunks: list[str],
    chunk_ranges: list[tuple[float, float]],
    langs: tuple[str, str],
    speaker: str,
    ref_audio: str | None,
    total_duration: float,
    use_phrase_level: bool,
    translate_model_path: Path,
    asr_model_path: Path,
    tts_model_paths: tuple[Path, Path],
    device: str,
    dtype,
    verbose: bool,
    brief: str = "",
    tempo_match: bool = True,
    max_tempo_shift: float = TEMPO_MAX_SHIFT,
) -> tuple[np.ndarray, int, list[str], list[tuple[float, float]], bool]:
    """Verify the assembled translated track with an ASR round-trip; retry chunks that don't match.

    Each round, every chunk's time window is transcribed back with ASR from the
    assembled track and scored against the intended text. Chunks scoring below
    SPEECH_QA_MIN_SIMILARITY are re-translated with feedback about what was heard,
    re-synthesized, and the track is rebuilt. Models are loaded one at a time and
    freed before the next is needed (MPS memory).

    Returns (full_wav, sr, translated, chunk_ranges, all_passed): the final assembled
    track, the (possibly improved) texts and timings, and whether every chunk passed
    verification.
    """
    source_lang, target_lang = langs
    n = len(translated)
    all_passed = False

    for attempt in range(1, FINAL_QA_MAX_ATTEMPTS + 1):
        log(f"Track QA round {attempt}/{FINAL_QA_MAX_ATTEMPTS}: "
            f"transcribing assembled track ({n} chunk window(s)) ...", verbose)

        # 1) Transcribe each chunk's window from the assembled track.
        asr_model = _load_asr_model(asr_model_path, device, dtype, verbose)
        if asr_model is None:
            log("  WARNING: ASR model failed to load — skipping track QA", verbose)
            break
        heard_text: list[str] = [""] * n
        try:
            for i, (text, (start, end)) in enumerate(zip(translated, chunk_ranges)):
                if not text.strip():
                    continue
                s = int(round(start * sr))
                e = min(int(round(end * sr)), len(full_wav))
                if e <= s:
                    log(f"  [chunk {i+1}/{n}] window is empty, skipping", verbose)
                    continue
                log(f"  [chunk {i+1}/{n}] transcribing {end - start:.2f}s window "
                    f"({start:.2f}s -> {end:.2f}s) ...", verbose)
                heard_text[i] = _transcribe_audio(
                    asr_model, np.asarray(full_wav[s:e], dtype=np.float32), sr,
                    target_lang, verbose)
                log(f"    ASR heard: {heard_text[i][:120]!r}", verbose)
        finally:
            del asr_model
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

        # 2) Score each chunk: intended text vs. what was actually heard.
        failed: list[int] = []
        for i, (text, heard) in enumerate(zip(translated, heard_text)):
            if not text.strip():
                continue
            score = _text_similarity(text, heard) if heard else 0.0
            log(f"  [chunk {i+1}/{n}] round-trip similarity: {score:.2f}", verbose)
            if score < SPEECH_QA_MIN_SIMILARITY:
                failed.append(i)

        if not failed:
            log("Track QA: all chunks verified", verbose)
            all_passed = True
            break

        if attempt >= FINAL_QA_MAX_ATTEMPTS:
            log(f"Track QA: {len(failed)} chunk(s) still failing after "
                f"{FINAL_QA_MAX_ATTEMPTS} rounds — using best effort", verbose)
            break

        # 3) Re-translate the failed chunks with feedback about what was heard,
        #    re-synthesize them, and rebuild the track.
        log(f"Track QA round {attempt}: {len(failed)} chunk(s) failed, "
            f"re-translating with feedback ...", verbose)
        trans_model, trans_tok = _load_translation_model(translate_model_path, device, dtype, verbose)
        if trans_model is None:
            log("  WARNING: translation model failed to load — keeping previous text", verbose)
            break
        retry_text: dict[int, str] = {}
        try:
            for i in failed:
                messages = _retry_translation_messages(source_chunks[i], source_lang,
                                                         target_lang, heard_text[i], brief)
                retry = _generate(trans_model, trans_tok, messages, device,
                                  DEFAULT_MAX_NEW_TOKENS_TRANSLATE)
                if retry and retry.strip():
                    retry_text[i] = retry.strip()
                else:
                    log(f"  WARNING: re-translation produced no new text for chunk {i+1}, "
                        "keeping previous", verbose)
        finally:
            del trans_model
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

        # Re-synthesize the failed chunks with the updated text and rebuild the track.
        # Text and audio are only committed together, so a failed re-synthesis
        # never leaves the track out of sync with the sidecars.
        tts_model = _load_tts_model(tts_model_paths[0], tts_model_paths[1], speaker, device, dtype, verbose)
        if tts_model is None:
            log("  WARNING: TTS model failed to load — keeping previous audio", verbose)
            break
        try:
            for i in failed:
                new_text = retry_text.get(i, translated[i])
                log(f"  [chunk {i+1}/{n}] re-synthesizing ...", verbose)
                results = step_synthesize(tts_model, [new_text], speaker, target_lang,
                                          verbose, ref_audio=ref_audio,
                                          use_phrase_level=use_phrase_level)
                if results:
                    translated[i] = new_text
                    chunk_audios[i] = results[0]
                else:
                    log(f"  WARNING: re-synthesis produced no audio for chunk {i+1}, "
                        "keeping previous", verbose)
        finally:
            del tts_model
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

        # Rebuild the track from the (updated) chunk audio, following source timing.
        full_wav, sr = _assemble_track(chunk_audios, translated,
                                        chunk_ranges, total_duration, verbose,
                                        tempo_match=tempo_match,
                                        max_tempo_shift=max_tempo_shift)

    return full_wav, sr, translated, chunk_ranges, all_passed


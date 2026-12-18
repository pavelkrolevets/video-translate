"""Qa module: synthesize, verify (ASR round-trip) and fit dub units; verify the track."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .config import (SPEECH_QA_MAX_ATTEMPTS, SPEECH_QA_MIN_SIMILARITY, DEFAULT_MAX_NEW_TOKENS_TRANSLATE,
                     FINAL_QA_MAX_ATTEMPTS, TEMPO_MAX_SHIFT, FIT_COMFORT_SPEED, FIT_MAX_ROUNDS,
                     FAST_PACE_INSTRUCT, FIT_CONDENSE_SPEED, CONDENSE_MIN_KEEP, CONDENSE_MIN_SIMILARITY)
from .util import log
from .translate import (_load_translation_model, _generate, _retry_translation_messages,
                        _condense_messages, _embedding_similarity)
from .tts import _load_tts_model, synthesize_units
from .asr import _load_asr_model, _transcribe_audio
from .text import _text_similarity


def _release() -> None:
    """Collect dropped models and empty the device cache.

    Models are loaded one at a time: callers `del` their own model variables first
    (a `del` inside a helper would only drop the helper's reference), then call this
    so the next model has the memory.
    """
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def step_speech_qa(translated: list[str], source_chunks: list[str],
                   langs: tuple[str, str], speaker: str, ref_audio: str | None,
                   translate_model_path: Path, asr_model_path: Path,
                   tts_model_paths: tuple[Path, Path], device: str, dtype,
                   verbose: bool, brief: str = "",
                   slots: list[float] | None = None, verify: bool = True,
                   fast_instruct: str | None = FAST_PACE_INSTRUCT, phrase_level: bool = True,
                   max_tempo_shift: float = TEMPO_MAX_SHIFT,
                   ) -> tuple[list[str], list[tuple[np.ndarray, int]], list[int], list[dict]]:
    """Synthesize each unit, verify it, and fit it into its time slot; retry what fails.

    Round 1 synthesizes every unit (batched). With `slots` (seconds available per
    unit, i.e. until the next unit starts), a unit that would need more than
    FIT_COMFORT_SPEED is re-synthesized right away with the fast-pace instruction
    (named speakers only). With `verify`, every unit is transcribed back with ASR and
    scored against its text.

    Then the translator fixes what failed: misheard units are re-translated with
    feedback (capped at their current length, or at their fit target), and units
    still too long at the max speed-up (1 + max_tempo_shift) are condensed to fit at
    FIT_COMFORT_SPEED - measured on the synthesized audio, not estimated from
    character counts. Later rounds redo only those units, up to FIT_MAX_ROUNDS
    condensations. Every unit ends with its best version: heard correctly first, then
    fitting its slot, then the least overflow.

    Models are loaded one at a time and freed before the next is needed (MPS memory).

    Returns (texts, audios, kept_indices, meta): units that produced no audio are
    dropped, so kept_indices maps the returned lists back to the input positions;
    meta[k] describes returned unit k: {"fast", "natural", "condensed", "similarity"}.
    """
    source_lang, target_lang = langs
    n = len(translated)
    max_speedup = 1.0 + max(0.0, max_tempo_shift)
    comfort = min(FIT_COMFORT_SPEED, max_speedup)   # above this, try the fast pace
    condense_speed = min(FIT_CONDENSE_SPEED, max_speedup)   # condense to fit at this speed
    clone = str(speaker).strip().lower() == "clone"
    can_fast = bool(slots) and bool(fast_instruct) and not clone

    cur_text: list[str] = list(translated)
    cur_audio: list[tuple[np.ndarray, int] | None] = [None] * n
    cur_fast = [False] * n
    heard = [""] * n
    condensed = [0] * n
    # Best version per unit: (key, text, audio, fast, similarity, condensed)
    best: list[tuple | None] = [None] * n
    rounds = (1 + FIT_MAX_ROUNDS) if slots else (SPEECH_QA_MAX_ATTEMPTS if verify else 1)
    todo = [i for i in range(n) if cur_text[i].strip()]

    def dur(i: int) -> float:
        return len(cur_audio[i][0]) / cur_audio[i][1] if cur_audio[i] is not None else 0.0

    def need(i: int) -> float:
        """Speed-up the unit would need to fit its slot (1.0 when no slots are given)."""
        return dur(i) / max(0.25, slots[i]) if slots else 1.0

    for attempt in range(1, rounds + 1):
        what = ("synthesizing + verifying" if verify else "synthesizing") + (" + fitting" if slots else "")
        log(f"Speech QA round {attempt}/{rounds}: {what} {len(todo)} unit(s) ...", verbose)

        # 1) Synthesize the pending units (TTS model, then free it).
        tts_model = _load_tts_model(tts_model_paths[0], tts_model_paths[1], speaker, device, dtype, verbose)
        if tts_model is None:
            log("  WARNING: TTS model failed to load — skipping speech QA", verbose)
            break
        try:
            results = synthesize_units(tts_model, [cur_text[i] for i in todo], speaker, target_lang,
                                       ref_audio, instructs=[fast_instruct if cur_fast[i] else ""
                                                             for i in todo],
                                       phrase_level=phrase_level, verbose=verbose)
            for i, res in zip(todo, results):
                cur_audio[i] = res
            if can_fast:
                refast = [i for i in todo
                          if cur_audio[i] is not None and not cur_fast[i] and need(i) > comfort]
                if refast:
                    log(f"  {len(refast)} unit(s) need more than x{comfort:.2f} to fit: "
                        "re-synthesizing at a fast pace ...", verbose)
                    results = synthesize_units(tts_model, [cur_text[i] for i in refast], speaker,
                                               target_lang, ref_audio, instructs=[fast_instruct] * len(refast),
                                               phrase_level=phrase_level, verbose=verbose)
                    for i, res in zip(refast, results):
                        if res is not None and len(res[0]) / res[1] < dur(i):
                            cur_audio[i] = res
                            cur_fast[i] = True
            if slots:
                # TTS durations vary by up to ~20% between samples of the same text, so a
                # unit that is still too long gets one more rendition before anything is
                # condensed; the shorter one is kept.
                again = [i for i in todo if cur_audio[i] is not None and need(i) > max_speedup]
                if again:
                    log(f"  {len(again)} unit(s) still too long: trying another rendition ...", verbose)
                    results = synthesize_units(tts_model, [cur_text[i] for i in again], speaker,
                                               target_lang, ref_audio,
                                               instructs=[fast_instruct if cur_fast[i] else "" for i in again],
                                               phrase_level=phrase_level, verbose=verbose)
                    for i, res in zip(again, results):
                        if res is not None and len(res[0]) / res[1] < dur(i):
                            cur_audio[i] = res
        finally:
            del tts_model
            _release()

        # 2) Transcribe the pending units back (ASR model, then free it).
        sims: dict[int, float] = {}
        if verify:
            asr_model = _load_asr_model(asr_model_path, device, dtype, verbose)
            if asr_model is None:
                log("  WARNING: ASR model failed to load — skipping verification this round", verbose)
            else:
                try:
                    for i in todo:
                        if cur_audio[i] is None:
                            continue
                        log(f"  [chunk {i+1}/{n}] transcribing ...", verbose)
                        heard[i] = _transcribe_audio(asr_model, cur_audio[i][0], cur_audio[i][1],
                                                     target_lang, verbose)
                        log(f"    ASR heard: {heard[i][:120]!r}", verbose)
                finally:
                    del asr_model
                    _release()
                for i in todo:
                    if cur_audio[i] is not None:
                        sims[i] = _text_similarity(cur_text[i], heard[i]) if heard[i] else 0.0

        # 3) Score: heard correctly? fits its slot? Keep each unit's best version.
        misheard: list[int] = []
        too_long: list[int] = []
        for i in todo:
            if cur_audio[i] is None:
                continue
            sim = sims.get(i)
            if sim is not None:
                log(f"  [chunk {i+1}/{n}] round-trip similarity: {sim:.2f}", verbose)
            asr_ok = sim is None or sim >= SPEECH_QA_MIN_SIMILARITY
            fits = need(i) <= max_speedup
            key = (asr_ok, fits, -max(0.0, need(i) - max_speedup), sim if sim is not None else 1.0)
            if best[i] is None or key > best[i][0]:
                best[i] = (key, cur_text[i], cur_audio[i], cur_fast[i], sim, condensed[i])
            if not asr_ok:
                misheard.append(i)
            elif not fits:
                too_long.append(i)
        if slots:
            log(f"  {len(too_long)} unit(s) still too long for their slot at x{max_speedup:.2f}"
                f" ({sum(cur_fast[i] for i in todo)} at fast pace)", verbose)

        if not misheard and not too_long:
            log("Speech QA: all pending units verified", verbose)
            break
        if attempt >= rounds:
            log(f"Speech QA: {len(misheard)} misheard and {len(too_long)} too-long unit(s) left after "
                f"{rounds} rounds — keeping their best version", verbose)
            break

        # 4) Re-translate misheard units, condense too-long ones (translator, then free it).
        log(f"Speech QA round {attempt}: {len(misheard)} misheard, {len(too_long)} too long — "
            "re-translating / condensing ...", verbose)
        trans_model, trans_tok = _load_translation_model(translate_model_path, device, dtype, verbose)
        if trans_model is None:
            log("  WARNING: translation model failed to load — keeping previous text", verbose)
            break
        misheard_set = set(misheard)
        todo = []
        try:
            for i in misheard + too_long:
                current = cur_text[i]
                target = len(current)
                if slots and need(i) > condense_speed:
                    # Gradual: never ask for more than (1 - CONDENSE_MIN_KEEP) less per round.
                    target = max(int(len(current) * CONDENSE_MIN_KEEP),
                                 int(len(current) * condense_speed / need(i) * 0.95))
                if i in misheard_set:
                    messages = _retry_translation_messages(source_chunks[i], source_lang, target_lang,
                                                           heard[i], brief, max_chars=target)
                else:
                    messages = _condense_messages(source_chunks[i], current, target, source_lang,
                                                  target_lang, brief)
                new = (_generate(trans_model, trans_tok, messages, device,
                                 DEFAULT_MAX_NEW_TOKENS_TRANSLATE) or "").strip()
                usable = bool(new) and new != current.strip() and (
                    i in misheard_set or 0.5 * target <= len(new) < len(current))
                if usable and i not in misheard_set:
                    # Reject garbled condensations (meaning drifted away from the source).
                    sem = _embedding_similarity(source_chunks[i], new)
                    if sem is not None and sem < CONDENSE_MIN_SIMILARITY:
                        log(f"  [chunk {i+1}/{n}] condensed line rejected (similarity {sem:.2f}): "
                            f"{new[:80]!r}", verbose)
                        usable = False
                if usable:
                    log(f"  [chunk {i+1}/{n}] {'re-translated' if i in misheard_set else 'condensed'}: "
                        f"{len(current)} -> {len(new)} chars (target {target})", verbose)
                    cur_text[i] = new
                    cur_audio[i] = None  # force re-synthesis in the next round
                    if i not in misheard_set:
                        condensed[i] += 1
                    todo.append(i)
                else:
                    log(f"  WARNING: no usable new text for chunk {i+1}, keeping previous", verbose)
        finally:
            del trans_model, trans_tok
            _release()
        if not todo:
            break

    # Each unit's best version; units never verified (e.g. ASR failed) keep their audio.
    passed = 0
    meta: list[dict | None] = [None] * n
    for i in range(n):
        if best[i] is not None:
            key, text, audio, fast, sim, cnd = best[i]
            cur_text[i], cur_audio[i] = text, audio
            passed += bool(key[0] and key[1])
            meta[i] = {"fast": fast, "natural": len(audio[0]) / audio[1], "condensed": cnd,
                       "similarity": sim}
        elif cur_audio[i] is not None:
            meta[i] = {"fast": cur_fast[i], "natural": dur(i), "condensed": condensed[i],
                       "similarity": None}
    kept_idx = [i for i in range(n) if cur_audio[i] is not None]
    log(f"Speech QA: {passed}/{n} unit(s) {'verified' if verify else 'synthesized'}"
        f"{' and fitting' if slots else ''}, {len(kept_idx) - passed} kept as best effort", verbose)
    return ([cur_text[i] for i in kept_idx], [cur_audio[i] for i in kept_idx], kept_idx,
            [meta[i] for i in kept_idx])


def step_track_qa(
    full_wav: np.ndarray,
    sr: int,
    chunk_audios: list,
    translated: list[str],
    source_chunks: list[str],
    placements: list[dict],
    langs: tuple[str, str],
    speaker: str,
    ref_audio: str | None,
    assemble: Callable[[list], tuple[np.ndarray, int, list[dict]]],
    translate_model_path: Path,
    asr_model_path: Path,
    tts_model_paths: tuple[Path, Path],
    device: str,
    dtype,
    verbose: bool,
    brief: str = "",
    fast_flags: list[bool] | None = None,
    fast_instruct: str | None = FAST_PACE_INSTRUCT,
    phrase_level: bool = True,
    slots: list[float] | None = None,
    max_tempo_shift: float = TEMPO_MAX_SHIFT,
) -> tuple[np.ndarray, int, list[str], list[dict], bool]:
    """Verify the assembled track with an ASR round-trip; retry units that don't match.

    A retry must not undo the fit from step_speech_qa: a re-translation longer than
    the current line is rejected, and with `slots`, new audio that would need more
    than x(1 + max_tempo_shift) where the old audio did not is discarded.

    Each round transcribes every unit where it actually plays on the timeline
    (`placements`: start/end after pushes and tempo changes - not the source window,
    which would miss a unit's tail) and scores it against the intended text. Failing
    units are re-translated with feedback, capped at their current length so a retry
    cannot outgrow its slot, re-synthesized at the unit's pace, and the track is
    rebuilt with `assemble(chunk_audios) -> (track, sr, placements)`. Models are
    loaded one at a time and freed before the next is needed (MPS memory).

    Returns (full_wav, sr, translated, placements, all_passed).
    """
    source_lang, target_lang = langs
    n = len(translated)
    all_passed = False
    fast_flags = fast_flags or [False] * n

    for attempt in range(1, FINAL_QA_MAX_ATTEMPTS + 1):
        log(f"Track QA round {attempt}/{FINAL_QA_MAX_ATTEMPTS}: "
            f"transcribing assembled track ({n} unit window(s)) ...", verbose)

        # 1) Transcribe each unit where it plays in the assembled track.
        asr_model = _load_asr_model(asr_model_path, device, dtype, verbose)
        if asr_model is None:
            log("  WARNING: ASR model failed to load — skipping track QA", verbose)
            break
        heard_text: list[str] = [""] * n
        try:
            for i, (text, p) in enumerate(zip(translated, placements)):
                if not text.strip():
                    continue
                s = max(0, int(round((p["start"] - 0.05) * sr)))
                e = min(int(round((p["end"] + 0.1) * sr)), len(full_wav))
                if e <= s:
                    log(f"  [chunk {i+1}/{n}] window is empty, skipping", verbose)
                    continue
                log(f"  [chunk {i+1}/{n}] transcribing {p['end'] - p['start']:.2f}s window "
                    f"({p['start']:.2f}s -> {p['end']:.2f}s) ...", verbose)
                heard_text[i] = _transcribe_audio(
                    asr_model, np.asarray(full_wav[s:e], dtype=np.float32), sr, target_lang, verbose)
                log(f"    ASR heard: {heard_text[i][:120]!r}", verbose)
        finally:
            del asr_model
            _release()

        # 2) Score each unit: intended text vs. what was actually heard.
        failed: list[int] = []
        for i, (text, heard) in enumerate(zip(translated, heard_text)):
            if not text.strip():
                continue
            score = _text_similarity(text, heard) if heard else 0.0
            log(f"  [chunk {i+1}/{n}] round-trip similarity: {score:.2f}", verbose)
            if score < SPEECH_QA_MIN_SIMILARITY:
                failed.append(i)

        if not failed:
            log("Track QA: all units verified", verbose)
            all_passed = True
            break
        if attempt >= FINAL_QA_MAX_ATTEMPTS:
            log(f"Track QA: {len(failed)} unit(s) still failing after "
                f"{FINAL_QA_MAX_ATTEMPTS} rounds — using best effort", verbose)
            break

        # 3) Re-translate failing units (no longer than now), re-synthesize, rebuild.
        log(f"Track QA round {attempt}: {len(failed)} unit(s) failed, "
            f"re-translating with feedback ...", verbose)
        trans_model, trans_tok = _load_translation_model(translate_model_path, device, dtype, verbose)
        if trans_model is None:
            log("  WARNING: translation model failed to load — keeping previous text", verbose)
            break
        retry_text: dict[int, str] = {}
        try:
            for i in failed:
                messages = _retry_translation_messages(source_chunks[i], source_lang, target_lang,
                                                       heard_text[i], brief, max_chars=len(translated[i]))
                retry = (_generate(trans_model, trans_tok, messages, device,
                                   DEFAULT_MAX_NEW_TOKENS_TRANSLATE) or "").strip()
                if retry and retry != translated[i].strip() and len(retry) > 1.1 * len(translated[i]):
                    log(f"  [chunk {i+1}/{n}] re-translation is longer than the fitted line "
                        f"({len(retry)} > {len(translated[i])} chars), keeping previous", verbose)
                elif retry and retry != translated[i].strip():
                    retry_text[i] = retry
                else:
                    log(f"  WARNING: re-translation produced no new text for chunk {i+1}, "
                        "keeping previous", verbose)
        finally:
            del trans_model, trans_tok
            _release()
        if not retry_text:
            break

        tts_model = _load_tts_model(tts_model_paths[0], tts_model_paths[1], speaker, device, dtype, verbose)
        if tts_model is None:
            log("  WARNING: TTS model failed to load — keeping previous audio", verbose)
            break
        try:
            idx = list(retry_text)
            results = synthesize_units(tts_model, [retry_text[i] for i in idx], speaker, target_lang,
                                       ref_audio, instructs=[fast_instruct if fast_flags[i] else ""
                                                             for i in idx],
                                       phrase_level=phrase_level, verbose=verbose)
            max_speedup = 1.0 + max(0.0, max_tempo_shift)
            for i, res in zip(idx, results):
                # Text and audio are committed together, so the sidecars never drift
                # out of sync with the track.
                if res is not None and slots and i < len(slots) and chunk_audios[i] is not None:
                    new_need = len(res[0]) / res[1] / max(0.25, slots[i])
                    old_need = len(chunk_audios[i][0]) / chunk_audios[i][1] / max(0.25, slots[i])
                    if new_need > max(max_speedup, old_need):
                        log(f"  [chunk {i+1}/{n}] new audio would not fit its slot "
                            f"(x{new_need:.2f}), keeping previous", verbose)
                        continue
                if res is not None:
                    log(f"  [chunk {i+1}/{n}] re-synthesized", verbose)
                    translated[i] = retry_text[i]
                    chunk_audios[i] = res
                else:
                    log(f"  WARNING: re-synthesis produced no audio for chunk {i+1}, "
                        "keeping previous", verbose)
        finally:
            del tts_model
            _release()

        full_wav, sr, placements = assemble(chunk_audios)

    return full_wav, sr, translated, placements, all_passed

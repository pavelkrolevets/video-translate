"""Tts module."""

from __future__ import annotations

import gc
from pathlib import Path
import numpy as np
from qwen_tts import Qwen3TTSModel
from .config import DEFAULT_TTS_SR
from .util import log
from .text import _split_into_phrases, _split_by_comma


def _tts_generate(tts_model, text: str, speaker: str, language: str,
                  ref_audio: str | None, use_clone: bool) -> tuple[np.ndarray | None, int]:
    """Call the Qwen3-TTS model to synthesize one text, returning (wav, sr) or (None, 0).

    Uses generate_voice_clone (with the reference audio) when `use_clone`, otherwise
    generate_custom_voice with the named speaker.
    """
    if use_clone:
        results, srate = tts_model.generate_voice_clone(
            text=[text], language=[language], ref_audio=ref_audio,
            x_vector_only_mode=True, non_streaming_mode=True,
        )
    else:
        results, srate = tts_model.generate_custom_voice(
            text=[text], speaker=[speaker], language=[language], non_streaming_mode=True,
        )
    if results:
        return np.asarray(results[0], dtype=np.float32), srate
    return None, 0

def step_synthesize(tts_model, translated_chunks, speaker, language, verbose,
                   ref_audio: str | None = None, use_phrase_level: bool = True,
                   max_phrase_chars: int = 120) -> list[tuple[np.ndarray, int]]:
    """Synthesize each translated chunk, optionally at phrase level.
    
    When `use_phrase_level` is True, each chunk is split into phrases and each
    phrase is synthesized separately. This produces more natural prosody than
    synthesizing a long block of text.
    
    When `speaker == "Clone"`, uses the Base model's generate_voice_clone with the
    original track as reference (copies voice tone from the original speech).
    Otherwise uses generate_custom_voice with the named speaker.
    
    Returns a list of (wav, sr) tuples, one per non-empty chunk.
    """
    clone = str(speaker).strip().lower() == "clone"
    if clone and ref_audio is None:
        raise RuntimeError("Clone mode requires the reference audio (original track).")
    
    mode = "phrase-level" if use_phrase_level else "chunk-level"
    log(f"Synthesizing {len(translated_chunks)} chunk(s) ({mode}, Qwen3-TTS, {'clone' if clone else 'custom voice'}) ...", verbose)
    
    out: list[tuple[np.ndarray, int]] = []
    for i, text in enumerate(translated_chunks):
        if not text.strip():
            log(f"  [{i+1}/{len(translated_chunks)}] (skipping empty chunk)", verbose)
            continue
        
        if use_phrase_level:
            # Split into phrases, synthesize each separately, then join the phrase
            # clips back into a single per-chunk clip so callers always see a 1:1
            # chunk -> audio correspondence.
            phrases = _split_into_phrases(text, max_phrase_chars)
            log(f"  [{i+1}/{len(translated_chunks)}] synthesizing ({len(text)} chars, {len(phrases)} phrase(s)) ...", verbose)
            
            chunk_clips: list[np.ndarray] = []
            chunk_sr = 0
            for j, phrase in enumerate(phrases):
                if not phrase.strip():
                    continue
                phrase_preview = phrase[:40]
                log(f"    [phrase {j+1}/{len(phrases)}] {phrase_preview} ({len(phrase)} chars)", verbose)
                
                # Synthesize this phrase
                wav, srate = _tts_generate(tts_model, phrase, speaker, language, ref_audio, clone)
                if wav is not None:
                    chunk_clips.append(wav)
                    chunk_sr = srate
            
            if chunk_clips:
                # Join phrases with a short gap so words don't run together.
                gap = np.zeros(int(0.12 * chunk_sr), dtype=np.float32)
                parts: list[np.ndarray] = []
                for k, clip in enumerate(chunk_clips):
                    if k:
                        parts.append(gap)
                    parts.append(clip)
                out.append((np.concatenate(parts), chunk_sr))
        else:
            # Original chunk-level synthesis
            log(f"  [{i+1}/{len(translated_chunks)}] synthesizing ({len(text)} chars)...", verbose)
            wav, srate = _tts_generate(tts_model, text, speaker, language, ref_audio, clone)
            if wav is not None:
                out.append((wav, srate))
    
    if not out:
        raise RuntimeError("TTS produced no audio.")
    total = sum(len(w) for w, _ in out)
    log(f"  synthesized {len(out)} clip(s) -> {total/out[0][1]:.2f}s @ {out[0][1]} Hz", verbose)
    return out

def _synthesize_text(tts_model, text: str, speaker: str, language: str,
                     ref_audio: str | None, verbose: bool) -> tuple[np.ndarray, int] | None:
    """Synthesize one text string to a (wav, sr) tuple, or None if the model failed."""
    try:
        use_clone = speaker.strip().lower() == "clone" and ref_audio
        wav, sr = _tts_generate(tts_model, text, speaker, language, ref_audio, use_clone)
        if wav is not None:
            return (wav, sr)
    except Exception as e:  # noqa: BLE001
        log(f"    WARNING: TTS synthesis failed: {e}", verbose)
    return None

def _load_tts_model(custom_path: Path, base_path: Path, speaker: str, device: str, dtype,
                    verbose: bool = True):
    """Load the TTS model (Base for Clone, CustomVoice otherwise), or None on failure."""
    try:
        if speaker.strip().lower() == "clone" and base_path is not None:
            return Qwen3TTSModel.from_pretrained(str(base_path), device_map=device, dtype=dtype)
        return Qwen3TTSModel.from_pretrained(str(custom_path), device_map=device, dtype=dtype)
    except Exception as e:  # noqa: BLE001
        log(f"  WARNING: could not load TTS model: {e}", verbose)
        return None


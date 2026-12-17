"""Asr module."""

from __future__ import annotations

import gc
from pathlib import Path
import numpy as np
from qwen_asr import Qwen3ASRModel
from .util import log


def step_transcribe(asr_model, audio_path: Path, verbose: bool):
    """Transcribe audio and align it to word-level timestamps.

    Returns the ASRTranscription for the (single) sample.
    """
    log("Transcribing audio (Qwen3-ASR + forced aligner) ...", verbose)
    results = asr_model.transcribe(str(audio_path), return_time_stamps=True)
    if not results:
        raise RuntimeError("ASR returned no results.")
    res = results[0]
    items = res.time_stamps.items if res.time_stamps is not None else []
    log(f"  ASR language={res.language!r} text_len={len(res.text)}", verbose)
    log(f"  Aligned {len(items)} token(s)", verbose)
    if verbose and items:
        first = items[0]
        last = items[-1]
        log(f"  Timing range: {first.start_time:.2f}s -> {last.end_time:.2f}s", verbose)
    return res

def _word_timings_from_asr(asr_result) -> list[tuple[str, float, float]]:
    """Extract (word, start, end) tuples from an ASR result's timestamps."""
    stamps = asr_result.time_stamps
    items = stamps.items if stamps is not None else None
    if not items:
        return []
    return [(it.text, it.start_time, it.end_time) for it in items]

def _transcribe_audio(asr_model, wav: np.ndarray, sr: int, language: str, verbose: bool) -> str:
    """Transcribe a synthesized chunk with the ASR model (no alignment), returning the text."""
    # transcribe() returns one ASRTranscription per input audio; a single
    # (wav, sr) tuple yields a one-element list.
    results = asr_model.transcribe((wav, sr), language=language)
    if not results:
        return ""
    return (results[0].text or "").strip()

def _load_asr_model(model_path: Path, device: str, dtype, verbose: bool = True):
    """Load the ASR model (no forced aligner — the QA loop only needs text)."""
    try:
        return Qwen3ASRModel.from_pretrained(str(model_path), device_map=device, dtype=dtype)
    except Exception as e:  # noqa: BLE001
        log(f"  WARNING: could not load ASR model: {e}", verbose)
        return None


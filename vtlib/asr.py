"""Asr module."""

from __future__ import annotations

import gc
from pathlib import Path
import numpy as np
from qwen_asr import Qwen3ASRModel
from qwen_asr.inference.utils import SUPPORTED_LANGUAGES, normalize_language_name
from .config import ASR_MAX_NEW_TOKENS, ASR_VERIFY_BATCH_SIZE
from .util import log


def normalize_source_language(name: str) -> str:
    """Canonicalize a user-supplied source-language name ('english' -> 'English')
    and validate it against the languages Qwen3-ASR supports.

    Raises ValueError (listing the supported languages) when unsupported.
    """
    canonical = normalize_language_name(name)
    if canonical not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Unsupported source language {name!r}. "
                         f"Supported: {', '.join(SUPPORTED_LANGUAGES)}")
    return canonical


def _fix_chunk_glue(text: str) -> str:
    """Re-insert the space qwen_asr drops when it joins per-chunk transcripts.

    Long audio is transcribed in chunks whose texts are concatenated with "", which
    glues the chunk boundary ("...electricity arrived,The oil lamps..."). Only
    punctuation between a lowercase letter/digit and an uppercase letter is split,
    so abbreviations ("U.S.A.") and decimals ("3.5") are left alone.
    """
    out: list[str] = []
    last = len(text) - 1
    for i, ch in enumerate(text):
        out.append(ch)
        if (ch in ".!?,;:" and 0 < i < last
                and (text[i - 1].islower() or text[i - 1].isdigit()) and text[i + 1].isupper()):
            out.append(" ")
    return "".join(out)


def step_transcribe(asr_model, audio_path: Path, verbose: bool,
                    language: str | None = None):
    """Transcribe audio and align it to word-level timestamps.

    `language` forces the spoken language (Qwen3-ASR then transcribes in that
    language only); None keeps the model's auto-detection.

    Returns the ASRTranscription for the (single) sample.
    """
    log("Transcribing audio (Qwen3-ASR + forced aligner) ...", verbose)
    results = asr_model.transcribe(str(audio_path), return_time_stamps=True,
                                   language=language)
    if not results:
        raise RuntimeError("ASR returned no results.")
    res = results[0]
    res.text = _fix_chunk_glue(res.text or "")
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

# Longest single piece handed to transcribe() by _transcribe_audio. The
# library splits inputs at 1200 s and then batches those chunks by
# max_inference_batch_size (32 by default), materializing a
# vocab x (batch * positions) logits matrix that MPS rejects once it
# exceeds ~2^31 elements (the same failure as the aligner batching).
# One <=300 s piece is a single internal chunk (~500M elements), so the
# batch size never multiplies it.
_LONG_AUDIO_CHUNK_SECONDS = 300.0


def _transcribe_audio(asr_model, wav: np.ndarray, sr: int, language: str, verbose: bool) -> str:
    """Transcribe a synthesized chunk with the ASR model (no alignment), returning the text."""
    # transcribe() returns one ASRTranscription per input audio; a single
    # (wav, sr) tuple yields a one-element list. Long wavs (the final-track
    # gate passes the whole dub) are pre-split so each call is one internal
    # chunk; see _LONG_AUDIO_CHUNK_SECONDS.
    step = max(1, int(_LONG_AUDIO_CHUNK_SECONDS * sr))
    texts = []
    for start in range(0, len(wav), step):
        results = asr_model.transcribe((wav[start:start + step], sr), language=language)
        if results:
            texts.append((results[0].text or "").strip())
    return " ".join(t for t in texts if t)


def _transcribe_batch(asr_model, clips: list[tuple[np.ndarray, int]], language: str,
                      verbose: bool) -> list[str]:
    """Transcribe several clips with batched ASR calls, one text per clip in order.

    The QA loops verify every dubbing unit with a round-trip transcription; one
    model call per unit leaves the GPU idle between calls. qwen_asr.transcribe
    accepts a list of (wav, sr) clips and runs a single padded generate over
    the whole list, so the clips go over in batches of ASR_VERIFY_BATCH_SIZE
    instead. Same model, same texts - only the call structure changes.
    """
    size = max(1, ASR_VERIFY_BATCH_SIZE)
    out: list[str] = []
    for b in range(0, len(clips), size):
        batch = clips[b:b + size]
        results = asr_model.transcribe(batch, language=language)
        out.extend((r.text or "").strip() for r in results)
    return out

def _load_asr_model(model_path: Path, device: str, dtype, verbose: bool = True):
    """Load the ASR model (no forced aligner — the QA loop only needs text).

    Keeps the library default max_inference_batch_size: safe here only
    because every caller feeds it short clips (_transcribe_batch unit
    windows) or pre-split pieces (_transcribe_audio). A whole long file
    through this loader would batch its internal 1200 s chunks and hit
    the same MPS logits-matrix limit as the aligner - load that path via
    ASR_ALIGN_BATCH_SIZE in pipeline.py instead.
    """
    try:
        return Qwen3ASRModel.from_pretrained(str(model_path), device_map=device, dtype=dtype,
                                             max_new_tokens=ASR_MAX_NEW_TOKENS)
    except Exception as e:  # noqa: BLE001
        log(f"  WARNING: could not load ASR model: {e}", verbose)
        return None


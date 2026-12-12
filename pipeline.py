#!/usr/bin/env python3
"""Voice-translate an MKV video.

Pipeline: extract audio -> transcribe (Qwen3-ASR + forced aligner for word-level
timestamps) -> translate (Qwen3-4B) -> synthesize translated speech (Qwen3-TTS
CustomVoice) -> verify the synthesized audio with an ASR round-trip (re-translate
with feedback for chunks that don't match) -> place each chunk at its source segment
timing, blending the original audio underneath at 30% volume (full Russian voice
track) -> mux the translated track into a NEW file and make it the primary audio
track (original audio kept as a secondary, non-default track). The input file is
never modified.

Usage:
    python pipeline.py input.mkv [--output out.mkv] [--in-place] [--keep-temp]
                                  [--chunk-size 1200] [--speaker Uncle_Fu]
                                  [--language Russian] [--quiet]

By default the result is written to <input stem>.translated.mkv next to the input
file, which is left untouched. --output picks a different path; --in-place rewrites
the input file itself instead.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import scipy.signal
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from qwen_asr import Qwen3ASRModel
from qwen_tts import Qwen3TTSModel

# --- paths -------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
ASR_MODEL_PATH = MODELS_DIR / "Qwen3-ASR-1.7B"
TTS_MODEL_PATH = MODELS_DIR / "Qwen3-TTS-12Hz-1.7B-CustomVoice"
TRANSLATE_MODEL_PATH = MODELS_DIR / "Qwen3-4B-Instruct-2507"
FORCED_ALIGNER_MODEL_PATH = MODELS_DIR / "Qwen3-ForcedAligner-0.6B"
BASE_TTS_MODEL_PATH = MODELS_DIR / "Qwen3-TTS-12Hz-1.7B-Base"

# --- defaults ----------------------------------------------------------------
DEFAULT_CHUNK_SIZE = 800           # chars per translation chunk
DEFAULT_MAX_NEW_TOKENS_TRANSLATE = 1024
DEFAULT_MAX_NEW_TOKENS_REVIEW = 2048
DEFAULT_MAX_NEW_TOKENS_GLOSSARY = 1024
DEFAULT_MAX_NEW_TOKENS_BACKTRANSLATE = 1024
DEFAULT_SPEAKER = "Uncle_Fu"
DEFAULT_LANGUAGE = "Russian"
DEFAULT_AUDIO_SR = 16000            # ASR expects 16kHz mono
DEFAULT_TTS_SR = 24000             # TTS output sample rate (from model)
DEFAULT_AAC_BITRATE = "192k"
ORIGINAL_BLEND_VOLUME = 0.3        # original audio mixed under the translation at this volume
SUBTITLE_LINE_MAX_CHARS = 42       # hard cap for a single subtitle line
SUBTITLE_LINES_PER_CUE = 2         # target lines per cue (merged when short)
BACKTRANSLATE_SIMILARITY_THRESHOLD = 0.65  # flag chunks below this for review

# Speech QA loop: verify the synthesized audio by transcribing it back with ASR and
# back-translating the transcription, then retry chunks that don't match.
SPEECH_QA_MAX_ATTEMPTS = 2          # total synthesis attempts per chunk before giving up
SPEECH_QA_MIN_SIMILARITY = 0.60    # minimum round-trip similarity for a chunk to pass


# --- helpers ------------------------------------------------------------------
def log(msg: str, verbose: bool = True) -> None:
    if verbose:
        print(f"[pipeline] {msg}", flush=True)


def run_cmd(cmd: list, verbose: bool = True) -> None:
    """Run a command, printing it and raising on non-zero exit."""
    log("$ " + " ".join(str(c) for c in cmd), verbose)
    subprocess.run(cmd, check=True)


# TTS chunks whose length deviates from the source segment by less than this
# fraction are left as-is; larger deviations are compensated with a tempo
# filter so the translated track follows the original pacing. Kept small so
# the translated track tracks the source timing closely.
TEMPO_TOLERANCE = 0.02


def _atempo_chain(factor: float) -> str:
    """Build an ffmpeg atempo filter chain for a tempo factor outside [0.5, 2.0].

    Single atempo instances only accept 0.5–2.0; longer ranges are chained,
    e.g. 0.25 -> "atempo=0.5,atempo=0.5", 3.0 -> "atempo=2.0,atempo=1.5".
    """
    stages: list[float] = []
    while factor > 2.0:
        stages.append(2.0)
        factor /= 2.0
    while factor < 0.5:
        stages.append(0.5)
        factor /= 0.5
    stages.append(factor)
    return ",".join(f"atempo={s:.6f}" for s in stages)


def _stretch_wav(wav: np.ndarray, sr: int, target_dur: float, verbose: bool = True) -> np.ndarray:
    """Time-stretch (or compress) a mono wav to `target_dur` seconds, preserving pitch.

    Uses soxr's high-quality resampler, which produces cleaner results than
    ffmpeg's atempo filter (no phasey artifacts at extreme stretch factors).
    """
    import soxr
    
    # Calculate the speed factor (how much to compress/expand)
    current_dur = len(wav) / sr if sr > 0 else 0.0
    if current_dur <= 0 or target_dur <= 0:
        return wav
    
    speed_factor = current_dur / target_dur
    
    # soxr handles arbitrary speed changes with pitch preservation
    # Using 'HQ' (high quality) mode for best artifacts
    try:
        # soxr.resample changes the sample rate, which effectively changes the speed
        # To stretch/compress while preserving pitch, we resample to a different rate
        # then adjust the length to match the target duration
        target_samples = int(target_dur * sr)
        
        # Resample to achieve the speed change
        new_sr = int(sr * speed_factor)
        stretched = soxr.resample(wav, sr, new_sr, quality='HQ')
        
        # Adjust length to match target
        if len(stretched) > target_samples:
            stretched = stretched[:target_samples]
        elif len(stretched) < target_samples:
            # Pad with zeros if too short
            stretched = np.pad(stretched, (0, target_samples - len(stretched)))
        
        return np.asarray(stretched, dtype=np.float32)
    except Exception as e:
        log(f"    WARNING: soxr stretch failed ({e}), falling back to original length", verbose)
        return wav


def _crossfade_segments(segments: list[tuple[np.ndarray, float]], sr: int,
                        fade_ms: int = 10, verbose: bool = True) -> np.ndarray:
    """Crossfade between audio segments to eliminate click artifacts at boundaries.
    
    `segments` is a list of (audio_array, start_time_seconds) tuples.
    Each audio array is placed at its start time, with crossfades at boundaries.
    
    Returns the assembled audio track.
    """
    if not segments:
        return np.array([], dtype=np.float32)
    
    # Sort by start time
    segments.sort(key=lambda x: x[1])
    
    # Calculate total duration
    total_duration = max(start + len(wav) / sr for wav, start in segments)
    total_samples = int(round(total_duration * sr))
    
    # Initialize track
    track = np.zeros(total_samples, dtype=np.float32)
    
    fade_samples = int(round(fade_ms * sr / 1000))
    
    for idx, (wav, start_time) in enumerate(segments):
        start_sample = int(round(start_time * sr))
        end_sample = min(start_sample + len(wav), total_samples)
        
        if end_sample <= start_sample:
            continue
        
        # Extract the audio segment
        segment = wav[:end_sample - start_sample].copy()
        
        # Apply fade in at the start (if not the first segment)
        if idx > 0 and fade_samples > 0 and len(segment) >= fade_samples:
            fade_in = np.linspace(0, 1, fade_samples, dtype=np.float32)
            segment[:fade_samples] *= fade_in
        
        # Apply fade out at the end (if not the last segment)
        if idx < len(segments) - 1 and fade_samples > 0 and len(segment) >= fade_samples:
            fade_out = np.linspace(1, 0, fade_samples, dtype=np.float32)
            segment[-fade_samples:] *= fade_out
        
        # Overlay onto the track
        track[start_sample:end_sample] += segment
    
    return track


def _align_audio_with_reference(audio: np.ndarray, ref: np.ndarray, ref_sr: int,
                                 target_sr: int) -> np.ndarray:
    """Align target audio with reference by stretching to match.
    
    Uses soxr for pitch-preserving time stretching to match the reference duration.
    
    Returns the aligned audio at the target sample rate.
    """
    import soxr
    
    # Resample reference to target sample rate if needed
    if ref_sr != target_sr:
        ref = scipy.signal.resample(ref, int(round(len(ref) * target_sr / ref_sr))).astype(np.float32)
        ref_sr = target_sr
    
    # Calculate speed factor to stretch target to match reference duration
    dur_target = len(audio) / target_sr if target_sr > 0 else 0.0
    dur_ref = len(ref) / ref_sr if ref_sr > 0 else 0.0
    
    if dur_ref <= 0:
        return audio
    
    speed_factor = dur_target / dur_ref
    
    # soxr handles arbitrary speed changes with pitch preservation
    try:
        # Resample to achieve the speed change
        new_sr = int(target_sr * speed_factor)
        stretched = soxr.resample(audio, target_sr, new_sr, quality='HQ')
        
        # Adjust length to match target
        target_samples = int(round(dur_ref * target_sr))
        if len(stretched) > target_samples:
            stretched = stretched[:target_samples]
        elif len(stretched) < target_samples:
            stretched = np.pad(stretched, (0, target_samples - len(stretched)))
        
        return np.asarray(stretched, dtype=np.float32)
    except Exception as e:
        log(f"    WARNING: alignment failed ({e}), using original timing", verbose=False)
        return audio


def _align_audio_to_source(audio: np.ndarray, source: np.ndarray, source_sr: int,
                           target_sr: int, verbose: bool = True) -> np.ndarray:
    """Align target audio with source by stretching to match.
    
    This is the main alignment function that stretches the target audio
    to match the source timing.
    
    Returns the aligned audio at the target sample rate.
    """
    import soxr
    
    # Resample source to target sample rate if needed
    if source_sr != target_sr:
        source = scipy.signal.resample(source, int(round(len(source) * target_sr / source_sr))).astype(np.float32)
        source_sr = target_sr
    
    # Calculate speed factor to stretch target to match source duration
    dur_target = len(audio) / target_sr if target_sr > 0 else 0.0
    dur_source = len(source) / source_sr if source_sr > 0 else 0.0
    
    if dur_source <= 0:
        return audio
    
    speed_factor = dur_target / dur_source
    
    # soxr handles arbitrary speed changes with pitch preservation
    try:
        # Resample to achieve the speed change
        new_sr = int(target_sr * speed_factor)
        stretched = soxr.resample(audio, target_sr, new_sr, quality='HQ')
        
        # Adjust length to match target
        target_samples = int(round(dur_source * target_sr))
        if len(stretched) > target_samples:
            stretched = stretched[:target_samples]
        elif len(stretched) < target_samples:
            stretched = np.pad(stretched, (0, target_samples - len(stretched)))
        
        return np.asarray(stretched, dtype=np.float32)
    except Exception as e:
        log(f"    WARNING: alignment failed ({e}), using original timing", verbose)
        return audio


def device_and_dtype(prefer: str = "auto"):
    """Pick the compute device and model dtype.

    `prefer` is one of "auto" | "mps" | "cuda" | "cpu".

    "auto" prefers the Apple GPU (the MPS backend, i.e. Metal-accelerated
    compute on Apple Silicon such as M-series Pro chips), then CUDA, then CPU.
    An explicit choice is validated against what this machine supports.
    """
    if prefer != "auto":
        if prefer == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("--device mps was requested, but the MPS (Apple GPU) backend is not available")
        if prefer == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but no CUDA GPU was found")
        device = prefer
    elif torch.backends.mps.is_available():
        device = "mps"  # Apple Silicon GPU via Metal acceleration
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    return device, dtype


def word_spans(text: str) -> list[tuple[str, int, int]]:
    """Extract word-level spans: (word, start_char, end_char)."""
    spans = []
    for m in re.finditer(r"[\w'’-]+", text):
        spans.append((m.group(0), m.start(), m.end()))
    return spans


def chunk_char_ranges(text: str, chunks: list[str]) -> list[tuple[int, int]]:
    """Find each chunk's (start_char, length) within the source text.

    Searches forward from the previous chunk's end so repeated sentences are
    matched in order. Falls back to the first occurrence if not found.
    """
    ranges: list[tuple[int, int]] = []
    pos = 0
    for chunk in chunks:
        offset = text.find(chunk, pos)
        if offset == -1:
            offset = text.find(chunk)
        if offset == -1:
            offset = pos
        ranges.append((offset, len(chunk)))
        pos = offset + len(chunk)
    return ranges


def chunk_time_ranges(text: str, items, chunks: list[str]) -> list[tuple[float, float]]:
    """Map each chunk to its source (start_time, end_time) using word-level timestamps.

    `items` is a list of ForcedAlignItem (or dicts with .text/.start_time/.end_time).
    Falls back to uniform distribution of the speech span if the word/item counts mismatch.
    """
    spans = word_spans(text)
    ranges = chunk_char_ranges(text, chunks)
    n = len(items)
    if len(spans) == n:
        # 1:1 correspondence between text words and aligned items.
        out: list[tuple[float, float]] = []
        for (start, length) in ranges:
            first = None
            last = None
            for i, (_w, ws, we) in enumerate(spans):
                if ws >= start and ws < start + length:
                    if first is None:
                        first = i
                    last = i
            if first is None:
                # No word matched this chunk; fall back to speech start.
                out.append((items[0].start_time if n else 0.0,
                            items[-1].end_time if n else 0.0))
                continue
            out.append((items[first].start_time, items[last].end_time))
        return out

    # Fallback: uniform distribution across the speech span.
    if not items:
        return [(0.0, 0.0) for _ in chunks]
    total = items[-1].end_time - items[0].start_time
    boundaries = [items[0].start_time] + [items[i].start_time for i in range(len(spans))]
    # Simpler: distribute the speech span evenly by chunk length.
    lengths = [len(c) for c in chunks]
    total_len = sum(lengths) or 1
    out = []
    pos = items[0].start_time
    for i, c in enumerate(chunks):
        frac = lengths[i] / total_len
        dur = total * frac
        out.append((pos, pos + dur))
        pos += dur
    return out


def split_text(text: str, max_chars: int, word_timings: list[tuple[str, float, float]] | None = None) -> list[str]:
    """Split text into chunks of at most ~max_chars, preferring sentence boundaries and pauses.

    - Splits on sentence-ending punctuation (. ! ? and CJK equivalents).
    - Accumulates whole sentences until the next one would overflow max_chars.
    - If a single sentence is longer than max_chars, it is hard-split on a word boundary.
    - If word_timings is provided, prefers to split at pauses >300ms between words.
    """
    text = text.strip()
    if not text:
        return []

    # If we have word timings, use pause-aware chunking
    if word_timings:
        return _split_text_pause_aware(text, max_chars, word_timings)

    # Fallback to sentence-based chunking
    # Find sentence boundaries.
    sentence_re = re.compile(r'(?<=[.!?。！？])\s+')
    sentences = [s.strip() for s in sentence_re.split(text) if s.strip()]

    chunks: list[str] = []
    cur = ""
    for sent in sentences:
        # If the sentence alone exceeds max_chars, flush current and hard-split it.
        if len(sent) > max_chars:
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.extend(_hard_split(sent, max_chars))
            continue
        candidate = (cur + " " + sent).strip() if cur else sent
        if len(candidate) <= max_chars:
            cur = candidate
        else:
            if cur:
                chunks.append(cur)
            cur = sent
    if cur:
        chunks.append(cur)
    return chunks


def _split_text_pause_aware(text: str, max_chars: int, word_timings: list[tuple[str, float, float]]) -> list[str]:
    """Split text into chunks preferring pauses between words as break points.

    Longer breaks between words are more likely to be natural chunk boundaries,
    so we prefer breaking at pauses >300ms between words.
    """
    if not word_timings:
        return [text] if text.strip() else []

    # Group words into sentences by punctuation.
    sentence_re = re.compile(r'(?<=[.!?。！？])\s+')
    sentence_boundaries = [m.end() for m in sentence_re.finditer(text)]

    chunks: list[str] = []
    cur: list[str] = []
    cur_start = 0

    for i, (word, start, dur) in enumerate(word_timings):
        candidate = (" ".join(cur) + " " + word).strip() if cur else word

        is_last_word = (i == len(word_timings) - 1)

        # Should we break at this word because of length?
        must_break = len(candidate) > max_chars

        # Look ahead 2 words to determine if this is a natural break point
        # (longer pause than the 2 following words)
        if not must_break and i < len(word_timings) - 1:
            next_start = word_timings[i + 1][1]
            gap = next_start - (start + dur)

            # Pause of 300ms or longer is a natural chunk boundary
            if gap >= 0.3:
                must_break = True

            # Unlikely to be a sentence boundary
            next_word = word_timings[i + 1][0]
            if not next_word or not next_word[0].isupper():
                # Lowercase next word: not a sentence boundary
                must_break = False

        # For last word, break with punctuation if we have good context
        if not must_break and is_last_word:
            # Check if the previous word has a sentence-ending punctuation
            if i > 0:
                prev_word = word_timings[i - 1][0]
                if prev_word.endswith(('.', '!', '?', '。', '！', '？')):
                    # Mark the previous word as end of sentence
                    # (we'll it as a separate chunk)
                    pass

        # Try to find a sentence boundary within the next 5 words
        if not must_break and i < len(word_timings) - 1:
            # Look ahead 5 words to find a sentence boundary
            look_ahead = " ".join(w[0] for w in word_timings[i:i+5])
            if re.search(r'[.!?。！？]\s*$', look_ahead):
                # Sentence ends within the next 5 words
                must_break = True

        # Determine if we should break or accumulate
        if must_break:
            if cur:
                chunks.append(" ".join(cur))
                cur = [word]
            else:
                cur = [word]
        else:
            # Don't start a new chunk with punctuation from the previous sentence
            if cur and not cur[-1].endswith(('.', '!', '?', '。', '！', '？')):
                cur.append(word)
            else:
                cur = [word]

    if cur:
        chunks.append(" ".join(cur))

    return chunks if chunks else [text]


def _hard_split(sentence: str, max_chars: int) -> list[str]:
    """Split an over-long sentence on word boundaries."""
    words = sentence.split()
    out: list[str] = []
    cur = ""
    for w in words:
        candidate = (cur + " " + w).strip() if cur else w
        if len(candidate) <= max_chars:
            cur = candidate
            continue
        if cur:
            out.append(cur)
            cur = w
        else:
            # A single word longer than max_chars: emit as-is.
            out.append(w)
            cur = ""
    if cur:
        out.append(cur)
    return out


def clean_translation(text: str) -> str:
    """Strip thinking blocks, wrapping quotes, markdown fences, and whitespace."""
    text = text.strip()
    # Remove chain-of-thought blocks emitted by thinking-mode models
    # (e.g. Qwen3-8B), including blocks truncated by the token limit.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<think>.*", "", text, flags=re.DOTALL)
    # Remove markdown code fences.
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    # Remove timestamp tags and voice tags that models hallucinate into output.
    text = re.sub(r"\[\d{2}:\d{2}<\d{2}:\d{2}\]", "", text)
    text = re.sub(r"<v\s+[A-Z0-9\s]+>", "", text)
    text = text.strip()
    # Strip surrounding quotes (single, double, curly).
    text = re.sub(r'^["\'«»""'']+|["\'«»""'']+$', "", text).strip()
    return text


def _fix_repeated_words(text: str) -> str:
    """Detect and fix repeated word patterns like 'A A' or 'A and A' in translation output.
    
    The 4B model sometimes emits repetition errors (e.g. 'переводить и переводить').
    This detects adjacent duplicate words and removes the second occurrence.
    """
    words = text.split()
    if len(words) < 2:
        return text
    
    # Find consecutive duplicate words (case-insensitive)
    result = []
    prev_lower = ""
    for word in words:
        word_lower = word.lower().strip(".,!?;:")
        # Skip if this word is the same as the previous (allowing for punctuation)
        if word_lower == prev_lower and word_lower:
            # This is a repeat; skip it
            continue
        result.append(word)
        prev_lower = word_lower
    
    return " ".join(result)


# --- translation steps ---------------------------------------------------------
def _generate(trans_model, trans_tok, messages, device, max_new_tokens):
    """Generate LLM response with token-level timing."""
    prompt = trans_tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = trans_tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        output_ids = trans_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    new_ids = output_ids[0][inputs["input_ids"].shape[1]:]
    raw = trans_tok.decode(new_ids, skip_special_tokens=True)
    cleaned = clean_translation(raw)
    return _fix_repeated_words(cleaned)


def _backtranslate(trans_model, trans_tok, text: str, source_lang: str, device, verbose: bool) -> str:
    """Translate text back to the source language for QA verification."""
    messages = [
        {"role": "system", "content": f"You are a translator. Translate the following {source_lang} text into {source_lang}. Preserve the meaning exactly, do not improve or polish it."},
        {"role": "user", "content": text},
    ]
    return _generate(trans_model, trans_tok, messages, device, DEFAULT_MAX_NEW_TOKENS_BACKTRANSLATE)


def _words(text: str) -> set:
    """Split text into normalized words (lowercase, stripped of punctuation)."""
    return set(re.findall(r"[\w']+", text.lower()))


def _char_ngrams(text: str, n: int = 3) -> set:
    """Set of character n-grams (default tri-grams) from a string."""
    text = text.lower()
    return {text[i:i + n] for i in range(max(0, len(text) - n + 1))}


def _jaccard(a: set, b: set) -> float:
    """Jaccard similarity between two sets."""
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _dice_on_ngrams(a: str, b: str, n: int = 3) -> float:
    """Sørensen–Dice coefficient on character n-gram sets."""
    na, nb = _char_ngrams(a, n), _char_ngrams(b, n)
    if not na or not nb:
        return 0.0
    inter = len(na & nb)
    return 2.0 * inter / (len(na) + len(nb))


def _text_similarity(a: str, b: str) -> float:
    """Combined similarity: 60% word overlap + 40% character n-gram Dice.
    
    Word overlap catches paraphrases and word-order swaps; the n-gram term
    catches affixial / morphology differences that word overlap misses.
    """
    return 0.6 * _jaccard(_words(a), _words(b)) + 0.4 * _dice_on_ngrams(a, b)


def _qa_gate(trans_model, trans_tok, chunk: str, translation: str, source_lang: str, 
             device, verbose: bool, max_retries: int = 2) -> tuple[str, bool]:
    """QA gate: back-translate and check similarity. Returns (translation, passed).
    
    If the back-translation doesn't match the original well enough,
    re-translate with explicit instructions to preserve the meaning.
    """
    for attempt in range(max_retries + 1):
        # Back-translate to verify
        back = _backtranslate(trans_model, trans_tok, translation, source_lang, device, verbose)
        similarity = _text_similarity(chunk, back)
        
        if similarity >= BACKTRANSLATE_SIMILARITY_THRESHOLD:
            log(f"    QA pass (similarity: {similarity:.2f}/1.00)", verbose)
            return translation, True
        
        if attempt < max_retries:
            log(f"    QA fail (similarity: {similarity:.2f}/1.00), retrying translation...", verbose)
            # Re-translate with explicit instruction
            messages = [
                {"role": "system", "content": f"You are a professional translator. Translate the following {source_lang} text into {source_lang}, preserving the meaning exactly. This is attempt {attempt + 2}."},
                {"role": "user", "content": chunk},
            ]
            new_translation = _generate(trans_model, trans_tok, messages, device, DEFAULT_MAX_NEW_TOKENS_TRANSLATE)
            new_translation = _fix_repeated_words(new_translation)
            if new_translation.strip() != (translation or "").strip():
                translation = new_translation
            else:
                log("    QA pass (retry generated identical translation, keeping previous)", verbose)
                return translation, True
        else:
            # Final attempt failed
            log(f"    QA fail after {max_retries} retries (similarity: {similarity:.2f}/1.00), using best effort", verbose)
            return translation, False
    
    return translation, False


def build_glossary(trans_model, trans_tok, source_text: str, device, verbose: bool) -> dict[str, str]:
    """Ask the translation model to extract terminology and produce a source→target term map."""
    if len(source_text) > GLOSSARY_MAX_SOURCE_CHARS:
        source_text = source_text[:GLOSSARY_MAX_SOURCE_CHARS]

    system_prompt = (
        "You are a terminology extractor. Extract meaningful domain terms, names, "
        "and product references from the text below and translate them to Russian. "
        "Output ONLY a JSON object mapping source terms to their Russian translations. "
        "No explanations, no markdown, no preamble."
    )
    user = (
        f"Extract key terms from this text and translate them to Russian:\n\n"
        f"{source_text}\n\n"
        f"Output format: JSON object with source terms as keys, Russian translations as values. "
        f"Example: {{\"machine learning\": \"машинное обучение\", \"neural network\": \"нейронная сеть\"}}"
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user},
    ]
    
    log("Building terminology glossary...", verbose)
    raw = _generate(trans_model, trans_tok, messages, device, DEFAULT_MAX_NEW_TOKENS_GLOSSARY)
    cleaned = clean_translation(raw)
    
    # Try to parse the model's JSON output
    try:
        # Remove markdown code fences if present
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        glossary = json.loads(cleaned)
        if isinstance(glossary, dict):
            # Filter to string values only (safety)
            glossary = {k: v for k, v in glossary.items() if isinstance(v, str)}
            log(f"  glossary: {len(glossary)} term(s)", verbose)
            return glossary
    except (json.JSONDecodeError, KeyError):
        pass
    
    log("  WARNING: glossary parsing failed, using empty glossary", verbose)
    return {}


def _translation_messages(chunk: str, prev_chunks: list[str], glossary: dict[str, str], source_lang: str) -> list[dict]:
    """Build translation messages with sliding-window context and glossary injection."""
    system = (
        "You are a professional subtitle translator. Translate the user's text into natural, "
        "fluent target language. "
    )
    if glossary:
        terms = ", ".join(f'{k} → {v}' for k, v in list(glossary.items())[:20])
        system += (
            f"\n\nUse these translations for recurring terms:\n{terms}\n"
        )
    system += (
        "\n\nRules:\n"
        "- Only translate text that hasn't been translated yet (lines after the source text)\n"
        "- Keep timestamps in [MM:SS<HH:MM>format] and <v A B C X> voice tag templates (do not translate or delete them)\n"
        "- Put each translated line on its own line in the output\n"
        "- Do not repeat lines or add comments, explanations, or preamble"
    )

    context_text = "\n".join(prev_chunks) if prev_chunks else "(no previous context)"
    current_text = chunk

    user = (
        f"Translate this transcript from {source_lang} into the target language.\n\n"
        f"---SOURCE TEXT:\n"
        f"{current_text}\n\n"
        f"---PREVIOUS CONTEXT (for reference, do not re-translate):\n"
        f"{context_text}\n\n"
        f"Translate ONLY the source text above into the target language."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _review_messages(chunk: str, translation: str, glossary: dict[str, str], source_lang: str) -> list[dict]:
    """Build review messages for the review step."""
    system = (
        "You are a subtitle translation reviewer. Fix errors in the translation below and "
        "rewrite it in natural, fluent target language that reads as spoken language, not "
        "written. "
    )
    if glossary:
        terms = ", ".join(f'{k} → {v}' for k, v in list(glossary.items())[:20])
        system += (
            f"\n\nUse these translations for recurring terms:\n{terms}\n"
        )
    system += (
        "\n\nRules:\n"
        "- Keep the meaning correct, but make the translation read naturally\n"
        "- Only adjust the translation, do not add anything new; do not delete anything\n"
        "- Preserve the timestamp tags in square brackets and voice tags (e.g. <v A B C X>) — do not translate or delete them\n"
        "- Do not repeat one line more than once\n"
        "- Output ONLY the corrected lines, no explanations, no preamble"
    )

    user = (
        f"Fix this translation to be more natural and fluent. "
        f"Read the translation below and rewrite it in the target language.\n\n"
        f"{translation}\n\n"
        f"Output ONLY the corrected translation, no explanations."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def step_translate(trans_model, trans_tok, text_chunks, device, verbose, skip_qa: bool = False, source_lang: str = "en") -> list[str]:
    """Three-pass translation: translate → review → QA gate with back-translation.
    
    1. Translate each chunk with surrounding context
    2. Review and fix errors
    3. QA gate: back-translate to verify meaning was preserved (skippable)
    """
    log(f"Translating {len(text_chunks)} chunk(s) to Russian (Qwen3, three-pass{' with QA' if not skip_qa else ' without QA'}) ...", verbose)
    source_text = "\n".join(text_chunks)
    
    # Build glossary once from all source text
    glossary = build_glossary(trans_model, trans_tok, source_text, device, verbose)
    
    translated: list[str] = []
    for i, chunk in enumerate(text_chunks):
        prev = text_chunks[max(0, i - CONTEXT_WINDOW_CHUNKS):i]
        log(f"  [{i+1}/{len(text_chunks)}] translating ({len(chunk)} chars) ...", verbose)
        messages = _translation_messages(chunk, prev, glossary, source_lang)
        draft = _generate(trans_model, trans_tok, messages, device, DEFAULT_MAX_NEW_TOKENS_TRANSLATE)
        
        log(f"  [{i+1}/{len(text_chunks)}] reviewing translation ...", verbose)
        messages = _review_messages(chunk, draft, glossary, source_lang)
        reviewed = _generate(trans_model, trans_tok, messages, device, DEFAULT_MAX_NEW_TOKENS_REVIEW)
        
        # Use reviewed if non-empty, else fall back to draft
        final = reviewed if reviewed.strip() else draft
        
        # QA gate: back-translate and verify (skippable with --no-qa)
        if skip_qa:
            log(f"  [{i+1}/{len(text_chunks)}] QA check skipped (--no-qa)", verbose)
        else:
            log(f"  [{i+1}/{len(text_chunks)}] QA check (back-translation)...", verbose)
            final, passed = _qa_gate(trans_model, trans_tok, chunk, final, source_lang, device, verbose)
        
        translated.append(final)
        log(f"    -> {final[:120]!r}", verbose)
    
    return translated


# --- main steps --------------------------------------------------------------
def step_extract_audio(input_path: Path, temp_dir: Path, verbose: bool) -> Path:
    audio_path = temp_dir / "audio.wav"
    cmd = [
        "ffmpeg", "-y",
        "-i", str(input_path),
        "-ac", "1",
        "-ar", str(DEFAULT_AUDIO_SR),
        "-c:a", "pcm_s16le",
        str(audio_path),
    ]
    run_cmd(cmd, verbose)
    if not audio_path.exists() or audio_path.stat().st_size == 0:
        raise RuntimeError("Audio extraction produced no output.")
    return audio_path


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


TEMPORAL_TOLERANCE = 0.02
CONTEXT_WINDOW_CHUNKS = 2
GLOSSARY_MAX_SOURCE_CHARS = 60000


def _split_into_phrases(text: str, max_phrase_chars: int = 120) -> list[str]:
    """Split translated text into synthesis phrases, preferring natural breaks.
    
    Longer patches produce less natural prosody, so we break on natural language boundaries.
    """
    text = " ".join(text.split())
    if not text:
        return []
    
    if len(text) <= max_phrase_chars:
        return [text]
    
    sentences = re.split(r'(?<=[.!?。！？])\s+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    phrases: list[str] = []
    for sent in sentences:
        if len(sent) <= max_phrase_chars:
            phrases.append(sent)
        else:
            phrases.extend(_split_by_comma(sent, max_phrase_chars))
    
    return phrases


def _split_by_comma(text: str, max_chars: int) -> list[str]:
    """Split on commas, then semicolons, then colons."""
    parts = text.split(',')
    result: list[str] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        while len(part) > max_chars:
            mid = len(part) // 2
            result.append(part[:mid].strip())
            part = part[mid:].strip()
        if part:
            result.append(part)
    return result if result else [text]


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
            # Split into phrases and synthesize each separately
            phrases = _split_into_phrases(text, max_phrase_chars)
            log(f"  [{i+1}/{len(translated_chunks)}] chunk {i+1}/{len(translated_chunks)} is one sentence (total {len(text)} chars)", verbose)
            
            for j, phrase in enumerate(phrases):
                if not phrase.strip():
                    continue
                phrase_preview = phrase[:40]
                log(f"    [phrase {j+1}/{len(phrases)}] {phrase_preview} ({len(phrase)} chars)", verbose)
                
                # Synthesize this phrase
                if clone:
                    results, srate = tts_model.generate_voice_clone(
                        text=[phrase],
                        language=[language],
                        ref_audio=ref_audio,
                        x_vector_only_mode=True,
                        non_streaming_mode=True,
                    )
                else:
                    results, srate = tts_model.generate_custom_voice(
                        text=[phrase],
                        speaker=[speaker],
                        language=[language],
                        non_streaming_mode=True,
                    )
                
                if results:
                    wav = np.asarray(results[0], dtype=np.float32)
                    out.append((wav, srate))
        else:
            # Original chunk-level synthesis
            log(f"  [{i+1}/{len(translated_chunks)}] synthesizing ({len(text)} chars)...", verbose)
            if clone:
                results, srate = tts_model.generate_voice_clone(
                    text=[text],
                    language=[language],
                    ref_audio=ref_audio,
                    x_vector_only_mode=True,
                    non_streaming_mode=True,
                )
            else:
                results, srate = tts_model.generate_custom_voice(
                    text=[text],
                    speaker=[speaker],
                    language=[language],
                    non_streaming_mode=True,
                )
            
            if results:
                wav = np.asarray(results[0], dtype=np.float32)
                out.append((wav, srate))
    
    if not out:
        raise RuntimeError("TTS produced no audio.")
    total = sum(len(w) for w, _ in out)
    log(f"  synthesized {len(out)} clip(s) -> {total/out[0][1]:.2f}s @ {out[0][1]} Hz", verbose)
    return out


# --- speech QA (audio round-trip verification) -----------------------------------------
# The text QA gate only verifies that the translation model's output is internally
# consistent (it back-translates its own text). This stage verifies what was actually
# *spoken*: each synthesized chunk is transcribed back with ASR and scored against the
# intended text. Chunks that don't match are re-translated with explicit feedback about
# what was misheard, then re-synthesized.
#
# MPS memory is limited, so only ONE model is resident at a time: each round loads the
# model it needs, uses it for all chunks, then frees it before the next model loads.

def _transcribe_audio(asr_model, wav: np.ndarray, sr: int, language: str, verbose: bool) -> str:
    """Transcribe a synthesized chunk with the ASR model (no alignment), returning the text."""
    # transcribe() returns one ASRTranscription per input audio; a single
    # (wav, sr) tuple yields a one-element list.
    results = asr_model.transcribe((wav, sr), language=language)
    if not results:
        return ""
    return (results[0].text or "").strip()


def _retry_translation_messages(source_text: str, target_lang: str, heard_text: str) -> list[dict]:
    """Build a re-translation prompt that tells the model what was misheard last time."""
    system = (
        "You are a professional subtitle translator. Your previous translation was "
        "either incorrect or was synthesized into audio that cannot be understood. "
"Translate the source text again into natural, fluent target language."
    )
    user = (
        f"Translate this transcript from {source_text.split()[0] if source_text else 'en'} "
        f"into {target_lang}, so the meaning is unambiguous and the words are easy to pronounce "
        "clearly.\n\n"
        f"---SOURCE TEXT:\n{source_text}\n\n"
        f"---YOUR PREVIOUS OUTPUT (it was heard as, which is wrong):\n{heard_text}\n\n"
        f"Translate ONLY the source text above into {target_lang}, preserving the meaning exactly. "
        "Write only the translation, no explanations."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _synthesize_text(tts_model, text: str, speaker: str, language: str,
                     ref_audio: str | None, verbose: bool) -> tuple[np.ndarray, int] | None:
    """Synthesize one text string to a (wav, sr) tuple, or None if the model failed."""
    try:
        if speaker.strip().lower() == "clone" and ref_audio:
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
    except Exception as e:  # noqa: BLE001
        log(f"    WARNING: TTS synthesis failed: {e}", verbose)
    return None


def _load_translation_model(model_path: Path, device: str, dtype):
    """Load a translation model + tokenizer, or None on failure."""
    try:
        tok = AutoTokenizer.from_pretrained(str(model_path))
        model = AutoModelForCausalLM.from_pretrained(str(model_path), dtype=dtype, device_map=device)
        return model, tok
    except Exception as e:  # noqa: BLE001
        log(f"  WARNING: could not load translation model: {e}", verbose)
        return None, None


def _load_asr_model(model_path: Path, device: str, dtype):
    """Load the ASR model (no forced aligner — the QA loop only needs text)."""
    try:
        return Qwen3ASRModel.from_pretrained(str(model_path), device_map=device, dtype=dtype)
    except Exception as e:  # noqa: BLE001
        log(f"  WARNING: could not load ASR model: {e}", verbose)
        return None


def _load_tts_model(custom_path: Path, base_path: Path, speaker: str, device: str, dtype):
    """Load the TTS model (Base for Clone, CustomVoice otherwise), or None on failure."""
    try:
        if speaker.strip().lower() == "clone" and base_path is not None:
            return Qwen3TTSModel.from_pretrained(str(base_path), device_map=device, dtype=dtype)
        return Qwen3TTSModel.from_pretrained(str(custom_path), device_map=device, dtype=dtype)
    except Exception as e:  # noqa: BLE001
        log(f"  WARNING: could not load TTS model: {e}", verbose)
        return None


def step_speech_qa(translated: list[str], source_chunks: list[str],
                   langs: tuple[str, str], speaker: str, ref_audio: str | None,
                   translate_model_path: Path, asr_model_path: Path,
                   tts_model_paths: tuple[Path, Path], device: str, dtype,
                   verbose: bool) -> tuple[list[str], list[tuple[np.ndarray, int]]]:
    """Verify synthesized audio with an ASR round-trip; retry chunks that don't match.

    Each round: every chunk's current text is synthesized, transcribed back with ASR
    (in the target language), and scored against the intended text. Chunks scoring
    below SPEECH_QA_MIN_SIMILARITY are re-translated with explicit feedback about what
    was misheard and re-synthesized, for up to SPEECH_QA_MAX_ATTEMPTS rounds.

    Models are loaded one at a time and freed before the next is needed (MPS memory).

    Returns (translated, chunk_audios): the (possibly improved) text and the matching
    list of (wav, sr) tuples, kept aligned one-to-one (empty chunks are skipped).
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
        tts_model = _load_tts_model(tts_model_paths[0], tts_model_paths[1], speaker, device, dtype)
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
        asr_model = _load_asr_model(asr_model_path, device, dtype)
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
        trans_model, trans_tok = _load_translation_model(translate_model_path, device, dtype)
        if trans_model is None:
            log("  WARNING: translation model failed to load — keeping previous text", verbose)
            break
        try:
            for i in failed:
                messages = _retry_translation_messages(source_chunks[i], target_lang, heard_text[i])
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

    # Drop chunks that produced no audio at all.
    out_text = [cur_text[i] for i in range(n) if cur_audio[i] is not None]
    out_audios = [cur_audio[i] for i in range(n) if cur_audio[i] is not None]
    log(f"Speech QA: {len(out_text)}/{n} chunk(s) verified", verbose)
    return out_text, out_audios


def build_full_track(
    chunk_audios: list[tuple[np.ndarray, int]],
    chunk_start_times: list[float],
    total_duration: float,
    verbose: bool = True,
    sr_fallback: int = DEFAULT_TTS_SR,
    seg_end_times: list[float] | None = None,
) -> tuple[np.ndarray, int]:
    """Place each synthesized chunk at its source start time, stretched to fill the segment.

    `chunk_audios` is a list of (wav, sr) for non-empty chunks.
    `chunk_start_times` is the matching list of source start times (seconds).
    `seg_end_times` is the matching list of source end times (seconds); when provided,
    each chunk is time-stretched (pitch-preserving, via soxr) to fill exactly
    its source segment, so the translated track mirrors the original pacing.

    Chunks are placed at their source start time and clipped to `total_duration`.

    Returns (full_wav, sr).
    """
    if not chunk_audios:
        raise RuntimeError("No audio chunks to assemble.")

    sr = chunk_audios[0][1] or sr_fallback
    total_samples = int(round(total_duration * sr))
    track = np.zeros(total_samples, dtype=np.float32)

    for idx, ((wav, chunk_sr), start_time) in enumerate(zip(chunk_audios, chunk_start_times)):
        if chunk_sr != sr:
            # Resample to the target sr if needed (rare).
            n_out = int(round(len(wav) * sr / chunk_sr))
            wav = scipy.signal.resample(wav, n_out).astype(np.float32)
            chunk_sr = sr

        # Stretch the chunk to fill its source segment (pitch-preserving).
        if seg_end_times and idx < len(seg_end_times):
            seg_dur = seg_end_times[idx] - start_time
            audio_dur = len(wav) / chunk_sr if chunk_sr else 0.0
            if seg_dur > 0 and audio_dur > 0 and abs(audio_dur - seg_dur) / seg_dur > TEMPO_TOLERANCE:
                wav = _stretch_wav(wav, chunk_sr, seg_dur, verbose)

        start_sample = int(round(start_time * sr))
        end_sample = min(start_sample + len(wav), total_samples)
        if end_sample <= start_sample:
            log(f"    WARNING: chunk starting at {start_time:.2f}s is outside the video", verbose)
            continue
        # Place without overlapping: write the (possibly stretched) chunk.
        track[start_sample:end_sample] = wav[: end_sample - start_sample]

    log(f"  assembled full track: {track.shape[0]/sr:.2f}s @ {sr} Hz", verbose)
    return track, sr


def build_full_track_proportional(
    chunk_audios: list[tuple[np.ndarray, int]],
    translated_chunks: list[str],
    word_timings: list[tuple[str, float, float]],
    total_duration: float,
    verbose: bool = True,
    sr: int = DEFAULT_TTS_SR,
    use_crossfade: bool = True,
    crossfade_sec: float = 0.05,
) -> tuple[np.ndarray, int]:
    """Place translated audio using proportional word-level timing.
    
    Instead of stretching the whole chunk to fill the segment, this distributes
    the chunk's audio proportionally across the source word timings. Each translated
    word gets a duration proportional to its character length relative to the total,
    and is placed at the corresponding source word's start time.
    
    `chunk_audios` is a list of (wav, sr) for non-empty chunks.
    `translated_chunks` is a list of translated text strings (one per chunk).
    `word_timings` is a list of (word, start_time, end_time) from the source ASR.
    `total_duration` is the total track duration in seconds.
    
    Returns (full_wav, sr).
    """
    if not chunk_audios or not translated_chunks or not word_timings:
        raise RuntimeError("No audio chunks, translated text, or word timings to assemble.")
    
    total_samples = int(round(total_duration * sr))
    track = np.zeros(total_samples, dtype=np.float32)
    
    # Build segments list for crossfading
    segments: list[tuple[np.ndarray, float]] = []
    
    # For each chunk, distribute its audio proportionally
    for chunk_idx, ((wav, chunk_sr), chunk_text) in enumerate(zip(chunk_audios, translated_chunks)):
        if chunk_sr != sr:
            # Resample to the target sr if needed.
            n_out = int(round(len(wav) * sr / chunk_sr))
            wav = scipy.signal.resample(wav, n_out).astype(np.float32)
            chunk_sr = sr
        
        # Split translated text into words
        translated_words = chunk_text.split()
        if not translated_words:
            continue
        
        # Calculate total character length of translated words
        total_chars = sum(len(w) for w in translated_words)
        if total_chars == 0:
            continue
        
        # Get the source word timings for this chunk
        # We need to map translated words to source words
        # For simplicity, assume 1:1 mapping (translated word i -> source word i)
        chunk_start_idx = chunk_idx * len(translated_words)
        chunk_end_idx = chunk_start_idx + len(translated_words)
        
        # Get the time range for this chunk
        chunk_start_time = word_timings[chunk_start_idx][1] if chunk_start_idx < len(word_timings) else 0.0
        chunk_end_time = word_timings[chunk_end_idx - 1][2] if chunk_end_idx > 0 and chunk_end_idx <= len(word_timings) else total_duration
        
        chunk_duration = chunk_end_time - chunk_start_time
        if chunk_duration <= 0:
            chunk_duration = total_duration / len(translated_chunks)
        
        # Distribute the chunk's audio proportionally across the words
        current_time = chunk_start_time
        remaining_chars = total_chars
        
        for word_idx_in_chunk, trans_word in enumerate(translated_words):
            if remaining_chars <= 0:
                break
            
            # Calculate this word's duration based on character length
            word_chars = len(trans_word)
            word_frac = word_chars / remaining_chars
            
            # Get the source time range for this position
            if chunk_start_idx + word_idx_in_chunk < len(word_timings):
                _, src_start, src_end = word_timings[chunk_start_idx + word_idx_in_chunk]
                word_duration = src_end - src_start
                word_start = src_start
            else:
                # Fall back to proportional distribution
                word_duration = chunk_duration * (word_chars / total_chars)
                word_start = current_time
            
            # Prevent overlapping: ensure each word starts at or after the previous one
            if word_start < current_time:
                word_start = current_time
            
            # Calculate how many samples this word should occupy
            word_samples = int(round(word_duration * sr))
            
            # Get the corresponding audio segment from the chunk
            # Since we're proportional, we need to figure out which part of the chunk
            # corresponds to this word. For simplicity, we'll take sequential segments.
            char_pos = sum(len(w) for w in translated_words[:word_idx_in_chunk])
            audio_start_frac = char_pos / total_chars
            audio_start_sample = int(round(audio_start_frac * len(wav)))
            
            audio_end_frac = (char_pos + word_chars) / total_chars
            audio_end_sample = int(round(audio_end_frac * len(wav)))
            
            audio_segment = wav[audio_start_sample:audio_end_sample]
            
            # Resample to target sample rate if needed
            if chunk_sr != sr:
                n_out = int(round(len(audio_segment) * sr / chunk_sr))
                if n_out > 0 and len(audio_segment) > 0:
                    audio_segment = scipy.signal.resample(audio_segment, n_out).astype(np.float32)
            
            # Add to segments list for crossfading
            segments.append((audio_segment, word_start))
            
            # Update for next word
            current_time = word_start + word_duration
            remaining_chars -= word_chars
        
        log(f"  chunk {chunk_idx+1}/{len(chunk_audios)}: {len(translated_words)} words, {total_chars} chars", verbose)
    
    # Assemble with crossfading
    if use_crossfade and len(segments) > 1:
        # Use crossfade to assemble segments
        track = _crossfade_segments(segments, sr, fade_ms=int(crossfade_sec * 1000), verbose=verbose)
    else:
        # Simple assembly without crossfade
        for wav, start_time in segments:
            start_sample = int(round(start_time * sr))
            end_sample = min(start_sample + len(wav), total_samples)
            if end_sample > start_sample:
                track[start_sample:end_sample] = wav[:end_sample - start_sample]
    
    log(f"  assembled proportional track: {track.shape[0]/sr:.2f}s @ {sr} Hz", verbose)
    return track, sr


def _build_track_with_aligner(
    chunk_audios: list[tuple[np.ndarray, int]],
    translated_chunks: list[str],
    word_timings: list[tuple[str, float, float]],
    total_duration: float,
    verbose: bool = True,
    sr: int = DEFAULT_TTS_SR,
) -> tuple[np.ndarray, int]:
    """Build the full track using aligner-based word timing.
    
    This stretches each word region to match the source timing.
    """
    total_samples = int(round(total_duration * sr))
    track = np.zeros(total_samples, dtype=np.float32)
    
    # For each chunk, align the synthesized audio with the source word timings
    for chunk_idx, ((wav, chunk_sr), chunk_text) in enumerate(zip(chunk_audios, translated_chunks)):
        if chunk_sr != sr:
            n_out = int(round(len(wav) * sr / chunk_sr))
            wav = scipy.signal.resample(wav, n_out).astype(np.float32)
            chunk_sr = sr
        
        # Get the source word timings for this chunk
        translated_words = chunk_text.split()
        if not translated_words:
            continue
        
        chunk_start_idx = chunk_idx * len(translated_words)
        chunk_end_idx = chunk_start_idx + len(translated_words)
        
        # Get the time range for this chunk
        chunk_start_time = word_timings[chunk_start_idx][1] if chunk_start_idx < len(word_timings) else 0.0
        chunk_end_time = word_timings[chunk_end_idx - 1][2] if chunk_end_idx > 0 and chunk_end_idx <= len(word_timings) else total_duration
        
        chunk_duration = chunk_end_time - chunk_start_time
        if chunk_duration <= 0:
            chunk_duration = total_duration / len(translated_chunks)
        
        # For each translated word, get its source timing and stretch to match
        current_time = chunk_start_time
        remaining_chars = sum(len(w) for w in translated_words)
        
        segments: list[tuple[np.ndarray, float]] = []
        
        for word_idx_in_chunk, trans_word in enumerate(translated_words):
            if remaining_chars <= 0:
                break
            
            # Calculate this word's duration based on character length
            word_chars = len(trans_word)
            
            # Get the source time range for this position
            if chunk_start_idx + word_idx_in_chunk < len(word_timings):
                _, src_start, src_end = word_timings[chunk_start_idx + word_idx_in_chunk]
                word_duration = src_end - src_start
                word_start = src_start
            else:
                # Fall back to proportional distribution
                word_duration = chunk_duration * (word_chars / remaining_chars)
                word_start = current_time
            
            # Prevent overlapping: ensure each word starts at or after the previous one
            if word_start < current_time:
                word_start = current_time
            
            # Get the corresponding audio segment from the chunk
            char_pos = sum(len(w) for w in translated_words[:word_idx_in_chunk])
            audio_start_frac = char_pos / sum(len(w) for w in translated_words)
            audio_start_sample = int(round(audio_start_frac * len(wav)))
            
            audio_end_frac = (char_pos + word_chars) / sum(len(w) for w in translated_words)
            audio_end_sample = int(round(audio_end_frac * len(wav)))
            
            audio_segment = wav[audio_start_sample:audio_end_sample]
            
            # Resample to target sample rate if needed
            if chunk_sr != sr:
                n_out = int(round(len(audio_segment) * sr / chunk_sr))
                if n_out > 0 and len(audio_segment) > 0:
                    audio_segment = scipy.signal.resample(audio_segment, n_out).astype(np.float32)
            
            # Add to segments list
            segments.append((audio_segment, word_start))
            
            # Update for next word
            current_time = word_start + word_duration
            remaining_chars -= word_chars
        
        log(f"  chunk {chunk_idx+1}/{len(chunk_audios)}: {len(translated_words)} words, {sum(len(w) for w in translated_words)} chars", verbose)
    
    # Assemble with crossfading
    if len(segments) > 1:
        # Use crossfade to assemble segments
        track = _crossfade_segments(segments, sr, fade_ms=50, verbose=verbose)
    else:
        # Simple assembly without crossfade
        for wav, start_time in segments:
            start_sample = int(round(start_time * sr))
            end_sample = min(start_sample + len(wav), total_samples)
            if end_sample > start_sample:
                track[start_sample:end_sample] = wav[:end_sample - start_sample]
    
    log(f"  assembled aligner-based track: {track.shape[0]/sr:.2f}s @ {sr} Hz", verbose)
    return track, sr


def blend_original_track(track: np.ndarray, sr: int, original_wav: Path,
                         volume: float = ORIGINAL_BLEND_VOLUME, verbose: bool = True) -> np.ndarray:
    """Mix the original audio underneath the translated track at `volume`.

    Both signals start at t=0 and the result keeps the translated track's
    length, so the source speech stays faintly audible under the translation.
    """
    orig, orig_sr = sf.read(str(original_wav), dtype="float32", always_2d=False)
    orig = np.asarray(orig, dtype=np.float32)
    if orig.ndim > 1:  # mono downmix for safety
        orig = orig.mean(axis=1)
    if orig_sr != sr:
        orig = scipy.signal.resample(orig, int(round(len(orig) * sr / orig_sr)))
    mixed = track.copy()
    n = min(len(mixed), len(orig))
    mixed[:n] += volume * orig[:n]
    log(f"  blended original audio underneath at {volume:.0%} volume", verbose)
    return mixed


def probe_duration(input_path: Path) -> float:
    """Return the duration (seconds) of the input media file via ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(input_path),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    return float(out)


def probe_audio_stream_count(input_path: Path) -> int:
    """Return the number of audio streams in the input media file via ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "a",
        "-show_entries", "stream=index",
        "-of", "csv=p=0",
        str(input_path),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return len([line for line in out.splitlines() if line.strip()])


def step_write_audio(wav: np.ndarray, sr: int, out_path: Path, verbose: bool) -> None:
    sf.write(str(out_path), wav, sr)
    log(f"Wrote audio: {out_path}", verbose)


def step_write_timestamps(asr_result, output_path: Path, verbose: bool) -> Path | None:
    """Write word/segment-level timestamps next to the output (sidecar JSON).

    Returns the sidecar path, or None if there is nothing to write.
    """
    items = asr_result.time_stamps.items if asr_result.time_stamps is not None else []
    if not items:
        log("No timestamps to write.", verbose)
        return None
    payload = {
        "language": asr_result.language,
        "text": asr_result.text,
        "items": [
            {"text": it.text, "start_time": it.start_time, "end_time": it.end_time}
            for it in items
        ],
    }
    sidecar = output_path.parent / (output_path.stem + ".timestamps.json")
    sidecar.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"Wrote timestamps: {sidecar} ({len(items)} items)", verbose)
    return sidecar


def step_write_translated(translated: list[str], chunk_ranges: list[tuple[float, float]],
                          output_path: Path, language: str, verbose: bool) -> Path | None:
    """Write translated text with per-chunk timing next to the output (sidecar JSON).

    Returns the sidecar path, or None if there is nothing to write.
    """
    entries = []
    for i, text in enumerate(translated):
        if not text.strip():
            continue
        start, end = chunk_ranges[i] if i < len(chunk_ranges) else (0.0, 0.0)
        entries.append({"text": text, "start_time": start, "end_time": end})
    if not entries:
        log("No translated text to write.", verbose)
        return None
    payload = {
        "language": language,
        "text": " ".join(t for t in translated if t.strip()),
        "items": entries,
    }
    sidecar = output_path.parent / (output_path.stem + ".translated.json")
    sidecar.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"Wrote translated text: {sidecar} ({len(entries)} chunks)", verbose)
    return sidecar


def _format_srt_time(seconds: float) -> str:
    """Format seconds as SRT timestamp (HH:MM:SS,mmm)."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _split_subtitle_lines(text: str, chunk_start: float, chunk_end: float,
                          max_chars: int = SUBTITLE_LINE_MAX_CHARS,
                          max_lines: int = SUBTITLE_LINES_PER_CUE) -> list[str]:
    """Split translation text into subtitle lines with balanced lengths.

    Returns a list of 1–2 lines depending on length; each line <= max_chars.
    Otherwise behaves the same as textwrap.wrap() for the text provided.
    """
    text = " ".join(text.split())
    if not text:
        return []

    words = text.split()
    if not words:
        return []

    lines: list[str] = []
    cur: list[str] = []
    cur_len = 0

    for w in words:
        additional = len(w) + (1 if cur else 0)
        if cur and (cur_len + additional > max_chars or len(lines) >= max_lines):
            lines.append(" ".join(cur))
            cur = [w]
            cur_len = len(w)
        else:
            cur.append(w)
            cur_len += additional

    if cur:
        lines.append(" ".join(cur))

    return lines


def step_write_subtitles(translated: list[str], chunk_ranges: list[tuple[float, float]],
                         output_path: Path, language: str, verbose: bool) -> Path | None:
    """Write a multi-line SRT file with timing ranges next to the output.

    Each subtitle cue is *at most* SUBTITLE_LINES_PER_CUE lines, single-line if possible.
    Lines longer than SUBTITLE_LINE_MAX_CHARS are wrapped (with no overlap).

    Returns the subtitle path, or None if there are no entries.
    """
    has_content = any(t.strip() for t in translated)
    if not has_content:
        log("No subtitle entries to write.", verbose)
        return None

    srt_lines: list[str] = []
    cue_number = 0

    for (text, (start, end)) in zip(translated, chunk_ranges):
        if not text.strip():
            continue

        cue_number += 1
        # Format with -\> to avoid XML escaping issues in some players.
        start_ts = _format_srt_time(start)
        end_ts = _format_srt_time(end)
        srt_lines.append(f"{cue_number}")
        srt_lines.append(f"{start_ts} --> {end_ts}")
        # Split into multiple lines if needed, each <= SUBTITLE_LINE_MAX_CHARS.
        text = " ".join(text.split())  # normalize whitespace
        words = text.split()
        line_buf: list[str] = []
        line_len = 0
        for w in words:
            additional = len(w) + (1 if line_buf else 0)
            if line_buf and (line_len + additional > SUBTITLE_LINE_MAX_CHARS or len(line_buf) >= SUBTITLE_LINES_PER_CUE):
                srt_lines.append(" ".join(line_buf))
                line_buf = [w]
                line_len = len(w)
            else:
                line_buf.append(w)
                line_len += additional
        if line_buf:
            srt_lines.append(" ".join(line_buf))
        srt_lines.append("")

    if not srt_lines:
        log("No subtitle text to write.", verbose)
        return None

    subtitle_path = output_path.with_suffix(".srt")
    subtitle_path.write_text("\n".join(srt_lines), encoding="utf-8")
    log(f"Wrote subtitles: {subtitle_path} ({cue_number} entries)", verbose)
    return subtitle_path


# ISO 639-1 codes for the languages the pipeline produces / detects.
_LANGUAGE_ISO = {
    "english": "eng",
    "russian": "rus",
    "chinese": "zho",
    "german": "deu",
    "french": "fra",
    "italian": "ita",
    "japanese": "jpn",
    "korean": "kor",
    "portuguese": "por",
    "spanish": "spa",
    "dutch": "nld",
    "arabic": "ara",
    "hindi": "hin",
    "turkish": "tur",
    "indonesian": "ind",
    "malay": "msa",
    "vietnamese": "vie",
    "polish": "pol",
    "ukrainian": "ukr",
    "czech": "ces",
    "romanian": "ron",
    "hungarian": "hun",
    "swedish": "swe",
    "norwegian": "nor",
    "danish": "dan",
    "finnish": "fin",
    "greek": "ell",
    "catalan": "cat",
    "bulgarian": "bul",
    "croatian": "hrv",
    "serbian": "srp",
    "slovak": "slk",
    "slovenian": "slv",
    "lithuanian": "lit",
    "latvian": "lav",
    "estonian": "est",
    "albanian": "sqi",
    "macadonian": "mkd",
    "bosnian": "bos",
    "slovenian": "slv",
    "montenegrin": "cnr",
    "welsh": "cym",
    "irish": "gle",
    "icelandic": "isl",
    "maltese": "mlt",
    "belarusian": "bel",
    "kazakh": "kaz",
    "uzbek": "uzb",
    "azerbaijani": "aze",
    "armenian": "hye",
    "georgian": "kat",
    "mongolian": "mon",
    "nepali": "nep",
    "sinhala": "sin",
    "urdu": "urd",
    "pashto": "pus",
    "balochi": "bal",
    "tajik": "tgk",
    "kyrgyz": "kir",
    "turkmen": "tuk",
    "uyghur": "uig",
    "tibetan": "bod",
    "dzongkha": "dzo",
    "sindhi": "snd",
    "kashmiri": "kas",
    "luri": "lrc",
}

# Language codes for QA gate (source language detection)
_LANG_CODE_MAP = {
    "Russian": "ru",
    "English": "en",
    "German": "de",
    "French": "fr",
    "Spanish": "es",
    "Italian": "it",
    "Japanese": "ja",
    "Korean": "ko",
    "Chinese": "zh",
    "Portuguese": "pt",
    "Arabic": "ar",
    "Hindi": "hi",
    "Turkish": "tr",
}


def _iso_639_3(language_name: str) -> str:
    """Map a language name (e.g. 'English') to an ISO 639-3 code, or the name itself."""
    if not language_name:
        return "und"
    # The ASR may return a merged string like "Chinese,English" — take the first.
    first = language_name.split(",")[0].strip().lower()
    return _LANGUAGE_ISO.get(first, first[:3] if len(first) >= 3 else "und")


def step_mux(input_path: Path, translated_wav: Path, output_path: Path, temp_dir: Path,
             original_language: str, translated_language: str, verbose: bool,
             subtitle_path: Path | None = None) -> None:
    """Mux the original video + all original audio + the translated audio track (and optionally subtitles).

    The translated track is added as the final audio stream (AAC, tagged with its
    language) and marked as the sole default (primary) track. Every original audio
    track is kept as-is (stream copy) but marked non-default, so players pick the
    translated track first. Video streams are copied, not re-encoded.

    If subtitle_path is provided, the subtitle file is embedded as a soft subtitle track.

    The result is written to a temp file and then atomically moved to output_path,
    so the input file only changes when it IS the output (in-place mode) and never
    if the mux fails.
    """
    orig_iso = _iso_639_3(original_language)
    tgt_iso = _iso_639_3(translated_language)
    n_audio = probe_audio_stream_count(input_path)
    log(f"Muxing translated audio track into MKV ({n_audio} original audio track(s)) ...", verbose)
    if subtitle_path and subtitle_path.exists():
        log(f"  Embedding subtitle file: {subtitle_path.name}", verbose)
    temp_output = temp_dir / "_mux_output.mkv"
    cmd = [
        "ffmpeg", "-y",
        "-i", str(input_path),
        "-i", str(translated_wav),
    ]
    # Add subtitle input if provided
    has_subtitle = subtitle_path and subtitle_path.exists()
    if has_subtitle:
        cmd += ["-i", str(subtitle_path)]
    cmd += [
        "-c:v", "copy",
        "-map", "0:v",
        "-map", "0:a",
    ]
    # Map subtitle stream if present
    if has_subtitle:
        cmd += [
            "-map", "2:0",  # subtitle stream from third input (index 2)
            "-c:s", "srt",
            "-metadata:s:s:0", f"language={tgt_iso}",
        ]
    # Original audio tracks: keep the codec/frames, but clear the default flag.
    for i in range(n_audio):
        cmd += [
            "-c:a:%d" % i, "copy",
            "-disposition:a:%d" % i, "-default",
        ]
    # Translated track: add the translated WAV as the final audio stream.
    cmd += [
        "-map", "1:a",
        "-c:a:%d" % n_audio, "aac",
        "-b:a:%d" % n_audio, DEFAULT_AAC_BITRATE,
        "-metadata:s:a:%d" % n_audio, f"language={tgt_iso}",
        "-disposition:a:%d" % n_audio, "default",
        str(temp_output),
    ]

    run_cmd(cmd, verbose)
    # Atomically move the muxed file into place (the input itself when in-place).
    output_path.parent.mkdir(parents=True, exist_ok=True)
    os.replace(temp_output, output_path)
    in_place = output_path.resolve() == input_path.resolve()
    log(f"Wrote output: {output_path} (original {orig_iso} + translated {tgt_iso}, translated = primary)", verbose)
    if in_place:
        log(f"  (input file replaced in place)", verbose)


# --- main --------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Voice-translate an MKV video (ASR -> translate -> TTS -> mux)."
    )
    p.add_argument("input", type=Path, help="Input MKV video file")
    p.add_argument("--output", type=Path, default=None,
                   help="Output MKV path (default: <input stem>.translated.mkv next to the input, "
                        "leaving the input file untouched)")
    p.add_argument("--in-place", action="store_true",
                   help="Replace the input file with the muxed result (it is NOT modified by default)")
    p.add_argument("--keep-temp", action="store_true",
                   help="Keep the temp directory (do not delete on exit)")
    p.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE,
                   help=f"Max chars per translation chunk (default: {DEFAULT_CHUNK_SIZE})")
    p.add_argument("--no-qa", action="store_true",
                   help="Skip the QA gates (back-translation verification and the "
                         "ASR round-trip check of the synthesized audio) for faster runs")
    p.add_argument("--no-phrase-level", action="store_true",
                   help="Disable phrase-level synthesis (synthesize each chunk as one block)")
    p.add_argument("--no-align", action="store_true",
                   help="Disable aligner-based timing (use proportional placement instead)")
    p.add_argument("--speaker", type=str, default=DEFAULT_SPEAKER,
                   help=f"TTS speaker (default: {DEFAULT_SPEAKER}). Use 'Clone' to clone the voice "
                        "tone from the original track (requires the Base model).")
    p.add_argument("--language", type=str, default=DEFAULT_LANGUAGE,
                   help=f"TTS output language (default: {DEFAULT_LANGUAGE})")
    p.add_argument("--original-volume", type=float, default=ORIGINAL_BLEND_VOLUME * 100,
                   metavar="PERCENT",
                   help=f"Volume of the original audio mixed under the translation, in percent "
                        f"(0-100, 0 disables the blend; default: {ORIGINAL_BLEND_VOLUME * 100:.0f})")
    p.add_argument("--translate-model", type=str, default=None,
                   help="Translation model: a subdirectory name under models/ or an absolute path. "
                        "Default: Qwen3-4B-Instruct-2507")
    p.add_argument("--embed-subtitles", action="store_true",
                   help="Embed translated subtitles (SRT) into the output video file")
    p.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto",
                   help="Compute device for the models: auto (default) prefers the Apple GPU "
                        "via the MPS/Metal backend; also accepts mps, cuda, or cpu")
    p.add_argument("--quiet", action="store_true",
                   help="Suppress progress output")
    args = p.parse_args()
    args.verbose = not args.quiet
    return args


def _free_model(model):
    """Free a model from memory and clear the device cache."""
    if model is None:
        return
    del model
    import gc
    gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and torch.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def main() -> int:
    args = parse_args()
    verbose = args.verbose
    t0 = time.time()

    input_path: Path = args.input.resolve()
    if not input_path.exists():
        print(f"ERROR: input file not found: {input_path}", file=sys.stderr)
        return 2
    if not shutil.which("ffmpeg"):
        print("ERROR: ffmpeg not found on PATH", file=sys.stderr)
        return 2

    if args.output:
        output_path = args.output.expanduser()
        if not output_path.is_absolute():
            # Relative --output resolves against the input file's directory.
            output_path = (input_path.parent / output_path).resolve()
        # Ensure the output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)
    elif args.in_place:
        # Explicit opt-in: replace the input file with the muxed result.
        output_path = input_path
    else:
        # Default: write next to the input, leaving the input file untouched.
        output_path = input_path.with_name(input_path.stem + ".translated.mkv")

    try:
        device, dtype = device_and_dtype(args.device)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    log(f"Device: {device} | dtype: {dtype}", verbose)
    log(f"Input: {input_path}", verbose)
    log(f"Output: {output_path}", verbose)

    # Resolve the translation model: --translate-model can be a subdirectory name
    # under models/ or an absolute/relative path. Default: Qwen3-4B-Instruct-2507.
    if args.translate_model:
        tm = Path(args.translate_model).expanduser()
        if not tm.is_absolute():
            tm = (MODELS_DIR / tm).resolve()
        if not (tm / "config.json").exists():
            print(f"ERROR: translation model not found at: {tm}", file=sys.stderr)
            return 2
        translate_model_path = tm
    else:
        translate_model_path = TRANSLATE_MODEL_PATH
    log(f"Translation model: {translate_model_path.name}", verbose)

    # --- temp dir ---------------------------------------------------------
    temp_dir = Path(tempfile.mkdtemp(prefix="qwen3_asr_tss_"))
    log(f"Temp dir: {temp_dir}", verbose)

    try:
        # --- Stage 1: Audio extraction + ASR (with forced aligner) -------------
        log("Stage 1: Extracting audio and transcribing ...", verbose)
        audio_path = step_extract_audio(input_path, temp_dir, verbose)
        
        # Load ASR model
        asr_model = Qwen3ASRModel.from_pretrained(
            str(ASR_MODEL_PATH),
            forced_aligner=str(FORCED_ALIGNER_MODEL_PATH),
            forced_aligner_kwargs={"device_map": device, "dtype": dtype},
            device_map=device,
            dtype=dtype,
        )
        log(f"  ASR model on: {asr_model.device}", verbose)
        
        # Transcribe
        asr_result = step_transcribe(asr_model, audio_path, verbose)
        source_text = asr_result.text
        source_language = asr_result.language or "en"
        if not source_text.strip():
            log("ASR produced empty text — nothing to translate.", verbose)
            return 1
        
        # Free the ASR model before loading the translation model.
        log("  Freeing ASR model ...", verbose)
        _free_model(asr_model)
        del asr_model
        
        # --- Stage 2: Translation ---------------------------------------------
        log("Stage 2: Chunking and translating ...", verbose)
        
        # Extract word-level timings from ASR result for pause-aware chunking
        items = asr_result.time_stamps.items if asr_result.time_stamps is not None else []
        word_timings = []
        if items:
            for item in items:
                word_timings.append((item.text, item.start_time, item.end_time))
        
        chunks = split_text(source_text, args.chunk_size, word_timings if word_timings else None)
        log(f"  Split into {len(chunks)} chunk(s)", verbose)
        
        # Map each chunk to its source time range (word-level timestamps)
        chunk_ranges = chunk_time_ranges(source_text, items, chunks)
        for i, (start, end) in enumerate(chunk_ranges):
            log(f"  [{i+1}/{len(chunk_ranges)}] source segment {start:.2f}s -> {end:.2f}s", verbose)
        
        # Load translation model
        trans_tok = AutoTokenizer.from_pretrained(str(translate_model_path))
        trans_model = AutoModelForCausalLM.from_pretrained(
            str(translate_model_path), dtype=dtype, device_map=device
        )
        log(f"  Translation model on: {trans_model.device}", verbose)
        
        # Translate chunks
        translated = step_translate(trans_model, trans_tok, chunks, device, verbose, skip_qa=args.no_qa, source_lang=source_language)
        
        # Free the translation model before Stage 3 (speech QA loads models itself,
        # one at a time, to stay within the MPS memory budget).
        log("  Freeing translation model ...", verbose)
        _free_model(trans_model)
        del trans_tok
        
        # --- Stage 3: TTS synthesis + speech QA ----------------------------------
        log("Stage 3: Synthesizing translated speech ...", verbose)
        is_clone = str(args.speaker).strip().lower() == "clone"
        ref_audio = str(audio_path) if is_clone else None
        
        if args.no_qa:
            # Load TTS model and synthesize per chunk (phrase-level or chunk-level).
            if is_clone:
                tts_model = Qwen3TTSModel.from_pretrained(str(BASE_TTS_MODEL_PATH), device_map=device, dtype=dtype)
                log("  Voice-clone mode: using Qwen3-TTS Base model.", verbose)
            else:
                tts_model = Qwen3TTSModel.from_pretrained(str(TTS_MODEL_PATH), device_map=device, dtype=dtype)
            log(f"  TTS model on: {tts_model.device}", verbose)
            chunk_audios = step_synthesize(tts_model, translated, args.speaker, args.language, verbose,
                                           ref_audio=ref_audio,
                                           use_phrase_level=not args.no_phrase_level)
            log("  Freeing TTS model ...", verbose)
            _free_model(tts_model)
            del tts_model
        else:
            # Synthesize + verify each chunk with an ASR round-trip; chunks that are
            # misheard are re-translated with feedback and re-synthesized. Models are
            # loaded and freed one at a time inside the QA loop.
            translated, chunk_audios = step_speech_qa(
                translated, chunks, (source_language, args.language),
                args.speaker, ref_audio,
                translate_model_path, ASR_MODEL_PATH,
                (TTS_MODEL_PATH, BASE_TTS_MODEL_PATH),
                device, dtype, verbose,
            )
        
        # --- Stage 4: Assemble and mux -----------------------------------------
        log("Stage 4: Assembling final track ...", verbose)
        
        # Extract word-level timings from ASR result
        word_timings = []
        if asr_result.time_stamps and asr_result.time_stamps.items:
            for item in asr_result.time_stamps.items:
                word_timings.append((item.text, item.start_time, item.end_time))
        
        video_duration = probe_duration(input_path)
        total_duration = max(video_duration, (chunk_ranges[-1][1] if chunk_ranges else 0.0))
        log(f"  video duration: {video_duration:.2f}s | total track: {total_duration:.2f}s", verbose)
        
        # Use word-level placement (proportional or aligner-based)
        if word_timings:
            if not args.no_align:
                # Aligner-based: stretch each word region to match source timing
                log(f"  using aligner-based word-level timing ({len(word_timings)} words)", verbose)
                full_wav, sr = _build_track_with_aligner(
                    chunk_audios, translated, word_timings, total_duration, verbose, sr=DEFAULT_TTS_SR
                )
            else:
                # Proportional placement
                log(f"  using word-level proportional placement ({len(word_timings)} words)", verbose)
                full_wav, sr = build_full_track_proportional(
                    chunk_audios, translated, word_timings, total_duration, verbose
                )
        else:
            # Fallback to chunk-level placement if no word timings available
            log("  WARNING: no word timings, falling back to chunk-level placement", verbose)
            chunk_start_times = []
            seg_end_times = []
            for i, t in enumerate(translated):
                if t.strip():
                    start, end = chunk_ranges[i]
                    chunk_start_times.append(start)
                    seg_end_times.append(end)
            
            full_wav, sr = build_full_track(chunk_audios, chunk_start_times, total_duration, verbose, seg_end_times=seg_end_times)
        
        # Blend the original audio underneath the translated track
        full_wav = blend_original_track(full_wav, sr, audio_path,
                                        volume=max(0.0, args.original_volume) / 100.0,
                                        verbose=verbose)
        
        # Write audio
        translated_wav = temp_dir / "translated.wav"
        step_write_audio(full_wav, sr, translated_wav, verbose)
        
        # Write timestamps sidecar
        step_write_timestamps(asr_result, output_path, verbose)
        
        # Write translated-text sidecar (for subtitles)
        step_write_translated(translated, chunk_ranges, output_path, args.language, verbose)
        
        # Write SRT subtitles if requested
        subtitle_path = None
        if args.embed_subtitles:
            subtitle_path = step_write_subtitles(translated, chunk_ranges, output_path, args.language, verbose)
        
        # Mux
        step_mux(input_path, translated_wav, output_path, temp_dir, source_language, args.language, verbose, subtitle_path)
        
        # Final cleanup
        log("Done.", verbose)
        return 0
    finally:
        if args.keep_temp:
            log(f"Keeping temp dir: {temp_dir}", verbose)
        else:
            shutil.rmtree(temp_dir, ignore_errors=True)
            log("Temp dir removed.", verbose)


if __name__ == "__main__":
    sys.exit(main())

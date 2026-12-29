"""Tts module."""

from __future__ import annotations

import gc
from pathlib import Path
import numpy as np
from qwen_tts import Qwen3TTSModel
from .config import (DEFAULT_TTS_SR, TTS_BATCH_SIZE, PHRASE_SPLIT_CHARS, NEUTRAL_INSTRUCT,
                     PHRASE_FADE_SECONDS, TTS_RATE_PROBE_TEXT)
from .util import log
from .text import _split_into_phrases, _split_by_comma, _chars_per_second


def _tts_generate(tts_model, text: str, speaker: str, language: str,
                  ref_audio: str | None, use_clone: bool,
                  instruct: str | None = None, ref_text: str | None = None) -> tuple[np.ndarray | None, int]:
    """Call the Qwen3-TTS model to synthesize one text, returning (wav, sr) or (None, 0).

    Uses generate_voice_clone (with the reference audio) when `use_clone`, otherwise
    generate_custom_voice with the named speaker. Named speakers get a neutral,
    unemotional delivery by default (`instruct` or config.NEUTRAL_INSTRUCT, e.g.
    config.FAST_PACE_INSTRUCT for fast passages); voice cloning has no instruct
    parameter and copies the source delivery.

    Clone with a `ref_text` (the transcript of the reference audio) uses the
    in-context cloning path; `x_vector_only_mode=True` is only the fallback when
    no transcript is available - upstream documents it as reducing clone quality.
    """
    if use_clone:
        if ref_text:
            results, srate = tts_model.generate_voice_clone(
                text=[text], language=[language], ref_audio=ref_audio, ref_text=ref_text,
                x_vector_only_mode=False, non_streaming_mode=True,
            )
        else:
            results, srate = tts_model.generate_voice_clone(
                text=[text], language=[language], ref_audio=ref_audio,
                x_vector_only_mode=True, non_streaming_mode=True,
            )
    else:
        results, srate = tts_model.generate_custom_voice(
            text=[text], speaker=[speaker], language=[language],
            instruct=[instruct or NEUTRAL_INSTRUCT], non_streaming_mode=True,
        )
    if results:
        return np.asarray(results[0], dtype=np.float32), srate
    return None, 0


def trim_edges(wav: np.ndarray, sr: int, floor_db: float = -50.0, pad_s: float = 0.03) -> np.ndarray:
    """Trim leading/trailing near-silence (keeping `pad_s` of margin) so timing uses speech only."""
    idx = np.flatnonzero(np.abs(wav) > 10 ** (floor_db / 20))
    if idx.size == 0:
        return wav
    pad = int(pad_s * sr)
    return wav[max(0, idx[0] - pad): min(len(wav), idx[-1] + 1 + pad)]


def _edge_fades(wav: np.ndarray, sr: int, fade_s: float = PHRASE_FADE_SECONDS) -> np.ndarray:
    """Linear fade-in/out on a clip's edges so phrase joins do not click."""
    n = int(fade_s * sr)
    if n <= 1 or len(wav) < 2 * n:
        return wav
    out = wav.copy()
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def synthesize_units(tts_model, texts: list[str], speaker: str, language: str,
                     ref_audio: str | None = None, instructs: list[str] | None = None,
                     batch_size: int = TTS_BATCH_SIZE, phrase_level: bool = True,
                     verbose: bool = True,
                     speakers: list[str] | None = None,
                     phrase_timings: list | None = None,
                     ref_text: str | None = None) -> list[tuple[np.ndarray, int] | None]:
    """Synthesize dubbing units: batched TTS calls, optional per-unit style instruction.

    Units longer than PHRASE_SPLIT_CHARS are synthesized phrase by phrase (when
    `phrase_level`) and joined with short gaps (edge-faded so seams do not click).
    Several texts go into one TTS call (named speakers only; voice cloning stays
    sequential), which is ~2x faster than one call per unit. Units without an
    explicit instruct get the neutral, unemotional delivery (config.NEUTRAL_INSTRUCT).

    `speakers`, when given (named-speaker mode only), assigns a TTS voice per unit
    (e.g. one voice per diarized speaker); jobs are grouped by speaker so batches
    stay single-voice. `phrase_timings`, when given, is filled per input text with
    the measured (text, start_s, end_s) spans of its phrases relative to the unit
    start - the real cue boundaries for subtitles.

    Returns (wav, sr) per text with edge silence trimmed, or None where synthesis failed.
    """
    clone = str(speaker).strip().lower() == "clone"
    jobs: list[tuple[int, str, str, str]] = []      # (unit index, text, instruct, speaker)
    for i, text in enumerate(texts):
        if not text.strip():
            continue
        parts = (_split_into_phrases(text, max_phrase_chars=PHRASE_SPLIT_CHARS)
                 if phrase_level and len(text) > PHRASE_SPLIT_CHARS else [text])
        ins = (instructs[i] if instructs else "") or ""
        spk = speaker if clone else ((speakers[i] if speakers and i < len(speakers) else speaker) or speaker)
        jobs.extend((i, p, "" if clone else (ins or NEUTRAL_INSTRUCT), spk) for p in parts if p.strip())

    results: list[tuple[np.ndarray, int] | None] = [None] * len(jobs)

    def _one(k: int) -> None:
        i, p, ins, spk = jobs[k]
        try:
            wav, sr = _tts_generate(tts_model, p, spk, language, ref_audio, clone,
                                    ins or None, ref_text=ref_text)
            results[k] = (wav, sr) if wav is not None else None
        except Exception as e:  # noqa: BLE001
            log(f"    WARNING: TTS synthesis failed for unit {i + 1}: {e}", verbose)

    step = 1 if clone else max(1, batch_size)
    # Group jobs by speaker (first-appearance order) so each batch is single-voice.
    groups: dict[str, list[int]] = {}
    for k, job in enumerate(jobs):
        groups.setdefault(job[3], []).append(k)
    for spk, ks in groups.items():
        for b in range(0, len(ks), step):
            batch = ks[b:b + step]
            if len(batch) == 1:
                _one(batch[0])
                continue
            try:
                wavs, sr = tts_model.generate_custom_voice(
                    text=[jobs[k][1] for k in batch], speaker=[spk] * len(batch),
                    language=[language] * len(batch), instruct=[jobs[k][2] for k in batch],
                    non_streaming_mode=True,
                )
                for k, w in zip(batch, wavs):
                    results[k] = (np.asarray(w, dtype=np.float32), sr)
            except Exception as e:  # noqa: BLE001
                log(f"    WARNING: batched TTS failed ({e}); synthesizing one by one", verbose)
                for k in batch:
                    _one(k)

    out: list[tuple[np.ndarray, int] | None] = [None] * len(texts)
    if phrase_timings is not None:
        phrase_timings[:] = [None] * len(texts)
    for i in range(len(texts)):
        n_jobs = sum(1 for job in jobs if job[0] == i)
        parts = [(results[k], jobs[k][1]) for k, job in enumerate(jobs)
                 if job[0] == i and results[k] is not None]
        if not parts:
            if n_jobs:
                log(f"    WARNING: unit {i + 1}: all {n_jobs} phrase(s) failed", verbose)
            continue
        if len(parts) < n_jobs:
            log(f"    WARNING: unit {i + 1}: {len(parts)}/{n_jobs} phrases synthesized; "
                f"joining the remaining phrase(s) (missing phrase audio is not "
                f"re-synthesized here - speech QA verifies the joined unit)", verbose)
        (w0, sr), _ = parts[0]
        gap = np.zeros(int(0.12 * sr), dtype=np.float32)
        pieces: list[np.ndarray] = []
        spans: list[tuple[str, float, float]] = []
        t = 0.0
        for n, ((w, _sr), ptext) in enumerate(parts):
            if n:
                pieces.append(gap)
                t += 0.12
            trimmed = _edge_fades(trim_edges(w, sr), sr)
            pieces.append(trimmed)
            d = len(trimmed) / sr
            spans.append((ptext, t, t + d))
            t += d
        out[i] = (np.concatenate(pieces), sr)
        if phrase_timings is not None:
            phrase_timings[i] = spans
    return out


def _calibrate_probe(tts_model, speaker: str, language: str,
                     ref_audio: str | None, ref_text: str | None) -> float | None:
    """One probe synthesis of config.TTS_RATE_PROBE_TEXT; chars/sec or None."""
    text = TTS_RATE_PROBE_TEXT
    is_clone = str(speaker).strip().lower() == "clone"
    try:
        if is_clone:
            wav, sr = _tts_generate(tts_model, text, speaker, language, ref_audio,
                                    True, None, ref_text=ref_text)
        else:
            wav, sr = _tts_generate(tts_model, text, speaker, language, None, False, NEUTRAL_INSTRUCT)
    except Exception:  # noqa: BLE001
        return None
    if wav is None:
        return None
    trimmed = trim_edges(np.asarray(wav, dtype=np.float32), sr)
    dur = len(trimmed) / sr if sr else 0.0
    if dur <= 0:
        return None
    return len(text) / dur


def calibrate_chars_per_second(tts_model, speaker: str, language: str,
                                verbose: bool = True,
                                ref_audio: str | None = None,
                                ref_text: str | None = None) -> float | None:
    """Measure the speaker's actual spoken chars/sec on a fixed probe line.

    Synthesizes config.TTS_RATE_PROBE_TEXT twice and takes the faster rate:
    TTS synthesis is sampled, so a single slow probe (7.3 chars/sec vs 16.8
    on the same speaker) makes every slot capacity too tight and triggers
    suspect re-translations and condensation storms. The result is also
    clamped to 0.8x-1.25x the static LANG_CHARS_PER_SECOND estimate, so a
    pathological probe cannot make capacities unusable either way. Used by
    the (now default) rate calibration to replace the static estimate when
    computing per-unit slot capacities, so capacities reflect the voice
    that will actually speak the lines. In Clone mode the probe is
    synthesized through the voice-clone path with the reference
    audio/transcript.
    """
    rates = [r for r in (_calibrate_probe(tts_model, speaker, language, ref_audio, ref_text)
                         for _ in range(2)) if r]
    if not rates:
        log("  WARNING: TTS rate calibration produced no usable probe; "
            "using static rate estimate", verbose)
        return None
    rate, static = max(rates), _chars_per_second(language)
    lo, hi = 0.8 * static, 1.25 * static
    if not lo <= rate <= hi:
        log(f"  TTS rate calibration: measured {rate:.1f} chars/sec, outside "
            f"{lo:.1f}-{hi:.1f} (static estimate {static:.0f}); clamping", verbose)
        rate = min(hi, max(lo, rate))
    else:
        log(f"  TTS rate calibration: {len(TTS_RATE_PROBE_TEXT)} chars -> "
            f"{rate:.1f} chars/sec (probes: {', '.join(f'{r:.1f}' for r in rates)})", verbose)
    return rate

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
                     ref_audio: str | None, verbose: bool,
                     instruct: str | None = None) -> tuple[np.ndarray, int] | None:
    """Synthesize one text string to a (wav, sr) tuple, or None if the model failed."""
    try:
        use_clone = speaker.strip().lower() == "clone" and ref_audio
        wav, sr = _tts_generate(tts_model, text, speaker, language, ref_audio, use_clone, instruct)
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


"""Track module."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import soundfile as sf
import scipy.signal
from .config import ORIGINAL_BLEND_VOLUME, DEFAULT_TTS_SR, TEMPO_TOLERANCE, TEMPO_MAX_SHIFT
from .util import log


def _stretch_wav(wav: np.ndarray, sr: int, target_dur: float, verbose: bool = True) -> np.ndarray:
    """Time-stretch (or compress) a mono wav to `target_dur` seconds, preserving pitch.

    Uses librosa's STFT phase vocoder, which changes tempo without changing pitch.
    (Plain resampling — the old approach — changes both, producing chipmunk/bat
    voices.) Returns the original (un-stretched) audio if stretching fails.
    """
    current_dur = len(wav) / sr if sr > 0 else 0.0
    if current_dur <= 0 or target_dur <= 0:
        return wav

    rate = current_dur / target_dur  # >1 = speed up, <1 = slow down
    if abs(rate - 1.0) <= TEMPO_TOLERANCE:
        return wav

    try:
        import librosa
        stretched = librosa.effects.time_stretch(np.asarray(wav, dtype=np.float32), rate=rate)
        # time_stretch changes the length by 1/rate at the same sample rate; nudge
        # to the exact target length with a same-rate soxr resample (a tiny tempo
        # correction, negligible pitch effect).
        target_samples = int(round(target_dur * sr))
        if len(stretched) > 0 and abs(len(stretched) - target_samples) > max(1, int(0.005 * sr)):
            import soxr
            stretched = soxr.resample(stretched, sr, sr, target_samples)
        return np.asarray(stretched, dtype=np.float32)
    except Exception as e:
        log(f"    WARNING: time-stretch failed ({e}), keeping original tempo", verbose)
        return wav

def build_full_track(
    chunk_audios: list[tuple[np.ndarray, int]],
    chunk_start_times: list[float],
    total_duration: float,
    verbose: bool = True,
    sr_fallback: int = DEFAULT_TTS_SR,
    seg_end_times: list[float] | None = None,
    max_tempo_shift: float = TEMPO_MAX_SHIFT,
) -> tuple[np.ndarray, int]:
    """Place each synthesized chunk at its source start time, following the source timing.

    `chunk_audios` is a list of (wav, sr) for non-empty chunks.
    `chunk_start_times` is the matching list of source start times (seconds).
    `seg_end_times`, when given, holds each chunk's source segment end time;
    chunks whose natural duration deviates from the segment duration by more
    than TEMPO_TOLERANCE are time-stretched (pitch preserved) to fill the
    segment, with the tempo clamped to at most (1 + max_tempo_shift)× / at
    least (1 - max_tempo_shift)× of natural speed. Clamping keeps prosody
    intact: a chunk that would need a bigger shift plays at the clamped
    tempo (bounded overflow) instead of being crushed into the segment.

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

        start_sample = int(round(start_time * sr))

        # Match the source segment duration with a clamped tempo shift so the
        # translated track follows the original pacing (see TEMPO_MAX_SHIFT).
        if seg_end_times and idx < len(seg_end_times):
            seg_dur = seg_end_times[idx] - start_time
            audio_dur = len(wav) / sr
            if seg_dur > 0 and audio_dur > 0:
                rate = audio_dur / seg_dur  # >1: too long, speed up; <1: too short, slow down
                lo, hi = 1.0 - max_tempo_shift, 1.0 + max_tempo_shift
                clamped = min(max(rate, lo), hi)
                if abs(clamped - 1.0) > TEMPO_TOLERANCE:
                    target = audio_dur / clamped
                    was_clamped = clamped != rate
                    wav = _stretch_wav(wav, sr, target, verbose=verbose)
                    log(f"    chunk {idx+1}: {audio_dur:.2f}s -> {target:.2f}s "
                        f"(tempo x{clamped:.2f}{' (clamped)' if was_clamped else ''})", verbose)

        end_sample = min(start_sample + len(wav), total_samples)

        if end_sample <= start_sample:
            log(f"    WARNING: chunk starting at {start_time:.2f}s is outside the video", verbose)
            continue

        # Place the chunk on the timeline
        track[start_sample:end_sample] = wav[: end_sample - start_sample]

    log(f"  assembled full track: {track.shape[0]/sr:.2f}s @ {sr} Hz", verbose)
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

def _assemble_track(
    chunk_audios: list[tuple[np.ndarray, int]],
    translated: list[str],
    chunk_ranges: list[tuple[float, float]],
    total_duration: float,
    verbose: bool,
    tempo_match: bool = True,
    max_tempo_shift: float = TEMPO_MAX_SHIFT,
) -> tuple[np.ndarray, int]:
    """Place synthesized chunks on the timeline and return the assembled track.

    Returns the assembled audio track with each chunk placed at its source segment
    start time; when `tempo_match` is set, each chunk's tempo is nudged (clamped
    to `max_tempo_shift`) to follow the source segment duration, so the
    translated track tracks the original pacing without crushed prosody.
    """
    # Build the track by placing each chunk at its source start time, optionally
    # stretching it (clamped) to fill its source segment for pacing sync.
    chunk_start_times: list[float] = []
    chunk_end_times: list[float] = []
    for i, t in enumerate(translated):
        if t.strip():
            start, end = chunk_ranges[i]
            chunk_start_times.append(start)
            chunk_end_times.append(end)

    pacing = "matching source segment timing" if tempo_match else "at natural pacing"
    log(f"  assembling {len(chunk_audios)} chunk(s) {pacing}", verbose)
    return build_full_track(chunk_audios, chunk_start_times, total_duration, verbose,
                            seg_end_times=chunk_end_times if tempo_match else None,
                            max_tempo_shift=max_tempo_shift)


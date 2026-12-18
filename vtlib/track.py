"""Track module."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import soundfile as sf
import scipy.signal
from .config import (ORIGINAL_BLEND_VOLUME, DEFAULT_TTS_SR, TEMPO_TOLERANCE, TEMPO_MAX_SHIFT,
                     TEMPO_MAX_SLOWDOWN, PLACEMENT_GAP, PLACEMENT_MAX_DRIFT, PLACEMENT_HARD_MAX_SPEEDUP)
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

def place_dub_units(
    chunk_audios: list[tuple[np.ndarray, int]],
    starts: list[float],
    ends: list[float],
    next_starts: list[float],
    total_duration: float,
    verbose: bool = True,
    tempo_match: bool = True,
    max_tempo_shift: float = TEMPO_MAX_SHIFT,
    gap: float = PLACEMENT_GAP,
    max_drift: float = PLACEMENT_MAX_DRIFT,
    hard_max_speedup: float = PLACEMENT_HARD_MAX_SPEEDUP,
) -> tuple[np.ndarray, int, list[dict]]:
    """Place dub units on the timeline without ever overwriting one another.

    Each unit starts at its source start - or, if the previous unit is still
    playing, right after it (a "push"; the delay is the unit's drift). With
    `tempo_match`, a unit longer than its slot (time until the next unit's source
    start) is sped up to fit, at most x(1 + max_tempo_shift) - or up to
    `hard_max_speedup` while drift exceeds `max_drift`, so a pushed sequence catches
    up. A unit shorter than its source window is slowed down to fill it, but by no
    more than TEMPO_MAX_SLOWDOWN (stretched speech drawls; silence is better).
    Nothing is truncated except audio running past the end of the media.

    Returns (track, sr, placements): one dict per unit with start/end on the
    timeline, applied speed, natural duration, and drift.
    """
    if not chunk_audios:
        raise RuntimeError("No audio chunks to assemble.")
    sr = chunk_audios[0][1] or DEFAULT_TTS_SR
    total_samples = int(round(total_duration * sr))
    track = np.zeros(total_samples, dtype=np.float32)
    max_speedup = 1.0 + max(0.0, max_tempo_shift)
    min_speed = 1.0 - min(TEMPO_MAX_SLOWDOWN, max(0.0, max_tempo_shift))
    placements: list[dict] = []
    prev_end = None
    for i, (wav, chunk_sr) in enumerate(chunk_audios):
        wav = np.asarray(wav, dtype=np.float32)
        if chunk_sr != sr:
            wav = scipy.signal.resample(wav, int(round(len(wav) * sr / chunk_sr))).astype(np.float32)
        natural = len(wav) / sr
        start = starts[i] if prev_end is None else max(starts[i], prev_end + gap)
        drift = start - starts[i]
        speed = 1.0
        if tempo_match and natural > 0:
            avail = max(0.25, next_starts[i] - gap - start)
            if natural > avail:
                cap = hard_max_speedup if drift > max_drift else max_speedup
                speed = min(natural / avail, max(cap, max_speedup))
            elif ends[i] - start > natural:
                speed = max(natural / (ends[i] - start), min_speed)
            if abs(speed - 1.0) > TEMPO_TOLERANCE:
                wav = _stretch_wav(wav, sr, natural / speed, verbose=verbose)
            else:
                speed = 1.0
        placed = len(wav) / sr
        a = int(round(start * sr))
        if a >= total_samples:
            log(f"    WARNING: unit {i + 1} starts after the end of the media; dropped", verbose)
            placements.append({"start": start, "end": start, "speed": speed, "natural": natural,
                               "drift": drift, "cut": placed})
            continue
        b = min(total_samples, a + len(wav))
        track[a:b] = wav[: b - a]
        placements.append({"start": start, "end": start + placed, "speed": speed, "natural": natural,
                           "drift": drift, "cut": max(0.0, (a + len(wav) - total_samples) / sr)})
        if abs(speed - 1.0) > TEMPO_TOLERANCE or drift > 0.01:
            log(f"    unit {i + 1}: {natural:.2f}s -> {placed:.2f}s (x{speed:.2f})"
                + (f", pushed +{drift:.2f}s" if drift > 0.01 else ""), verbose)
        prev_end = start + placed

    drifts = [p["drift"] for p in placements]
    fast = sum(1 for p in placements if p["speed"] > 1.0 + TEMPO_TOLERANCE)
    log(f"  placed {len(placements)} unit(s): {fast} sped up (max x{max(p['speed'] for p in placements):.2f}), "
        f"drift mean {np.mean(drifts):.2f}s / max {max(drifts):.2f}s", verbose)
    return track, sr, placements


def _read_mono(path: Path, sr: int) -> np.ndarray:
    """Read an audio file as mono float32 at `sr` (soxr resampling: fast, low memory)."""
    import soxr
    wav, wav_sr = sf.read(str(path), dtype="float32", always_2d=False)
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if wav_sr != sr:
        wav = np.asarray(soxr.resample(wav, wav_sr, sr), dtype=np.float32)
    return wav


def _integrated_lufs(wav: np.ndarray, sr: int, work_dir: Path) -> float | None:
    """Integrated loudness (LUFS) of an in-memory signal (ffmpeg loudnorm measurement)."""
    from .media import _measure_loudness
    probe = work_dir / "_loudness_probe.wav"
    sf.write(str(probe), wav, sr, subtype="FLOAT")
    try:
        measured = _measure_loudness(probe)
    finally:
        probe.unlink(missing_ok=True)
    try:
        value = float(measured["input_i"]) if measured else None
    except (KeyError, TypeError, ValueError):
        return None
    return value if value is not None and np.isfinite(value) and value > -70.0 else None


def mix_dub_over_original(dub: np.ndarray, sr: int, voice_path: Path,
                          background_path: Path | None = None,
                          voice_volume: float = ORIGINAL_BLEND_VOLUME,
                          work_dir: Path | None = None,
                          verbose: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mix the dub over the original soundtrack; returns (mix, level-matched dub, bed).

    1. The dub is gain-matched to the integrated loudness of the original voice, so it
       replaces the original dialogue at the same level (raw TTS is typically ~10 dB
       quieter than mastered dialogue).
    2. The background stem (music/effects from vocal separation) is added at unity gain,
       keeping the original dialogue-to-background balance.
    3. The original voice is added at `voice_volume` of its own level - which, after
       step 1, is relative to the dub: 0.3 sits ~10 dB under it.

    Without a separated background, `voice_path` is the full original mix (voice and
    background together) and is added at `voice_volume`, as before. bed = what plays
    under the dub (background + original voice), at the same scale as the mix.
    """
    import tempfile
    tmp_ctx = tempfile.TemporaryDirectory() if work_dir is None else None
    probe_dir = Path(tmp_ctx.name) if tmp_ctx else work_dir
    try:
        voice = _read_mono(voice_path, sr)
        dub_lufs = _integrated_lufs(dub, sr, probe_dir)
        voice_lufs = _integrated_lufs(voice, sr, probe_dir)
    finally:
        if tmp_ctx:
            tmp_ctx.cleanup()

    gain_db = 0.0
    if dub_lufs is not None and voice_lufs is not None:
        gain_db = float(np.clip(voice_lufs - dub_lufs, -20.0, 20.0))
        log(f"  dub {dub_lufs:.1f} LUFS -> matched to original dialogue {voice_lufs:.1f} LUFS "
            f"({gain_db:+.1f} dB)", verbose)
    else:
        log("  WARNING: could not measure loudness; dub mixed without level matching", verbose)
    dub_matched = dub.astype(np.float32) * np.float32(10 ** (gain_db / 20))

    n = len(dub_matched)

    def _fit(x: np.ndarray) -> np.ndarray:
        out = np.zeros(n, dtype=np.float32)
        out[:min(n, len(x))] = x[:n]
        return out

    bed = _fit(voice) * np.float32(voice_volume)
    if background_path is not None and Path(background_path).exists():
        bed += _fit(_read_mono(background_path, sr))
        log(f"  mixed the dub over the original soundtrack: background stem at full level, "
            f"original voice at {voice_volume:.0%} under the dub", verbose)
    else:
        log(f"  mixed the dub over the original soundtrack: original audio at {voice_volume:.0%} "
            "under the dub (no separated background)", verbose)
    return dub_matched + bed, dub_matched, bed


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


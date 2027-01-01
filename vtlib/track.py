"""Track module."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import soundfile as sf
import scipy.signal
from .config import (ORIGINAL_BLEND_VOLUME, DEFAULT_TTS_SR, TEMPO_TOLERANCE, TEMPO_MAX_SHIFT,
                     TEMPO_MAX_SLOWDOWN, PLACEMENT_GAP, PLACEMENT_MAX_DRIFT, PLACEMENT_HARD_MAX_SPEEDUP,
                     PLACEMENT_TAIL_MAX_SPEEDUP, STEADY_PITCH_MIN_SHIFT, STEADY_PITCH_MAX_SHIFT,
                     STEADY_PITCH_FMIN, STEADY_PITCH_FMAX)
from .util import log


_rb_state: dict = {"warned": False}

def _time_stretch_np(wav: np.ndarray, rate: float, sr: int) -> np.ndarray:
    """Time-stretch via rubberband when available, else librosa's phase vocoder.

    Rubberband (pyrubberband over the `rubberband` CLI) keeps speech markedly
    cleaner at the 2-3x rates fast sources need; librosa's pure phase vocoder
    smears it. A missing package or binary falls back silently (logged once), so
    the stretch never fails over an optional dependency.
    """
    try:
        import pyrubberband
        out = pyrubberband.time_stretch(wav, sr, rate)
        if isinstance(out, tuple):
            out = out[0]
        out = np.asarray(out, dtype=np.float32)
        if out.ndim > 1:
            out = out.mean(axis=1)
        if len(out) == 0:
            raise RuntimeError("rubberband returned no audio")
        return out
    except Exception as e:  # noqa: BLE001
        if not _rb_state["warned"]:
            _rb_state["warned"] = True
            log(f"    rubberband time-stretch unavailable ({e}); using librosa phase vocoder")
        import librosa
        return np.asarray(librosa.effects.time_stretch(wav, rate=rate), dtype=np.float32)

def _stretch_wav(wav: np.ndarray, sr: int, target_dur: float, verbose: bool = True) -> np.ndarray:
    """Time-stretch (or compress) a mono wav to `target_dur` seconds, preserving pitch.

    Uses rubberband when available, else librosa's STFT phase vocoder - both change
    tempo without changing pitch. (Plain resampling — the old approach — changes
    both, producing chipmunk/bat voices.) Raises RuntimeError if stretching fails,
    so callers re-plan placement at natural speed instead of overwriting the
    previous unit with audio that did not actually fit its planned slot.
    """
    current_dur = len(wav) / sr if sr > 0 else 0.0
    if current_dur <= 0 or target_dur <= 0:
        return wav

    rate = current_dur / target_dur  # >1 = speed up, <1 = slow down
    if abs(rate - 1.0) <= TEMPO_TOLERANCE:
        return wav

    try:
        stretched = _time_stretch_np(np.asarray(wav, dtype=np.float32), rate, sr)
        # time_stretch changes the length by 1/rate at the same sample rate; nudge
        # to the exact target length with linear interpolation (a sub-1% change, so
        # the pitch effect is negligible). This used to be a same-rate soxr resample
        # with the target length as the 4th argument - but soxr.resample's 4th
        # parameter is `quality`, not a length: the call raised ValueError, the
        # except below swallowed it, and the whole stretch silently fell back to the
        # original tempo whenever librosa's frame quantization missed the target by
        # more than 5 ms (i.e. almost always).
        target_samples = int(round(target_dur * sr))
        if len(stretched) > 0 and abs(len(stretched) - target_samples) > max(1, int(0.005 * sr)):
            xi = np.linspace(0, len(stretched) - 1, target_samples)
            stretched = np.interp(xi, np.arange(len(stretched)), stretched).astype(np.float32)
        return np.asarray(stretched, dtype=np.float32)
    except Exception as e:
        log(f"    WARNING: time-stretch failed ({e})", verbose)
        raise RuntimeError(f"time-stretch failed: {e}") from e


def _median_f0(wav: np.ndarray, sr: int) -> float | None:
    """Median voiced fundamental frequency of a clip (YIN), or None when the
    estimate is unusable (too short, silent, or no voiced frames)."""
    import librosa
    wav = np.asarray(wav, dtype=np.float32)
    if len(wav) < int(0.4 * sr):
        return None
    try:
        f0 = librosa.yin(wav, fmin=STEADY_PITCH_FMIN, fmax=STEADY_PITCH_FMAX, sr=sr,
                         frame_length=2048, hop_length=512)
        rms = librosa.feature.rms(y=wav, frame_length=2048, hop_length=512)[0]
    except Exception:  # noqa: BLE001 - pitch normalization is best effort
        return None
    n = min(len(f0), len(rms))
    if n == 0:
        return None
    voiced = (rms[:n] > max(1e-4, 0.15 * float(np.percentile(rms[:n], 90))))
    vals = f0[:n][voiced]
    vals = vals[(vals >= STEADY_PITCH_FMIN) & (vals <= STEADY_PITCH_FMAX)]
    if len(vals) < 3:
        return None
    median = float(np.median(vals))
    return median if np.isfinite(median) and median > 0 else None


def normalize_unit_pitch(wavs: list[np.ndarray], sr: int, verbose: bool = True
                         ) -> tuple[list[np.ndarray], list[float]]:
    """Pull deviant unit median pitches toward the track's median pitch.

    Per-unit synthesis is sampled independently, so median pitches wander
    from unit to unit - the main audible sign that the dub's intonation
    keeps changing while the source stays steady. Units deviating more
    than STEADY_PITCH_MIN_SHIFT semitones are pitch-shifted (phase
    vocoder: duration and relative intonation contour preserved) toward
    the global median, capped at STEADY_PITCH_MAX_SHIFT. Best effort: any
    estimation/shift failure leaves that unit untouched.
    Returns (wavs, shifts) with shifts[k] the semitones applied to unit k.
    """
    medians = [_median_f0(w, sr) for w in wavs]
    usable = [m for m in medians if m]
    if len(usable) < 2:
        return list(wavs), [0.0] * len(wavs)
    target = float(np.median(usable))
    out: list[np.ndarray] = []
    shifts: list[float] = []
    n_shifted = 0
    for wav, median in zip(wavs, medians):
        if not median:
            out.append(wav)
            shifts.append(0.0)
            continue
        shift = 12.0 * np.log2(target / median)
        if abs(shift) <= STEADY_PITCH_MIN_SHIFT:
            out.append(wav)
            shifts.append(0.0)
            continue
        shift = float(np.clip(shift, -STEADY_PITCH_MAX_SHIFT, STEADY_PITCH_MAX_SHIFT))
        try:
            import librosa
            shifted = np.asarray(
                librosa.effects.pitch_shift(wav, sr=sr, n_steps=shift), dtype=np.float32)
            if len(shifted) == 0:
                raise RuntimeError("pitch shift returned no audio")
        except Exception as e:  # noqa: BLE001
            log(f"    WARNING: pitch normalization failed ({e}); keeping unit as-is",
                verbose)
            out.append(wav)
            shifts.append(0.0)
            continue
        out.append(shifted)
        shifts.append(round(shift, 3))
        n_shifted += 1
    if n_shifted:
        log(f"  pitch-normalized {n_shifted} unit(s) toward {target:.0f} Hz "
            f"(median pitch)", verbose)
    return out, shifts


def _fit_speed(natural: float, avail: float, window: float, cap: float, drift: float,
               min_speed: float, drift_hard: float, max_drift: float) -> float:
    """Speed-up (or never, by default, slow-down) factor a unit needs in its slot.

    Shared by the placement plan and the real pass so both compute identical speeds.
    A unit longer than its available window is sped up, capped at `cap` - or at
    `drift_hard` (catch-up) once its drift exceeds `max_drift`, so a pushed sequence
    can recover ground. A unit shorter than its window is never slowed down
    (TEMPO_MAX_SLOWDOWN = 0): it plays at natural speed and the rest is a pause.
    """
    if natural <= 0:
        return 1.0
    if natural > avail:
        c = max(cap, drift_hard) if drift > max_drift else cap
        return min(natural / avail, c)
    if window > natural:
        return max(natural / window, min_speed)
    return 1.0


def _plan_placement(durs: list[float], starts: list[float], ends: list[float],
                    next_starts: list[float], total_samples: int, sr: int, gap: float,
                    cap: float | None, drift_hard: float, max_drift: float,
                    min_speed: float) -> tuple[list[dict], list[int], float]:
    """Arithmetic-only mirror of the placement loop (no DSP): where each unit lands.

    `cap` None means natural speed only (tempo match off). Returns (plan, dropped,
    truncated_s): plan[i] = {"start", "placed", "speed", "drift"}, `dropped` lists
    the unit indices whose start would land past the end of the media, and
    `truncated_s` the seconds of audio that would run past the end. A dropped unit
    does not block the next one (prev_end is not advanced), exactly like the real
    pass. Truncation without a drop can only hit the last unit (an overflowing unit
    pushes the next one past the end), so the two together mean "content lost".
    """
    plan: list[dict] = []
    dropped: list[int] = []
    truncated_s = 0.0
    prev_end: float | None = None
    for i, natural in enumerate(durs):
        start = starts[i] if prev_end is None else max(starts[i], prev_end + gap)
        drift = start - starts[i]
        if cap is None:
            speed = 1.0
        else:
            speed = _fit_speed(natural, max(0.25, next_starts[i] - gap - start),
                               ends[i] - start, cap, drift, min_speed, drift_hard, max_drift)
        placed = natural / speed if speed > 0 else natural
        plan.append({"start": start, "placed": placed, "speed": speed, "drift": drift})
        a = int(round(start * sr))
        if a >= total_samples:
            dropped.append(i)
            continue
        truncated_s += max(0.0, (int(round((start + placed) * sr)) - total_samples) / sr)
        prev_end = start + placed
    return plan, dropped, truncated_s


def place_dub_units(
    chunk_audios: list[tuple[np.ndarray, int]],
    starts: list[float],
    ends: list[float],
    next_starts: list[float],
    total_duration: float,
    verbose: bool = True,
    tempo_match: bool = False,
    max_tempo_shift: float = TEMPO_MAX_SHIFT,
    gap: float = PLACEMENT_GAP,
    max_drift: float = PLACEMENT_MAX_DRIFT,
    hard_max_speedup: float = PLACEMENT_HARD_MAX_SPEEDUP,
    tail_max_speedup: float = PLACEMENT_TAIL_MAX_SPEEDUP,
    allow_extreme_tempo: bool = False,
    normalize_pitch: bool = False,
) -> tuple[np.ndarray, int, list[dict]]:
    """Place dub units on the timeline without ever overwriting one another.

    By default every unit plays at its natural speed (no time-stretch, no pitch
    correction): each unit starts at its source start - or, if the previous unit is
    still playing, right after it (a "push"; the delay is the unit's drift). With
    `tempo_match` (opt-in), a unit longer than its slot (time until the next unit's
    source start) is sped up to fit, at most x(1 + max_tempo_shift) - or up to
    `hard_max_speedup` while drift exceeds `max_drift`, so a pushed sequence catches
    up. A unit shorter than its window is never slowed down (TEMPO_MAX_SLOWDOWN = 0):
    it plays at natural speed and the rest of the slot is silence - a pause.

    When the plain cap would lose content past the end of the media - a unit
    dropped (its words never reach the listener) or a unit's tail truncated
    there - the tempo cap is ratcheted up in 0.25 steps (to at most
    `tail_max_speedup`) until nothing is lost. This ratchet is on by default:
    on very fast sources, compressing the units that overflow their slots is
    the lesser evil compared to silence and cut-off words. With
    `allow_extreme_tempo` the catch-up cap (`hard_max_speedup`) is unclamped;
    without it, the catch-up cap stays within 1 + max_tempo_shift.
    Only audio that still runs past the end of the media at the effective
    ceiling is truncated (with a short fade-out); a unit whose start still lands
    past the end is dropped, with a warning.

    Returns (track, sr, placements): one dict per unit with start/end on the
    timeline, applied speed, natural duration, drift, and seconds cut at the end.
    """
    if not chunk_audios:
        raise RuntimeError("No audio chunks to assemble.")
    sr = chunk_audios[0][1] or DEFAULT_TTS_SR
    total_samples = int(round(total_duration * sr))
    track = np.zeros(total_samples, dtype=np.float32)
    max_speedup = 1.0 + max(0.0, max_tempo_shift)
    min_speed = 1.0 - min(TEMPO_MAX_SLOWDOWN, max(0.0, max_tempo_shift))

    wavs: list[np.ndarray] = []
    for wav, chunk_sr in chunk_audios:
        wav = np.asarray(wav, dtype=np.float32)
        if chunk_sr != sr:
            wav = scipy.signal.resample(wav, int(round(len(wav) * sr / chunk_sr))).astype(np.float32)
        wavs.append(wav)
    pitch_shifts = [0.0] * len(wavs)
    if normalize_pitch:
        # Steady delivery: pull deviant median pitches toward the track
        # median before tempo planning (pitch shift preserves duration).
        wavs, pitch_shifts = normalize_unit_pitch(wavs, sr, verbose=verbose)
    durs = [len(w) / sr for w in wavs]

    # Pick the tempo cap: the plain cap first; ratchet it up in 0.25 steps when
    # that would lose content past the end of the media (a dropped unit or
    # audio truncated at the end - default on, bounded by tail_max_speedup -
    # see the docstring). Without allow_extreme_tempo the catch-up cap is
    # also clamped to the plain cap.
    effective_hard = hard_max_speedup if allow_extreme_tempo else min(hard_max_speedup, max_speedup)
    cap: float | None = max_speedup if tempo_match else None
    plan, dropped, truncated_s = _plan_placement(durs, starts, ends, next_starts, total_samples,
                                                 sr, gap, cap, effective_hard, max_drift, min_speed)
    if (dropped or truncated_s > 0) and tempo_match:
        tail_cap = max(max_speedup, tail_max_speedup)
        while (dropped or truncated_s > 0) and cap is not None and cap < tail_cap - 1e-9:
            cap = min(cap + 0.25, tail_cap)
            plan, dropped, truncated_s = _plan_placement(
                durs, starts, ends, next_starts, total_samples, sr, gap, cap,
                effective_hard, max_drift, min_speed)
        if dropped:
            log(f"    WARNING: {len(dropped)} unit(s) still start after the end of the media "
                f"even at x{cap:.2f}", verbose)
        elif truncated_s > 0:
            log(f"    WARNING: {truncated_s:.2f}s of dub audio still runs past the end of the "
                f"media even at x{cap:.2f}; it will be truncated", verbose)
        else:
            log(f"  placement ratcheted to x{cap:.2f} to keep every unit inside the media "
                f"(the source is faster than the dub can fill at natural pace)", verbose)
            if cap > hard_max_speedup + 1e-9:
                log(f"    WARNING: placement crushed units past the hard cap "
                    f"x{hard_max_speedup:.2f} (up to x{cap:.2f}) - the translations "
                    "are too long for their slots; condensation/translation "
                    "should shorten them instead of stretching the audio", verbose)

    placements: list[dict] = []
    n_dropped = 0
    prev_end: float | None = None
    for i, (wav, p) in enumerate(zip(wavs, plan)):
        natural = durs[i]
        speed = p["speed"]
        start = p["start"]
        if tempo_match and abs(speed - 1.0) > TEMPO_TOLERANCE:
            try:
                wav = _stretch_wav(wav, sr, natural / speed, verbose=verbose)
            except RuntimeError as e:
                # Stretch failed: play at natural speed and push this and later
                # units instead of overwriting the previous unit (the plan's
                # speed assumption did not hold).
                log(f"    WARNING: unit {i + 1}: {e}; playing at natural speed", verbose)
                speed = 1.0
        else:
            speed = 1.0
        placed = len(wav) / sr
        # Re-plan the start against the actual previous end: if a stretch fell
        # short of its planned speed, later units shift instead of overlapping.
        if prev_end is not None:
            start = max(start, prev_end + gap)
        drift = start - starts[i]
        a = int(round(start * sr))
        if a >= total_samples:
            log(f"    WARNING: unit {i + 1} starts after the end of the media; dropped", verbose)
            n_dropped += 1
            placements.append({"start": float(start), "end": float(start), "speed": float(speed),
                               "natural": float(natural), "drift": float(drift), "cut": float(placed),
                               "pitch_shift": float(pitch_shifts[i])})
            continue
        b = min(total_samples, a + len(wav))
        seg = wav[: b - a].copy()
        cut = max(0.0, (a + len(wav) - total_samples) / sr)
        if cut > 0:
            # Truncated at the end of the media: fade the tail out so the cut does not click.
            fade = min(int(0.05 * sr), len(seg) // 2)
            if fade > 0:
                seg[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        track[a:b] = seg
        placements.append({"start": float(start), "end": float(start + placed), "speed": float(speed),
                           "natural": float(natural), "drift": float(drift), "cut": float(cut),
                           "pitch_shift": float(pitch_shifts[i])})
        prev_end = start + placed
        if abs(speed - 1.0) > TEMPO_TOLERANCE or drift > 0.01:
            log(f"    unit {i + 1}: {natural:.2f}s -> {placed:.2f}s (x{speed:.2f})"
                + (f", pushed +{drift:.2f}s" if drift > 0.01 else "")
                + (f", truncated {cut:.2f}s at the end of the media" if cut > 0 else ""), verbose)

    drifts = [p["drift"] for p in placements]
    fast = sum(1 for p in placements if p["speed"] > 1.0 + TEMPO_TOLERANCE)
    log(f"  placed {len(placements)} unit(s): {fast} sped up (max x{max(p['speed'] for p in placements):.2f}), "
        f"drift mean {np.mean(drifts):.2f}s / max {max(drifts):.2f}s"
        + (f", {n_dropped} dropped" if n_dropped else ""), verbose)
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


def _duck_voice_under_dub(voice: np.ndarray, dub: np.ndarray, sr: int, depth: float) -> np.ndarray:
    """Scale the original voice down while the dub is active (sidechain-style duck).

    The dub's activity envelope (50 ms RMS windows, smoothed with a ~0.3 s box so
    brief gaps do not pump) drives the gain: where the dub plays, the original
    voice drops by up to `depth` of its level, so dubbed and original speech do
    not fight at the same moments. Returns a copy; the input is not modified.
    """
    if depth <= 0 or len(voice) == 0 or len(dub) == 0:
        return voice
    n = min(len(voice), len(dub))
    hop = max(1, int(0.05 * sr))
    m = n // hop * hop
    if m < hop:
        return voice
    dub_rms = np.sqrt((dub[:m].reshape(-1, hop).astype(np.float64) ** 2).mean(axis=1))
    level = float(np.percentile(dub_rms, 90)) if dub_rms.size else 0.0
    if level <= 0:
        return voice
    active = np.clip(dub_rms / level, 0.0, 1.0)
    try:
        import scipy.ndimage
        env = scipy.ndimage.uniform_filter1d(active, size=max(1, int(0.3 / 0.05)))
    except Exception:  # noqa: BLE001
        env = active
    gain = (1.0 - depth * env).astype(np.float32)
    out = voice.copy()
    k = min(len(gain) * hop, len(out))
    out[:k] *= np.repeat(gain, hop)[:k]
    return out


def mix_dub_over_original(dub: np.ndarray, sr: int, voice_path: Path,
                          background_path: Path | None = None,
                          voice_volume: float = ORIGINAL_BLEND_VOLUME,
                          work_dir: Path | None = None,
                          verbose: bool = True,
                          duck_depth: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mix the dub over the original soundtrack; returns (mix, level-matched dub, bed).

    1. The dub is gain-matched to the integrated loudness of the original voice, so it
       replaces the original dialogue at the same level (raw TTS is typically ~10 dB
       quieter than mastered dialogue).
    2. The background stem (music/effects from vocal separation) is added at unity gain,
       keeping the original dialogue-to-background balance.
    3. The original voice is added at `voice_volume` of its own level - which, after
       step 1, is relative to the dub: 0.3 sits ~10 dB under it. With `duck_depth` > 0
       the original voice is additionally scaled down by up to that fraction of its
       level while the dub is active (sidechain duck), so the two voices do not stack
       at the same moments.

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

    voice_bed = _fit(voice) * np.float32(voice_volume)
    if duck_depth > 0:
        voice_bed = _duck_voice_under_dub(voice_bed, dub_matched, sr, duck_depth)
        log(f"  original voice ducked by up to {duck_depth:.0%} while the dub plays", verbose)
    bed = voice_bed
    if background_path is not None and Path(background_path).exists():
        bed = bed + _fit(_read_mono(background_path, sr))
        log(f"  mixed the dub over the original soundtrack: background stem at full level, "
            f"original voice at {voice_volume:.0%} under the dub", verbose)
    else:
        log(f"  mixed the dub over the original soundtrack: original audio at {voice_volume:.0%} "
            f"under the dub (no separated background)", verbose)
    return dub_matched + bed, dub_matched, bed



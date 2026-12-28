#!/usr/bin/env python3
"""Measure the quality of a dubbing (voice translation) output.

Unlike test_translation_models.py (which checks that models *work*), this suite
measures how *good* the resulting audio is. It evaluates the translated track
produced by pipeline.py against objective, model-free metrics:

  signal     clipping rate, peak/dBFS, RMS, crest factor, silence-in-speech
  loudness   integrated LUFS, true peak, LRA (EBU R128 / ffmpeg loudnorm)
  alignment  speech-onset alignment vs. the source (energy-envelope correlation)
  coverage   fraction of source speech-event time that the dub actually covers
  tempo      how well the dub's speech onsets track the source's onsets
  energy     the dub's level on source-speech frames vs. the source's

The signal and loudness checks always run on the *product* (the finished mix that
goes into the output container). The fidelity checks (alignment / coverage /
tempo / energy) run on the dry *dub stem* when one is available - pipeline.py
writes `<output>.dub.wav` next to the product, and this suite auto-detects it (or
takes it with --dub). Measuring fidelity on the stem keeps the original-voice bed
(ducked source dialogue + background) out of the comparison: on the product the
bed is literally the source, so it inflates alignment and masks dub gaps. When no
stem exists the fidelity checks fall back to the product.

Usage:
    .venv/bin/python tests/test_dubbing_quality.py <original> <translated>
    .venv/bin/python tests/test_dubbing_quality.py <original> <translated> --dub <stem.wav>
    .venv/bin/python tests/test_dubbing_quality.py <original> <translated> --json report.json

Exit code is 0 only if every metric passes its threshold.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

# --- thresholds (what counts as "good enough" dubbing) -------------------------
# Loudness: the dub replaces the original dialogue, so its integrated loudness must
# match the source's (within tolerance). LOUDNORM_TARGET_LUFS (EBU R128
# dialogue-anchored) is only the fallback when the original cannot be measured.
LOUDNORM_TARGET_LUFS = -23.0          # EBU R128 fallback target (LUFS)
LOUDNORM_TOLERANCE_LUFS = 1.0       # acceptable deviation from the source/target
LOUDNORM_TRUE_PEAK_MAX = -1.5      # true-peak ceiling (dBTP)

# Signal quality.
CLIPPING_RATE_MAX = 0.1            # fraction of samples at |x| >= 0.999
PEAK_DBFS_MAX = -1.0              # max peak (dBFS); 0 dBFS = full scale

# Timing / sync.
ALIGNMENT_CORRELATION_MIN = 0.5  # minimum energy-envelope correlation

# Coverage: fraction of source speech-event time that the dub covers. A "source
# event" is a contiguous run of source speech at least COVERAGE_MIN_RUN_S long -
# shorter bursts are breaths / plosives / noise, not speech worth dubbing. An event
# counts as covered when the dub is active over at least COVERAGE_DUB_FRACTION of it.
# The fraction is deliberately lenient: a tempo-matched dub stretches speech and plays
# it burstily inside each slot, so it is not active on every frame of a source event.
COVERAGE_MIN = 0.90
COVERAGE_MIN_RUN_S = 0.4
COVERAGE_DUB_FRACTION = 0.3

# Tempo: the dub's speech onsets must track the source's. Measured as the median
# absolute deviation between each source speech onset and the dub. A source onset with
# the dub already playing counts as 0 (no delay); an onset with no dub onset inside the
# search window is charged the full search width.
TEMPO_ONSET_DEV_MAX = 0.35       # max median |onset deviation| (seconds)
TEMPO_ONSET_SEARCH_S = 1.5       # how far to look for a matching dub onset
TEMPO_ONSET_PRE_S = 0.15         # "dub already playing" look-behind window

# Energy: the dub's level on source-speech frames must match the source's. Restricting
# the comparison to source-active frames makes it invariant to the dub's duty cycle - a
# slot-filling dub is active longer than the source without being louder per frame.
ENERGY_RATIO_TOLERANCE_DB = 3.0  # max |energy_ratio - 1.0| in dB before it's flagged

# Analysis frame/hop for the energy/timing metrics.
_FRAME_MS, _HOP_MS = 50.0, 25.0
_SR = 16000  # analysis rate


# --- audio I/O ----------------------------------------------------------------
def _extract_audio(media_path: Path, out_path: Path, sr: int = 16000) -> None:
    """Extract audio from a media file (MKV, MP4, etc.) as 16 kHz mono wav."""
    subprocess.run(
        ["ffmpeg", "-nostdin", "-y", "-i", str(media_path),
         "-vn", "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", str(out_path)],
        check=True, capture_output=True,
    )


def _read_audio(path: Path, sr: int = 32000) -> tuple[np.ndarray, int]:
    """Read audio from any media file, resampled to *sr*, as float32 mono.

    WAV files are read directly (fast, no ffmpeg); containers (MKV/MP4/...)
    are extracted to a temporary WAV first.
    """
    if path.suffix.lower() in (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"):
        try:
            return _read_audio_generic(path, sr)
        except Exception:
            # Fall back to ffmpeg if the generic reader fails (e.g. exotic codec).
            pass
    if path.suffix.lower() in (".mkv", ".mp4", ".avi", ".mov", ".webm", ".m4a", ".aac"):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            _extract_audio(path, tmp_path, sr)
            wav, out_sr = _read_audio_generic(tmp_path, sr)
            return wav, out_sr
        finally:
            tmp_path.unlink(missing_ok=True)
    raise RuntimeError(f"Unsupported audio file: {path}")


def _read_audio_generic(path: Path, sr: int) -> tuple[np.ndarray, int]:
    """Read a media file with soundfile, resampled to *sr* if needed."""
    wav, orig_sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:  # strip stereo down to mono
        wav = wav.mean(axis=1)
    if orig_sr != sr:
        wav = _resample(wav, orig_sr, sr)
    return np.asarray(wav, dtype=np.float32), sr


def _to_mono(wav: np.ndarray, sr: int) -> np.ndarray:
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return wav


def _resample(wav: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    if sr == target_sr:
        return wav
    import scipy.signal
    n = int(round(len(wav) * target_sr / sr))
    return scipy.signal.resample(wav, n).astype(np.float32)


def _duration(wav: np.ndarray, sr: int) -> float:
    return len(wav) / float(sr) if sr > 0 and len(wav) else 0.0


# --- framing / energy -----------------------------------------------------------
def _frame_rms(x: np.ndarray, frame_ms: float, hop_ms: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (frame_times_s, rms_per_frame)."""
    frame = int(round(frame_ms * 1e-3 * _SR))
    hop = int(round(hop_ms * 1e-3 * _SR))
    if frame <= 0 or hop <= 0:
        return np.array([]), np.array([])
    if len(x) < frame:
        x = np.pad(x, (0, frame - len(x)))
    n = 1 + (len(x) - frame) // hop
    idx = np.arange(frame)[None, :] + np.arange(n)[:, None] * hop
    frames = x[idx]
    rms = np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1))
    times = (np.arange(n) * hop + frame / 2) / _SR
    return times, rms


def _speech_active_frames(rms: np.ndarray, rms_threshold: float = 0.02) -> np.ndarray:
    """Boolean mask of frames whose RMS energy exceeds a speech threshold."""
    if len(rms) == 0:
        return np.array([], dtype=bool)
    threshold = max(rms_threshold, float(np.percentile(rms, 25)) * 1.5)
    return rms > threshold


def _runs_of_true(mask: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous [start, end) frame indices of the True runs in *mask*."""
    if not mask.any():
        return []
    padded = np.concatenate(([0], mask.view(np.int8), [0]))
    idx = np.flatnonzero(np.diff(padded))
    return list(zip(idx[0::2], idx[1::2]))


def _rising_edges(mask: np.ndarray, hop_s: float) -> np.ndarray:
    """Times (s) of the mask's False->True transitions (speech onsets)."""
    if not mask.any():
        return np.array([])
    padded = np.concatenate(([0], mask.view(np.int8)))
    rising = np.flatnonzero(np.diff(padded) == 1)
    return rising * hop_s


# --- signal quality metrics -------------------------------------------------------
def measure_signal_quality(wav: np.ndarray, sr: int) -> dict:
    """Clipping, level, and dynamics measurements."""
    x = _to_mono(wav, sr).astype(np.float32)
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    rms = float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0
    peak_db = 20 * np.log10(peak) if peak > 1e-6 else -120.0
    rms_db = 20 * np.log10(rms) if rms > 1e-6 else -120.0
    crest_db = peak_db - rms_db

    clip = np.sum(np.abs(x) >= 0.999)
    clip_rate = float(clip) / max(len(x), 1)
    return {
        "peak_dbfs": round(peak_db, 2),
        "rms_dbfs": round(rms_db, 2),
        "crest_dbfs": round(crest_db, 2),
        "clipping_rate": round(clip_rate, 6),
        "num_clip_samples": int(clip),
        "duration_s": round(_duration(x, sr), 3),
    }


# --- loudness (EBU R128 / ffmpeg loudnorm) ----------------------------------------
def measure_loudness(wav_path: Path) -> dict:
    """Integrated loudness via ffmpeg loudnorm (two-pass: measure then report)."""
    cmd = ["ffmpeg", "-nostdin", "-i", str(wav_path), "-af", "loudnorm=print_format=json", "-f", "null", "-"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stderr
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"error": "loudnorm measurement failed"}
    # loudnorm prints its JSON report to stderr at the end.
    matches = re.findall(r'\{[^{}]*"input_i"[^{}]*\}', out, re.DOTALL)
    if not matches:
        return {"error": "could not parse loudnorm output"}
    try:
        j = json.loads(matches[-1])
        return {
            "input_i": float(j.get("input_i", -999)),
            "input_tp": float(j.get("input_tp", -999)),
            "input_lra": float(j.get("input_lra", 0)),
            "input_thresh": float(j.get("input_thresh", -999)),
            "target_offset": float(j.get("target_offset", 0)),
        }
    except (json.JSONDecodeError, ValueError):
        return {"error": "could not parse loudnorm JSON"}


# --- fidelity metrics (source vs. the dub stem / product) --------------------------
def _measure_envelope_alignment(o_rms: np.ndarray, f_rms: np.ndarray, hop_s: float) -> dict:
    """Energy-envelope correlation and best lag between source and fidelity track.

    The RMS envelopes themselves are correlated, not binarised activity masks: masks
    lose speech's burst structure and correlate near zero even for a correctly timed
    dub (a stretched dub fills slots continuously while the source is bursty).
    """
    n = min(len(o_rms), len(f_rms))
    o_rms, f_rms = o_rms[:n], f_rms[:n]
    denom_o = float(np.sqrt((o_rms ** 2).sum()))
    denom_f = float(np.sqrt((f_rms ** 2).sum()))
    corr = float((o_rms * f_rms).sum() / (denom_o * denom_f)) if denom_o > 0 and denom_f > 0 else 0.0
    best_lag, best_corr = 0, corr
    for lag in range(-20, 21):
        if lag == 0:
            continue
        a = o_rms[max(0, -lag):n - max(0, lag)]
        b = f_rms[max(0, lag):n - max(0, -lag)]
        if len(a) < 8:
            continue
        da = float(np.sqrt((a ** 2).sum()))
        db = float(np.sqrt((b ** 2).sum()))
        if da <= 0 or db <= 0:
            continue
        c = float((a * b).sum() / (da * db))
        if c > best_corr:
            best_corr, best_lag = c, lag
    return {
        "envelope_correlation": round(corr, 4),
        "best_lag_s": round(best_lag * hop_s, 3),
    }


def _measure_event_coverage(o_act: np.ndarray, f_act: np.ndarray, hop_s: float) -> dict:
    """Fraction of source speech-event time the dub covers (see COVERAGE_* docs)."""
    total = covered = 0.0
    n_events = kept = 0
    for a, b in _runs_of_true(o_act):
        n_events += 1
        dur_s = (b - a) * hop_s
        if dur_s < COVERAGE_MIN_RUN_S:
            continue
        kept += 1
        total += dur_s
        if float(np.mean(f_act[a:b])) >= COVERAGE_DUB_FRACTION:
            covered += dur_s
    return {
        "event_coverage": round(covered / total, 4) if total > 0 else 0.0,
        "source_events": n_events,
        "kept_events": kept,
        "event_time_s": round(total, 3),
    }


def _measure_onset_tempo(o_act: np.ndarray, f_act: np.ndarray, hop_s: float) -> dict:
    """Median |source-onset - dub-onset| deviation (see TEMPO_* docs)."""
    o_on = _rising_edges(o_act, hop_s)
    f_on = _rising_edges(f_act, hop_s)
    if len(o_on) == 0:
        return {"error": "no source speech onsets"}
    devs = []
    for s in o_on:
        lo = max(0, int((s - TEMPO_ONSET_PRE_S) / hop_s))
        hi = min(len(f_act), int((s + hop_s) / hop_s) + 1)
        if f_act[lo:hi].any():
            devs.append(0.0)  # dub already playing at the source onset -> no delay
            continue
        if len(f_on) == 0:
            devs.append(TEMPO_ONSET_SEARCH_S)
            continue
        d = np.abs(f_on - s)
        j = int(np.argmin(d))
        devs.append(float(d[j]) if d[j] <= TEMPO_ONSET_SEARCH_S else TEMPO_ONSET_SEARCH_S)
    devs = np.asarray(devs, dtype=np.float64)
    return {
        "onset_median_dev_s": round(float(np.median(devs)), 4),
        "onset_max_dev_s": round(float(np.max(devs)), 4),
        "source_onsets": int(len(o_on)),
    }


def _measure_source_energy(o_rms: np.ndarray, f_rms: np.ndarray, o_act: np.ndarray) -> dict:
    """Dub RMS on source-speech frames vs. the source's (duty-cycle invariant)."""
    if not o_act.any():
        return {"error": "no source speech frames"}
    o_e = float(np.sqrt(np.mean(o_rms[o_act] ** 2)))
    f_e = float(np.sqrt(np.mean(f_rms[o_act] ** 2)))
    return {"source_frame_energy_ratio": round(f_e / o_e, 4) if o_e > 0 else 0.0}


def measure_fidelity(original_path: Path, fidelity_path: Path) -> dict:
    """Alignment / coverage / tempo / energy between the source and the fidelity track.

    The fidelity track is the dry dub stem when available, else the product. Both are
    read once and analysed together so the activity masks and frames line up.
    """
    o_wav, o_sr = _read_audio(original_path, _SR)
    f_wav, f_sr = _read_audio(fidelity_path, _SR)
    if o_sr != _SR:
        o_wav = _resample(o_wav, o_sr, _SR)
    if f_sr != _SR:
        f_wav = _resample(f_wav, f_sr, _SR)
    o_wav = _to_mono(o_wav, _SR)
    f_wav = _to_mono(f_wav, _SR)

    _, o_rms = _frame_rms(o_wav, _FRAME_MS, _HOP_MS)
    _, f_rms = _frame_rms(f_wav, _FRAME_MS, _HOP_MS)
    n = min(len(o_rms), len(f_rms))
    if n == 0:
        return {"error": "one of the tracks is empty"}
    o_rms, f_rms = o_rms[:n], f_rms[:n]
    hop_s = _HOP_MS / 1000.0

    o_act = _speech_active_frames(o_rms)
    f_act = _speech_active_frames(f_rms)

    return {
        "alignment": _measure_envelope_alignment(o_rms, f_rms, hop_s),
        "coverage": _measure_event_coverage(o_act, f_act, hop_s),
        "tempo": _measure_onset_tempo(o_act, f_act, hop_s),
        "energy": _measure_source_energy(o_rms, f_rms, o_act),
    }


def _detect_dub_stem(translated_path: Path) -> Path | None:
    """pipeline.py writes the dry dub stem as `<output>.dub.wav` next to the product."""
    candidate = translated_path.parent / (translated_path.stem + ".dub.wav")
    return candidate if candidate.exists() else None


# --- full evaluation ----------------------------------------------------------------
def evaluate(original_path: Path, translated_path: Path, dub_path: Path | None = None,
             language: str = "ru") -> dict:
    """Run all metrics and return a structured report.

    `dub_path` is the dry dub stem used for the fidelity checks; when it is None the
    stem is auto-detected next to `translated_path`, and when no stem exists the
    fidelity checks fall back to the product.
    """
    t0 = time.time()

    fidelity_path = translated_path
    fidelity_is_stem = False
    if dub_path is not None:
        dp = Path(dub_path)
        if not dp.exists():
            return {"error": f"dub stem not found: {dp}"}
        fidelity_path = dp
        fidelity_is_stem = True
    else:
        detected = _detect_dub_stem(translated_path)
        if detected is not None:
            fidelity_path = detected
            fidelity_is_stem = True

    orig_info = _read_audio(original_path)
    trans_info = _read_audio(translated_path)

    report = {
        "original": str(original_path),
        "translated": str(translated_path),
        "fidelity_track": "stem" if fidelity_is_stem else "product",
        "fidelity_path": str(fidelity_path),
        "original_duration_s": round(_duration(orig_info[0], orig_info[1]), 3),
        "translated_duration_s": round(_duration(trans_info[0], trans_info[1]), 3),
    }

    # Signal quality + loudness: always on the product (what goes into the container).
    report["signal"] = measure_signal_quality(trans_info[0], trans_info[1])
    report["loudness_original"] = measure_loudness(original_path)
    report["loudness_translated"] = measure_loudness(translated_path)

    # Fidelity: alignment / coverage / tempo / energy on the stem (or product fallback).
    fid = measure_fidelity(original_path, fidelity_path)
    if "error" in fid:
        report["alignment"] = {"error": fid["error"]}
        report["coverage"] = {"error": fid["error"]}
        report["tempo"] = {"error": fid["error"]}
        report["energy"] = {"error": fid["error"]}
    else:
        report["alignment"] = fid["alignment"]
        report["coverage"] = fid["coverage"]
        report["tempo"] = fid["tempo"]
        report["energy"] = fid["energy"]

    # Pass/fail for each metric.
    # Loudness: the translated track replaces the original dialogue, so its integrated
    # loudness must match the source's (within tolerance); the absolute EBU target is
    # only the fallback when the original cannot be measured. True peak stays under
    # the ceiling either way.
    loud_trans = report["loudness_translated"]
    loud_orig = report.get("loudness_original", {})
    passing_loudness = False
    if "input_i" in loud_trans:
        try:
            ref = float(loud_orig["input_i"])
        except (KeyError, TypeError, ValueError):
            ref = LOUDNORM_TARGET_LUFS
        passing_loudness = (
            abs(loud_trans.get("input_i", -999) - ref) <= LOUDNORM_TOLERANCE_LUFS
            and loud_trans.get("input_tp", -999) <= LOUDNORM_TRUE_PEAK_MAX
        )

    # Signal quality: no clipping, peak under ceiling.
    passing_clipping = bool(report["signal"]["clipping_rate"] <= CLIPPING_RATE_MAX)
    passing_peak = bool(report["signal"]["peak_dbfs"] <= PEAK_DBFS_MAX)

    align = report.get("alignment", {})
    cov = report.get("coverage", {})
    tempo = report.get("tempo", {})
    energy = report.get("energy", {})

    passing_alignment = "error" not in align and \
        align.get("envelope_correlation", 0) >= ALIGNMENT_CORRELATION_MIN
    passing_coverage = "error" not in cov and cov.get("event_coverage", 0) >= COVERAGE_MIN
    passing_tempo = "error" not in tempo and \
        tempo.get("onset_median_dev_s", 1e9) <= TEMPO_ONSET_DEV_MAX
    # source_frame_energy_ratio is a linear ratio, so the dB tolerance converts
    # to a multiplicative band: 10^(+-3/20 dB) = 0.71..1.41 (not 1.0 +- 3/20).
    _energy_band = 10 ** (ENERGY_RATIO_TOLERANCE_DB / 20.0)
    passing_energy = "error" not in energy and \
        1.0 / _energy_band <= energy.get("source_frame_energy_ratio", 0) <= _energy_band

    passing_signals = [passing_clipping, passing_peak, passing_loudness,
                       passing_alignment, passing_coverage, passing_tempo, passing_energy]

    report["checks"] = {
        "clipping_rate": bool(passing_clipping),
        "peak_dbfs": bool(passing_peak),
        "loudness": bool(passing_loudness),
        "alignment": bool(passing_alignment),
        "coverage": bool(passing_coverage),
        "tempo": bool(passing_tempo),
        "energy": bool(passing_energy),
    }
    report["pass"] = bool(all(passing_signals))
    report["evaluation_seconds"] = round(time.time() - t0, 3)

    return report


# --- CLI ----------------------------------------------------------------------------
def main() -> int:
    p = argparse.ArgumentParser(description="Measure dubbing quality of a translated audio track.")
    p.add_argument("original", type=Path, help="Path to the original audio/video file")
    p.add_argument("translated", type=Path, help="Path to the translated (product) audio/video file")
    p.add_argument("--dub", type=Path, default=None,
                   help="Dry dub stem for the fidelity checks (default: auto-detect "
                        "<translated>.dub.wav next to the product)")
    p.add_argument("--language", "-l", default="ru", help="Language code for ASR (default: ru)")
    p.add_argument("--json", "-j", type=Path, default=None, help="Write report to JSON file")
    args = p.parse_args()

    if not args.original.exists():
        print(f"ERROR: original file not found: {args.original}", file=sys.stderr)
        return 2
    if not args.translated.exists():
        print(f"ERROR: translated file not found: {args.translated}", file=sys.stderr)
        return 2
    if args.dub is not None and not args.dub.exists():
        print(f"ERROR: dub stem not found: {args.dub}", file=sys.stderr)
        return 2

    report = evaluate(args.original, args.translated, dub_path=args.dub)
    if "error" in report:
        print(f"ERROR: {report['error']}", file=sys.stderr)
        return 2

    # Print human-readable summary.
    in_l = report.get("loudness_original", {})
    tr_l = report.get("loudness_translated", {})
    sig = report["signal"]
    align = report["alignment"]
    cov = report["coverage"]
    tempo = report["tempo"]
    energy = report["energy"]

    print(f"  /original: {report['original_duration_s']:.2f}s")
    print(f"  /translated: {report['translated_duration_s']:.2f}s")
    print(f"  /fidelity: {report['fidelity_track']} ({report['fidelity_path']})")
    print()
    print(f"  /signal: peak={sig['peak_dbfs']:.2f} dBFS  RMS={sig['rms_dbfs']:.2f} dBFS  "
          f"crest={sig['crest_dbfs']:.2f} dB  clip={sig['clipping_rate']*100:.3f}%")
    print(f"  /loudness: orig={in_l.get('input_i', '?')} LUFS  "
          f"trans={tr_l.get('input_i', '?')} LUFS  "
          f"true-peak={tr_l.get('input_tp', '?')} dBTP")
    print(f"  /alignment: correlation={align.get('envelope_correlation', 0):.4f}  "
          f"lag={align.get('best_lag_s', 0):.3f}s")
    print(f"  /coverage: event_coverage={cov.get('event_coverage', 0):.4f}  "
          f"({cov.get('kept_events', 0)}/{cov.get('source_events', 0)} events, "
          f"{cov.get('event_time_s', 0):.2f}s)")
    print(f"  /tempo: onset_median_dev={tempo.get('onset_median_dev_s', '?')}s  "
          f"max={tempo.get('onset_max_dev_s', '?')}s")
    print(f"  /energy: source_frame_ratio={energy.get('source_frame_energy_ratio', '?')}")

    checks = report.get("checks", {})
    n_pass = sum(1 for v in checks.values() if v)
    n_total = len(checks)
    status = "PASS" if report.get("pass") else "FAIL"
    print(f"\n  [{status}] {n_pass}/{n_total} checks passed")
    if not report.get("pass"):
        failed = [k for k, v in checks.items() if not v]
        print(f"  failed: {', '.join(failed)}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"  Wrote {args.json}")

    return 0 if report.get("pass") else 1


if __name__ == "__main__":
    sys.exit(main())
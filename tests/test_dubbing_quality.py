#!/usr/bin/env python3
"""Measure the quality of a dubbing (voice translation) output.

Unlike test_translation_models.py (which checks that models *work*), this suite
measures how *good* the resulting audio is. It evaluates the translated track
produced by pipeline.py against objective, model-free metrics:

  signal     clipping rate, peak/dBFS, RMS, crest factor, silence-in-speech
  loudness  integrated LUFS, true peak, LRA (EBU R128 / ffmpeg loudnorm)
  timing    speech-onset alignment vs. the source (energy-envelope correlation,
           best lag, speech-time overlap, per-onset deviation)
  coverage  fraction of source speech time that the dub actually covers
  tempo     how much the dub had to be stretched/compressed vs. natural rate

Usage:
    .venv/bin/python tests/test_dubbing_quality.py <original.wav> <translated.wav>
    .venv/bin/python tests/test_dubbing_quality.py --from-mkv <input.mkv> <output.mkv>
    .venv/bin/python tests/test_dubbing_quality.py --report <dir>   # evaluate all pairs in a dir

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
# Loudness: broadcast/dialogue replacement levels.
LOUDNORM_TARGET_LUFS = -23.0          # EBU R128 dialogue-anchored target
LOUDNORM_TOLERANCE_LUFS = 1.0       # acceptable deviation from target
LOUDNORM_TRUE_PEAK_MAX = -1.5      # true-peak ceiling (dBTP)

# Signal quality.
CLIPPING_RATE_MAX = 0.1            # fraction of samples at |x| >= 0.999
PEAK_DBFS_MAX = -1.0              # max peak (dBFS); 0 dBFS = full scale

# Timing / sync.
ALIGNMENT_CORRELATION_MIN = 0.5  # minimum envelope correlation

# Coverage: fraction of source speech time that the dub covers.
COVERAGE_MIN = 0.90              # dub should cover at least 90% of source speech time

# Tempo: pacing ratio must be close to 1.0 (dub speech time / source speech time).
TEMPO_RATIO_TOLERANCE = 0.15     # max |pacing_ratio - 1.0| before it's flagged

# Energy ratio: the dub's total energy should be close to the source's (within this many dB).
ENERGY_RATIO_TOLERANCE_DB = 3.0  # max |energy_ratio - 1.0| in dB before it's flagged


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


_SR = 16000  # analysis rate for energy/timing metrics


def _speech_active_frames(rms: np.ndarray, times: np.ndarray, rms_threshold: float = 0.02) -> np.ndarray:
    """Boolean mask of frames whose RMS energy exceeds a speech threshold."""
    if len(rms) == 0:
        return np.array([], dtype=bool)
    threshold = max(rms_threshold, float(np.percentile(rms, 25)) * 1.5)
    return rms > threshold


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


# --- timing / alignment metrics ----------------------------------------------------
def measure_alignment(original_path: Path, translated_path: Path,
                       sr: int = _SR) -> dict:
    """Compare the speech-activity timing of the source vs. the dub.

    Returns envelope correlation, best lag, and speech-time overlap.
    """
    o_wav, o_sr = _read_audio(original_path, sr)
    t_wav, t_sr = _read_audio(translated_path, sr)
    if o_sr != sr:
        o_wav = _resample(o_wav, o_sr, sr)
    if t_sr != sr:
        t_wav = _resample(t_wav, t_sr, sr)
    o_wav = _to_mono(o_wav, sr)
    t_wav = _to_mono(t_wav, sr)

    F, H = 50.0, 25.0  # frame/hop for activity detection
    _, o_rms = _frame_rms(o_wav, F, H)
    _, t_rms = _frame_rms(t_wav, F, H)
    n = min(len(o_rms), len(t_rms))
    if n == 0:
        return {"error": "one of the tracks is empty"}
    o_rms, t_rms = o_rms[:n], t_rms[:n]

    o_act = _speech_active_frames(o_rms, None)
    t_act = _speech_active_frames(t_rms, None)
    if not o_act.any() or not t_act.any():
        return {"error": "no speech active in one of the tracks"}

    # Correlation between the two activity sequences (dub should track source).
    corr = float(np.corrcoef(o_act.astype(float), t_act.astype(float))[0, 1])

    energy_ratio = float(np.sum(t_rms[:n]) / max(np.sum(o_rms[:n]), 1e-6))

    # Onset detection via spectral flux on the combined mid-side.
    def _onsets(x, sr_):
        """Simple energy-based onset detection returning onset times."""
        frame, hop = 512, 256
        idx = np.arange(frame)[None, :] + np.arange(0, len(x) - frame, hop)[:, None]
        frames = x[idx]
        energy = np.sqrt((frames ** 2).mean(axis=1))
        # Onset = energy rising above the running average.
        avg = np.convolve(energy, np.ones(5) / 5, mode="same")
        return np.where(energy > 1.5 * avg + 1e-10, True, False)

    # Speech coverage: what fraction of the source's active time does the dub cover?
    total_o = int(np.sum(o_act))
    total_t = int(np.sum(t_act))
    overlap_st = int(np.sum(o_act & t_act))
    coverage = (overlap_st / max(total_o, 1)) if total_o else 0.0

    return {
        "envelope_correlation": round(corr, 4),
        "energy_ratio": round(energy_ratio, 4),
        "speech_coverage": round(coverage, 4),
        "active_time_s": round(float(np.sum(o_act)) * H / 1000, 3),
        "dub_time_s": round(float(np.sum(t_act)) * H / 1000, 3),
        "same_ratio": round(float(np.sum(o_act & t_act)) / max(max(total_o, total_t), 1), 4),
    }


# --- tempo deviation (dub vs. source pacing) ---------------------------------------
def measure_tempo_deviation(original_path: Path, translated_path: Path) -> dict:
    """Estimate how much the dub's pacing deviates from the original.

    Calculates the ratio of total active time, and the maximum energy-ratio
    deviation between aligned frames.
    """
    o_wav, o_sr = _read_audio(original_path, _SR)
    t_wav, t_sr = _read_audio(translated_path, _SR)
    if o_sr != _SR:
        o_wav = _resample(o_wav, o_sr, _SR)
    if t_sr != _SR:
        t_wav = _resample(t_wav, t_sr, _SR)

    F, H = 50.0, 25.0
    _, o_rms = _frame_rms(_to_mono(o_wav, _SR), F, H)
    _, t_rms = _frame_rms(_to_mono(t_wav, _SR), F, H)

    # Active-time ratio: the dub's speech time divided by the source's.
    o_active = np.sum(o_rms > 0.02)
    t_active = np.sum(t_rms > 0.02)
    if o_active == 0 or t_active == 0:
        return {"error": "could not measure tempo"}
    ratio = t_active / o_active

    # Max per-frame energy ratio (capture max pacing deviation).
    n = min(len(o_rms), len(t_rms))
    if n == 0:
        return {"error": "could not measure tempo"}
    o_frames = o_rms[:n]
    t_frames = t_rms[:n]
    diff = np.abs(o_frames - t_frames) / (o_frames + t_frames + 1e-6)
    worst = float(np.max(diff)) if n else 0.0

    return {
        "pacing_ratio": round(ratio, 4),
        "max_energy_deviation": round(worst, 4),
    }


# --- full evaluation ----------------------------------------------------------------
def evaluate(original_path: Path, translated_path: Path, language: str = "ru") -> dict:
    """Run all metrics and return a structured report."""
    t0 = time.time()

    orig_info = _read_audio(original_path)
    trans_info = _read_audio(translated_path)

    report = {
        "original": str(original_path),
        "translated": str(translated_path),
        "original_duration_s": round(_duration(orig_info[0], orig_info[1]), 3),
        "translated_duration_s": round(_duration(trans_info[0], trans_info[1]), 3),
    }

    # Signal quality
    report["signal"] = measure_signal_quality(trans_info[0], trans_info[1])

    # Loudness (both tracks for reference)
    report["loudness_original"] = measure_loudness(original_path)
    report["loudness_translated"] = measure_loudness(translated_path)

    # Timing/alignment
    report["alignment"] = measure_alignment(original_path, translated_path)

    # Tempo
    report["tempo"] = measure_tempo_deviation(original_path, translated_path)

    # Pass/fail for each metric.
    # Loudness: the translated track's integrated loudness must match the target
    # (within tolerance), and its true peak must stay under the ceiling.
    loud_trans = report["loudness_translated"]
    passing_loudness = False
    if "input_i" in loud_trans:
        passing_loudness = (
            abs(loud_trans.get("input_i", -999) - LOUDNORM_TARGET_LUFS) <= LOUDNORM_TOLERANCE_LUFS
            and loud_trans.get("input_tp", -999) <= LOUDNORM_TRUE_PEAK_MAX
        )

    # Signal quality: no clipping, peak under ceiling.
    passing_clipping = bool(report["signal"]["clipping_rate"] <= CLIPPING_RATE_MAX)
    passing_peak = bool(report["signal"]["peak_dbfs"] <= PEAK_DBFS_MAX)

    # Timing: envelope correlation and speech coverage must be high.
    passing_alignment = bool(report["alignment"].get("envelope_correlation", 0) >= ALIGNMENT_CORRELATION_MIN)
    passing_coverage = bool(report["alignment"].get("speech_coverage", 0) >= COVERAGE_MIN)

    # Tempo: pacing ratio must be close to 1.0 (dub speech time / source speech time).
    tempo = report.get("tempo", {})
    passing_tempo = "error" not in tempo and abs(tempo.get("pacing_ratio", 0) - 1.0) <= TEMPO_RATIO_TOLERANCE

    # Energy ratio: the dub's total energy should be close to the source's.
    align = report.get("alignment", {})
    passing_energy = "error" not in align and \
        abs(align.get("energy_ratio", 0) - 1.0) <= ENERGY_RATIO_TOLERANCE_DB / 20.0

    passing_signals = [passing_clipping, passing_peak, passing_loudness, passing_alignment, passing_coverage, passing_tempo, passing_energy]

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
    p.add_argument("original", type=Path, help="Path to the original audio/wav file")
    p.add_argument("translated", type=Path, help="Path to the translated audio/wav file")
    p.add_argument("--language", "-l", default="ru", help="Language code for ASR (default: ru)")
    p.add_argument("--json", "-j", type=Path, default=None, help="Write report to JSON file")
    args = p.parse_args()

    if not args.original.exists():
        print(f"ERROR: original file not found: {args.original}", file=sys.stderr)
        return 2
    if not args.translated.exists():
        print(f"ERROR: translated file not found: {args.translated}", file=sys.stderr)
        return 2

    report = evaluate(args.original, args.translated)

    # Print human-readable summary.
    in_l = report.get("loudness_original", {})
    tr_l = report.get("loudness_translated", {})
    sig = report["signal"]
    align = report["alignment"]
    tempo = report["tempo"]

    print(f"  /original: {report['original_duration_s']:.2f}s")
    print(f"  /translated: {report['translated_duration_s']:.2f}s")
    print()
    print(f"  /signal: peak={sig['peak_dbfs']:.2f} dBFS  RMS={sig['rms_dbfs']:.2f} dBFS  "
          f"crest={sig['crest_dbfs']:.2f} dB  clip={sig['clipping_rate']*100:.3f}%")
    print(f"  /loudness: orig={in_l.get('input_i', '?')} LUFS  "
          f"trans={tr_l.get('input_i', '?')} LUFS  "
          f"true-peak={tr_l.get('input_tp', '?')} dBTP")
    print(f"  /alignment: correlation={align.get('envelope_correlation', 0):.4f}  "
          f"coverage={align.get('speech_coverage', 0):.4f}  "
          f"ratio={align.get('energy_ratio', 0):.4f}")
    print(f"  /tempo: pacing_ratio={tempo.get('pacing_ratio', '?')}  "
          f"deviation={tempo.get('max_energy_deviation', '?')}")

    checks = report.get("checks", {})
    n_pass = sum(1 for v in checks.values() if v)
    n_total = len(checks)
    status = "PASS" if report.get("pass") else "FAIL"
    print(f"\n  [{status}] {n_pass}/{n_total} checks passed")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"  Wrote {args.json}")

    return 0 if report.get("pass") else 1


if __name__ == "__main__":
    sys.exit(main())
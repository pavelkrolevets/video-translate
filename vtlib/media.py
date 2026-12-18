"""Media module."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
import scipy.signal
from .config import DEFAULT_AUDIO_SR, LOUDNORM_PEAK_LIMIT_DBFS
from .util import log, run_cmd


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

def _measure_loudness(path: Path) -> dict | None:
    """Measure integrated loudness (LUFS) of an audio file via ffmpeg's loudnorm (pass 1).

    Returns the measured values dict, or None on failure.
    """
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-i", str(path),
        "-af", "loudnorm=print_format=json",
        "-f", "null", "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError:
        return None
    # loudnorm prints its JSON report to stderr; find the last {...} block.
    text = proc.stderr
    start = text.rfind("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None

def normalize_loudness(wav_path: Path, target_i: float, sr: int, verbose: bool = True,
                       peak_limit_dbfs: float = LOUDNORM_PEAK_LIMIT_DBFS) -> bool:
    """Iterative loudness normalization to a target LUFS: exact gain + peak limiter.

    Measures the track's integrated loudness, computes the exact gain needed
    to reach the target, and applies it with a transparent volume filter followed
    by a lookahead limiter (ceiling `peak_limit_dbfs`, delay-compensated, no
    auto-level), so a large gain can never clip. Iterates up to 3 times to converge
    within 0.3 dB of the target; the limiter also runs once when the loudness is
    already on target but the true peak is above the ceiling.
    The file is rewritten as 16-bit PCM.
    """
    limit = 10 ** (peak_limit_dbfs / 20)
    limited = False
    for iteration in range(3):
        measured = _measure_loudness(wav_path)
        if not measured or "input_i" not in measured:
            log("  WARNING: loudness measurement failed; skipping normalization", verbose)
            return False

        current_i = float(measured["input_i"])
        try:
            current_tp = float(measured.get("input_tp", "-inf"))
        except ValueError:
            current_tp = float("-inf")
        delta = target_i - current_i

        if abs(delta) < 0.3 and (limited or current_tp <= peak_limit_dbfs):
            log(f"  loudness converged to {current_i:.2f} LUFS (target {target_i:.2f}, "
                f"true peak {current_tp:.1f} dBTP)", verbose)
            return True

        log(f"  normalization iteration {iteration + 1}: {current_i:.2f} -> {target_i:.2f} LUFS "
            f"(gain {delta:+.2f} dB, peak ceiling {peak_limit_dbfs:.1f} dBFS)", verbose)

        # Exact gain (volume=XdB; positive = gain, negative = cut), then the limiter.
        # The volume filter accepts values in the range [-64, 64] dB; clamp to be safe.
        gain_db = max(-64.0, min(64.0, delta))

        # The limiter runs at 4x the sample rate: a sample-peak limiter at the native
        # rate leaves inter-sample overs (true peak ~0.6 dB above the ceiling on dubbed
        # speech); oversampled, true peak stays within ~0.1 dB of the ceiling.
        tmp = wav_path.with_suffix(".norm.wav")
        cmd = [
            "ffmpeg", "-nostdin", "-y", "-i", str(wav_path),
            "-af", (f"volume={gain_db:.2f}dB,aresample={4 * sr},"
                    f"alimiter=limit={limit:.4f}:level=0:latency=1:attack=5:release=50,"
                    f"aresample={sr}"),
            "-ar", str(sr), "-c:a", "pcm_s16le",
            str(tmp),
        ]
        limited = True
        try:
            subprocess.run(cmd, capture_output=True, check=True)
            tmp.replace(wav_path)
        except subprocess.CalledProcessError as e:
            log(f"  WARNING: loudness normalization failed: {e}", verbose)
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            return False

    # Final check: if we still haven't converged after 3 iterations, warn but accept.
    measured = _measure_loudness(wav_path)
    if measured and "input_i" in measured:
        final_i = float(measured["input_i"])
        if abs(final_i - target_i) > 0.5:
            log(f"  WARNING: loudness normalization did not fully converge "
                f"({final_i:.2f} vs target {target_i:.2f})", verbose)

    return True

def step_write_audio(wav: np.ndarray, sr: int, out_path: Path, verbose: bool,
                     subtype: str | None = None) -> None:
    """Write a WAV; pass subtype="FLOAT" to keep peaks above full scale for a later limiter."""
    sf.write(str(out_path), wav, sr, subtype=subtype)
    log(f"Wrote audio: {out_path}", verbose)


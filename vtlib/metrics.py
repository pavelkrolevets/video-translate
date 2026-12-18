"""Metrics module."""

from __future__ import annotations

import numpy as np
from .util import log


def measure_audio_quality(wav: np.ndarray, sr: int, verbose: bool = True) -> dict:
    """Measure basic audio quality metrics for a waveform.

    Returns a dict with:
      - peak_dbfs: peak amplitude in dB FS (0 = full scale)
      - rms_dbfs: RMS amplitude in dB FS
      - crest_factor_db: peak / RMS ratio (dynamic range headroom)
      - clipping_rate: fraction of samples at or near 0 dBFS
      - silence_ratio: fraction of "silent" samples (< -40 dBFS)

    Also logs warnings if any metric is suspicious.
    """
    if len(wav) == 0:
        return {"peak_dbfs": -np.inf, "rms_dbfs": -np.inf, "crest_factor_db": 0.0,
                "clipping_rate": 0.0, "silence_ratio": 1.0}

    # Measure peak and RMS in dB FS.
    peak = np.max(np.abs(wav))
    rms = np.sqrt(np.mean(wav ** 2))

    # Convert to dB FS (avoid log of zero).
    peak_dbfs = 20 * np.log10(peak) if peak > 0 else -np.inf
    rms_dbfs = 20 * np.log10(rms) if rms > 0 else -np.inf

    # Crest factor: peak / RMS (in dB) indicates dynamic range and headroom.
    crest_factor_db = peak_dbfs - rms_dbfs

    # Clipping rate: fraction of samples at or near 0 dBFS (|x| >= 0.99).
    clipping_threshold = 0.99
    clipping_samples = np.sum(np.abs(wav) >= clipping_threshold)
    clipping_rate = float(clipping_samples) / len(wav)

    # Silence/noise floor: fraction of samples below -40 dBFS.
    silence_threshold_db = -40.0
    silence_threshold = 10.0 ** (silence_threshold_db / 20.0)
    silent_samples = np.sum(np.abs(wav) < silence_threshold)
    silence_ratio = float(silent_samples) / len(wav)

    metrics = {
        "peak_dbfs": round(float(peak_dbfs), 1),
        "rms_dbfs": round(float(rms_dbfs), 1),
        "crest_factor_db": round(float(crest_factor_db), 1),
        "clipping_rate": round(clipping_rate, 4),
        "silence_ratio": round(silence_ratio, 4),
    }

    # Warn if any metric is suspicious.
    if peak_dbfs > -1.0:
        log(f"  WARNING: peak dBFS ({peak_dbfs:.1f}) is too hot, risking distortion", verbose)
    # The pipeline measures the final, loudness-normalized track: speech at a typical
    # -14..-18 LUFS has an RMS around -15..-19 dBFS, so only flag over-compressed levels.
    if rms_dbfs > -12.0:
        log(f"  WARNING: RMS dBFS ({rms_dbfs:.1f}) is too hot, risking distortion", verbose)
    if clipping_rate > 0.1:
        log(f"  WARNING: clipping rate ({clipping_rate:.2%}) exceeds 10%, you will hear distortion", verbose)

    return metrics


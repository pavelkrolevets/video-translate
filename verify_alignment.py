#!/usr/bin/env python3
"""Verify alignment quality of translated audio vs original.

Compares speech-activity envelopes between source and translated tracks,
measuring correlation, lag, and overlap. A well-aligned translation should
have high correlation and minimal lag.

Usage:
    .venv/bin/python verify_alignment.py original.mkv translated.mkv
    .venv/bin/python verify_alignment.py original.wav translated.wav
    .venv/bin/python verify_alignment.py original.mp3 translated.flac
"""

import sys
import numpy as np
import subprocess


def extract_audio_mono(path: str, sr: int = 16000) -> np.ndarray:
    """Extract audio from media file, mono float32 at target sample rate."""
    out = subprocess.run([
        "ffmpeg", "-v", "error", "-i", path,
        "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"
    ], capture_output=True)
    return np.frombuffer(out.stdout, dtype=np.float32).copy()


def envelope(x: np.ndarray, window: int, hop: int) -> np.ndarray:
    """Compute RMS envelope with a given window and hop size."""
    if len(x) < window:
        return np.array([np.sqrt(np.mean(x ** 2))]) if len(x) > 0 else np.array([0.0])
    
    n = (len(x) - window) // hop + 1
    env = np.zeros(n, dtype=np.float32)
    for i in range(n):
        start = i * hop
        env[i] = np.sqrt(np.mean(x[start:start + window] ** 2))
    return env


def correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Cross-correlation of two signals, returns best correlation score."""
    n = min(len(x), len(y))
    if n == 0:
        return 0.0
    
    x = x[:n]
    y = y[:n]
    
    # Normalize
    x = x - np.mean(x)
    y = y - np.mean(y)
    
    denom = np.sqrt(np.sum(x ** 2) * np.sum(y ** 2))
    if denom == 0:
        return 0.0
    
    return float(np.sum(x * y) / denom)


def best_lag(x: np.ndarray, y: np.ndarray, max_lag_s: float = 2.0, sr: int = 16000) -> tuple[float, float]:
    """Find the lag with maximum correlation. Returns (lag_seconds, correlation)."""
    max_lag_samples = int(max_lag_s * sr)
    best_score = -1.0
    best_lag = 0
    
    # Ensure both arrays are same length for comparison
    n = min(len(x), len(y))
    x = x[:n]
    y = y[:n]
    
    for lag_samples in range(-max_lag_samples, max_lag_samples + 1):
        # Create shifted versions
        if lag_samples >= 0:
            # y is shifted forward
            y_shifted = y[:n - lag_samples] if lag_samples > 0 else y
            x_shifted = x[:n - lag_samples] if lag_samples > 0 else x
        else:
            # x is shifted forward
            x_shifted = x[:n + lag_samples] if lag_samples < 0 else x
            y_shifted = y[:n + lag_samples] if lag_samples < 0 else y
        
        m = min(len(x_shifted), len(y_shifted))
        if m < 8:
            continue
        
        c = correlation(x_shifted[:m], y_shifted[:m])
        if c > best_score:
            best_score = c
            best_lag = lag_samples
    
    return best_lag / sr, best_score


def overlap_ratio(env_x: np.ndarray, env_y: np.ndarray, threshold: float = 0.03) -> float:
    """Calculate overlap between activity envelopes."""
    n = min(len(env_x), len(env_y))
    if n == 0:
        return 0.0
    
    env_x = env_x[:n]
    env_y = env_y[:n]
    
    gate_x = env_x > threshold
    gate_y = env_y > threshold
    
    if gate_x.sum() == 0 and gate_y.sum() == 0:
        return 0.0
    
    # Calculate overlap as intersection / union
    intersection = np.sum(gate_x & gate_y)
    union = np.sum(gate_x | gate_y)
    
    if union == 0:
        return 0.0
    
    return float(intersection / union)


def verify_alignment(audio_path: str, ref_path: str, verbose: bool = True) -> dict:
    """Verify alignment between translated audio and original reference."""
    
    sr = 16000
    
    # Extract audio using ffmpeg (supports all formats including MKV)
    audio = extract_audio_mono(audio_path, sr)
    ref = extract_audio_mono(ref_path, sr)
    
    if audio is None or ref is None:
        return {"error": "Failed to extract audio"}
    
    # Get durations
    duration = len(audio) / sr
    duration_ref = len(ref) / sr
    
    # Pad to same length
    n = min(len(audio), len(ref))
    audio = audio[:n]
    ref = ref[:n]
    
    # Compute envelopes
    win = int(0.025 * sr)
    hop = int(0.010 * sr)
    env_a = envelope(audio, win, hop)
    env_r = envelope(ref, win, hop)
    
    # Pad envelopes to same length
    n = min(len(env_a), len(env_r))
    env_a = env_a[:n]
    env_r = env_r[:n]
    
    # Compute correlation
    corr = correlation(env_a, env_r)
    
    # Find best lag
    lag, lag_corr = best_lag(env_a, env_r, sr=sr)
    
    # Compute overlap
    overlap = overlap_ratio(env_a, env_r)
    
    # Compute duration ratio
    duration_ratio = min(duration, duration_ref) / max(duration, duration_ref) if max(duration, duration_ref) > 0 else 0.0
    
    return {
        "verdict": "ok" if (corr > 0.5 and overlap > 0.2) else "not_aligned",
        "correlation": round(corr, 3),
        "lag_s": round(lag, 3),
        "overlap": round(overlap, 3),
        "duration_ratio": round(duration_ratio, 3),
    }


def main():
    if len(sys.argv) < 3:
        print("Usage: python verify_alignment.py <original_video_or_audio> <translated_video_or_audio>")
        print("Both files can be any format (mkv, wav, mp3, mp4, etc.)")
        sys.exit(1)
    
    if "--json" in sys.argv:
        import json
        args_list = [a for a in sys.argv[1:] if a != "--json"]
        if len(args_list) < 2:
            print("Usage: python verify_alignment.py [--json] <original> <translated>")
            sys.exit(1)
        result = verify_alignment(args_list[0], args_list[1])
        print(json.dumps(result))
        sys.exit(0 if result.get("verdict") == "ok" else 1)
    
    print(f"Loading files...")
    result = verify_alignment(sys.argv[1], sys.argv[2])
    
    print(f"\n{'='*60}")
    print(f"Alignment Verification")
    print(f"{'='*60}")
    print(f"{'Correlation':<20}: {result['correlation']:.3f}")
    print(f"{'Peak lag':<20}: {result['lag_s']:+.3f}s")
    print(f"{'Overlap':<20}: {result['overlap']:.3f}")
    print(f"{'Duration ratio':<20}: {result['duration_ratio']:.3f}")
    print(f"{'Verdict':<20}: {result['verdict']}")
    print(f"{'='*60}")
    
    sys.exit(0 if result.get("verdict") == "ok" else 1)


if __name__ == "__main__":
    main()
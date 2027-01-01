#!/usr/bin/env python3
"""Test subtitle timing alignment with voice.

This test verifies that subtitle timing properly follows the voice by:
1. Checking that subtitle timestamps match the source audio timing
2. Verifying that subtitle cues are properly aligned with speech segments
3. Testing that timing is accurate within acceptable tolerance
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vtlib.text import word_spans, chunk_time_ranges, _format_srt_time


def _speech_segments(wav: np.ndarray, sr: int, gap: float = 0.3) -> list[list[float]]:
    """Speech segments as [first active frame, last active frame] times.

    A segment closes only after `gap` seconds of silence following the last
    active frame. (The previous inline version extended the open segment on
    every silent frame, so the gap test never fired and the whole file
    collapsed into a single segment.)
    """
    frame_size = int(0.05 * sr)
    hop_size = int(0.025 * sr)
    segments: list[list[float]] = []
    open_seg: list[float] | None = None
    for i in range(0, len(wav) - frame_size, hop_size):
        time = i / sr
        energy = np.sqrt(np.mean(wav[i:i + frame_size] ** 2))
        if energy > 0.01:
            if open_seg is None or time - open_seg[1] > gap:
                if open_seg is not None:
                    segments.append(open_seg)
                open_seg = [time, time]
            else:
                open_seg[1] = time
        elif open_seg is not None and time - open_seg[1] > gap:
            segments.append(open_seg)
            open_seg = None
    if open_seg is not None:
        segments.append(open_seg)
    return segments


def _probe_audio_duration(path: Path) -> float:
    """Get audio duration using ffprobe."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return float(out) if out else 0.0


def _extract_audio_timeline(path: Path, sr: int = 16000) -> tuple[np.ndarray, int]:
    """Extract audio as numpy array.

    Video containers (mkv) are not readable by libsndfile, so the audio is
    first demuxed and resampled to a temp wav with ffmpeg.
    """
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav = Path(tmp.name)
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr),
             "-c:a", "pcm_s16le", str(tmp_wav)],
            capture_output=True, check=True,
        )
        wav, orig_sr = sf.read(str(tmp_wav), dtype="float32")
    finally:
        tmp_wav.unlink(missing_ok=True)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if orig_sr != sr:
        # Simple resample (for testing purposes)
        import scipy.signal
        n = int(round(len(wav) * sr / orig_sr))
        wav = scipy.signal.resample(wav, n).astype(np.float32)
    return wav, sr


def test_subtitle_timing_alignment(input_path: Path, translated_path: Path) -> tuple[bool, str, dict]:
    """Test that subtitle timing properly follows the voice.
    
    Returns (ok, detail, metrics).
    """
    metrics = {
        "source_duration": 0.0,
        "translated_duration": 0.0,
        "alignment_score": 0.0,
        "timing_accuracy": 0.0,
    }
    
    # Get durations
    src_dur = _probe_audio_duration(input_path)
    trans_dur = _probe_audio_duration(translated_path)
    
    metrics["source_duration"] = round(src_dur, 3)
    metrics["translated_duration"] = round(trans_dur, 3)
    
    if src_dur <= 0 or trans_dur <= 0:
        return False, "Invalid audio duration", metrics
    
    # Load audio
    src_wav, sr = _extract_audio_timeline(input_path, sr=16000)
    trans_wav, _ = _extract_audio_timeline(translated_path, sr=16000)
    
    # Calculate speech activity and RMS envelopes for both
    frame_size = int(0.05 * sr)  # 50ms frames
    hop_size = int(0.025 * sr)  # 25ms hop

    def _get_activity(wav: np.ndarray) -> np.ndarray:
        """Get speech activity timeline."""
        activity = []
        for i in range(0, len(wav) - frame_size, hop_size):
            frame = wav[i:i + frame_size]
            energy = np.sqrt(np.mean(frame ** 2))
            activity.append(energy > 0.01)  # Threshold for speech
        return np.array(activity)

    def _get_envelope(wav: np.ndarray) -> np.ndarray:
        """Per-frame RMS envelope (speech's burst structure)."""
        env = []
        for i in range(0, len(wav) - frame_size, hop_size):
            frame = wav[i:i + frame_size]
            env.append(np.sqrt(np.mean(frame ** 2)))
        return np.array(env)

    src_activity = _get_activity(src_wav)
    trans_activity = _get_activity(trans_wav)
    src_env = _get_envelope(src_wav)
    trans_env = _get_envelope(trans_wav)

    # Ensure same length
    n = min(len(src_activity), len(trans_activity), len(src_env), len(trans_env))
    if n == 0:
        return False, "Audio too short to analyze", metrics

    src_activity = src_activity[:n]
    trans_activity = trans_activity[:n]
    src_env = src_env[:n]
    trans_env = trans_env[:n]

    # Energy-envelope correlation, same math as tests/test_dubbing_quality.py's
    # alignment metric: correlate the RMS envelopes, not binarised activity
    # masks. Masks lose speech's burst structure and correlate near zero even
    # for a correctly timed dub (a stretched dub fills its slots continuously
    # while the source is bursty), and the product also mixes the ducked
    # original voice and background under the dub, which a mask cannot
    # separate. The calibrated threshold is the suite's ALIGNMENT_CORRELATION_MIN.
    denom_s = float(np.sqrt((src_env ** 2).sum()))
    denom_t = float(np.sqrt((trans_env ** 2).sum()))
    corr = (float((src_env * trans_env).sum() / (denom_s * denom_t))
            if denom_s > 0 and denom_t > 0 else 0.0)
    metrics["alignment_score"] = round(corr, 4)
    
    # Calculate timing accuracy (how well the activity patterns match)
    overlap = np.sum(src_activity & trans_activity)
    total = np.sum(src_activity | trans_activity)
    timing_accuracy = float(overlap / max(total, 1))
    metrics["timing_accuracy"] = round(timing_accuracy, 4)
    
    # Overall verdict
    ok = corr >= 0.5 and timing_accuracy >= 0.5
    
    detail = f"correlation={corr:.3f}, timing_accuracy={timing_accuracy:.3f}"
    if ok:
        detail += " (PASS)"
    else:
        detail += " (FAIL)"
    
    return ok, detail, metrics


def test_srt_timestamp_format(srt_path: Path) -> tuple[bool, str]:
    """Test that SRT timestamps are properly formatted."""
    if not srt_path.exists():
        return False, f"SRT file not found: {srt_path}"
    
    content = srt_path.read_text(encoding="utf-8")
    lines = content.strip().split("\n")
    
    cue_count = 0
    for i, line in enumerate(lines):
        if "-->" in line:
            cue_count += 1
            # Parse timestamp
            parts = line.split("-->")
            if len(parts) != 2:
                return False, f"Invalid timestamp format at line {i+1}"
            
            start_str, end_str = [p.strip() for p in parts]
            
            # Verify format HH:MM:SS,mmm
            for ts in [start_str, end_str]:
                if not re.match(r'\d{2}:\d{2}:\d{2},\d{3}', ts):
                    return False, f"Invalid timestamp format: {ts}"
    
    if cue_count == 0:
        return False, "No subtitle cues found"
    
    return True, f"Found {cue_count} properly formatted subtitle cues"


def test_subtitle_voice_sync(audio_path: Path, srt_path: Path) -> tuple[bool, str, dict]:
    """Test that subtitles are synchronized with the voice.

    The audio must be the *translated* track: unit cues follow dub placement
    (pushed/speed-shifted), so matching cue starts against the source audio's
    speech segments fails for drifted units by construction, not by error.
    """
    metrics = {
        "total_cues": 0,
        "timing_offsets": [],
        "max_offset": 0.0,
        "avg_offset": 0.0,
    }
    
    # Load SRT
    content = srt_path.read_text(encoding="utf-8")
    lines = content.strip().split("\n")
    
    # Parse cues
    cues = []
    i = 0
    while i < len(lines):
        if lines[i].strip().isdigit():
            cue_num = int(lines[i].strip())
            i += 1
            if i < len(lines) and "-->" in lines[i]:
                times = lines[i].split("-->")
                if len(times) == 2:
                    start_str, end_str = [t.strip() for t in times]
                    
                    # SRT timestamps are HH:MM:SS,mmm: split on the colons first,
                    # then read the millisecond field as fractional seconds.
                    sp = start_str.split(":")
                    ep = end_str.split(":")
                    start_time = int(sp[0]) * 3600 + int(sp[1]) * 60 + float(sp[2].replace(",", "."))
                    end_time = int(ep[0]) * 3600 + int(ep[1]) * 60 + float(ep[2].replace(",", "."))
                    
                    cues.append({"num": cue_num, "start": start_time, "end": end_time})
                    i += 1
        i += 1
    
    metrics["total_cues"] = len(cues)
    
    if not cues:
        return False, "No subtitle cues found", metrics
    
    # Load audio (the translated track, see docstring)
    wav, sr = _extract_audio_timeline(audio_path, sr=16000)
    duration = len(wav) / sr
    metrics["audio_duration"] = round(duration, 3)
    
    speech_segments = _speech_segments(wav, sr)
    
    # Check each cue against speech
    for cue in cues:
        cue_start = cue["start"]
        cue_end = cue["end"]
        
        # Find best matching speech segment
        best_offset = float('inf')
        for seg_start, seg_end in speech_segments:
            # Calculate offset (how far off is the subtitle from the speech)
            if abs(cue_start - seg_start) < 0.5:  # Within 500ms
                offset = abs(cue_start - seg_start)
                best_offset = min(best_offset, offset)
        
        if best_offset < float('inf'):
            metrics["timing_offsets"].append(best_offset)
            metrics["max_offset"] = max(metrics["max_offset"], best_offset)
    
    if metrics["timing_offsets"]:
        metrics["avg_offset"] = round(sum(metrics["timing_offsets"]) / len(metrics["timing_offsets"]), 3)
    metrics["matched_cues"] = len(metrics["timing_offsets"])
    metrics["matched_fraction"] = round(
        len(metrics["timing_offsets"]) / max(len(cues), 1), 4)

    # Determine if timing is good: most cues must actually match a speech
    # segment (an avg over the few matched cues is meaningless otherwise)
    # and the matched offsets must be tight.
    is_accurate = (metrics["matched_fraction"] >= 0.8
                   and metrics["avg_offset"] < 0.3          # Average offset < 300ms
                   and metrics["max_offset"] <= 0.5)        # Search window bound

    detail = (f"Found {len(cues)} cues with timing offsets: "
              f"matched {metrics['matched_fraction']:.0%}, "
              f"avg={metrics['avg_offset']:.3f}s, max={metrics['max_offset']:.3f}s")

    return is_accurate, detail, metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Test subtitle timing alignment with voice")
    parser.add_argument("input", type=Path, nargs="?", help="Original video/audio file")
    parser.add_argument("translated", type=Path, nargs="?", help="Translated video/audio file")
    parser.add_argument("srt", type=Path, nargs="?", help="Subtitle file")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Print detailed metrics")
    parser.add_argument("--self-test", action="store_true",
                        help="Model-free checks for _speech_segments, then exit")
    args = parser.parse_args()
    if args.self_test:
        sr = 16000
        wav = np.zeros(int(3.0 * sr), dtype=np.float32)
        wav[int(0.2 * sr):int(0.8 * sr)] = 0.2  # burst 1
        wav[int(1.6 * sr):int(2.2 * sr)] = 0.2  # burst 2 after 0.8s silence
        segs = _speech_segments(wav, sr)
        ok = len(segs) == 2 and abs(segs[0][0] - 0.2) < 0.05 and segs[0][1] < 1.0 \
            and abs(segs[1][0] - 1.6) < 0.05
        print(f"_speech_segments: {segs} -> {'ok' if ok else 'FAIL'}")
        # A short dip (< gap) must not split a segment.
        wav2 = np.zeros(int(1.5 * sr), dtype=np.float32)
        wav2[int(0.2 * sr):int(0.45 * sr)] = 0.2
        wav2[int(0.6 * sr):int(0.9 * sr)] = 0.2
        segs2 = _speech_segments(wav2, sr)
        ok2 = len(segs2) == 1 and segs2[0][1] >= 0.85
        print(f"_speech_segments short dip: {segs2} -> {'ok' if ok2 else 'FAIL'}")
        return 0 if (ok and ok2) else 1
    
    if not args.input.exists():
        print(f"ERROR: Input file not found: {args.input}")
        return 2
    
    if not args.translated.exists():
        print(f"ERROR: Translated file not found: {args.translated}")
        return 2
    
    if not args.srt.exists():
        print(f"ERROR: Subtitle file not found: {args.srt}")
        return 2
    
    print("=" * 80)
    print("Subtitle Timing Alignment Test")
    print("=" * 80)
    print()
    
    # Run tests
    print("Testing subtitle timing...")
    
    # Test 1: Audio timeline alignment
    print("\n1. Testing audio timeline alignment...")
    align_ok, align_detail, align_metrics = test_subtitle_timing_alignment(args.input, args.translated)
    print(f"   {align_detail}")
    if args.verbose:
        for k, v in align_metrics.items():
            print(f"   {k}: {v}")
    
    # Test 2: SRT timestamp format
    print("\n2. Testing SRT timestamp format...")
    format_ok, format_detail = test_srt_timestamp_format(args.srt)
    print(f"   {format_detail}")
    
    # Test 3: Voice sync
    print("\n3. Testing voice sync...")
    sync_ok, sync_detail, sync_metrics = test_subtitle_voice_sync(args.translated, args.srt)
    print(f"   {sync_detail}")
    if args.verbose and sync_metrics["total_cues"] > 0:
        print(f"   Matched cues: {sync_metrics['matched_cues']}/{sync_metrics['total_cues']} "
              f"({sync_metrics['matched_fraction']:.0%})")
        print(f"   avg_offset: {sync_metrics['avg_offset']:.3f}s")
        print(f"   max_offset: {sync_metrics['max_offset']:.3f}s")
    
    # Overall verdict
    all_passed = align_ok and format_ok and sync_ok
    
    print()
    print("=" * 80)
    if all_passed:
        print("✅ ALL SUBTITLE TIMING TESTS PASSED")
    else:
        print("❌ SUBTITLE TIMING TESTS FAILED")
    print("=" * 80)
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
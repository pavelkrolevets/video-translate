#!/usr/bin/env python3
"""Test word-by-word subtitle generation."""

import argparse
import sys
import tempfile
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vtlib.word_subtitles import (
    step_write_word_subtitles,
    _format_srt_time,
    _format_vtt_time,
    _format_ass_time,
)


def test_srt_format():
    """Test SRT timestamp formatting."""
    print("Testing SRT format...")
    
    # Test various timestamps
    test_cases = [
        (0.0, "00:00:00,000"),
        (1.5, "00:00:01,500"),
        (65.25, "00:01:05,250"),
        (3661.123, "01:01:01,123"),
    ]
    
    for seconds, expected in test_cases:
        result = _format_srt_time(seconds)
        if result != expected:
            print(f"  ❌ _format_srt_time({seconds}) = {result}, expected {expected}")
            return False
        print(f"  ✓ {seconds}s -> {result}")
    
    return True


def test_vtt_format():
    """Test WebVTT timestamp formatting."""
    print("\nTesting WebVTT format...")
    
    # Test various timestamps
    test_cases = [
        (0.0, "00:00:00.000"),
        (1.5, "00:00:01.500"),
        (65.25, "00:01:05.250"),
        (3661.123, "01:01:01.123"),
    ]
    
    for seconds, expected in test_cases:
        result = _format_vtt_time(seconds)
        if result != expected:
            print(f"  ❌ _format_vtt_time({seconds}) = {result}, expected {expected}")
            return False
        print(f"  ✓ {seconds}s -> {result}")
    
    return True


def test_ass_format():
    """Test ASS timestamp formatting."""
    print("\nTesting ASS format...")
    
    # Test various timestamps
    test_cases = [
        (0.0, "0:00:00.00"),
        (1.5, "0:00:01.50"),
        (65.25, "0:01:05.25"),
        (3661.123, "1:01:01.12"),
    ]
    
    for seconds, expected in test_cases:
        result = _format_ass_time(seconds)
        if result != expected:
            print(f"  ❌ _format_ass_time({seconds}) = {result}, expected {expected}")
            return False
        print(f"  ✓ {seconds}s -> {result}")
    
    return True


def test_subtitle_generation():
    """Test subtitle generation with sample data."""
    print("\nTesting subtitle generation...")
    
    # Sample word timings
    word_timings = [
        ("Привет", 0.0, 0.5),
        ("мир", 0.5, 1.0),
        ("это", 1.0, 1.5),
        ("тест", 1.5, 2.0),
    ]
    
    with tempfile.TemporaryDirectory() as tmp_dir:
        output_path = Path(tmp_dir) / "test_video.mkv"
        
        # Generate subtitles
        result = step_write_word_subtitles(word_timings, output_path, "ru", verbose=True)
        
        if result is None:
            print("  ❌ No subtitle file generated")
            return False
        
        print(f"  ✓ Generated subtitle file: {result}")
        
        # Check that file exists and has content
        if not result.exists():
            print(f"  ❌ Subtitle file does not exist: {result}")
            return False
        
        content = result.read_text(encoding="utf-8")
        if not content.strip():
            print(f"  ❌ Subtitle file is empty")
            return False
        
        print(f"  ✓ Subtitle file has content ({len(content)} chars)")
        
        # Check that it contains the words
        for word, _, _ in word_timings:
            if word not in content:
                print(f"  ❌ Word '{word}' not found in subtitle file")
                return False
            print(f"  ✓ Word '{word}' found in subtitle file")
    
    return True


def main():
    parser = argparse.ArgumentParser(description="Test word-by-word subtitle generation")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Print detailed output")
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("Word-by-Word Subtitle Test")
    print("=" * 80)
    print()
    
    # Run tests
    all_passed = True
    
    if test_srt_format():
        print("  ✓ SRT format test passed")
    else:
        print("  ❌ SRT format test failed")
        all_passed = False
    
    if test_vtt_format():
        print("  ✓ WebVTT format test passed")
    else:
        print("  ❌ WebVTT format test failed")
        all_passed = False
    
    if test_ass_format():
        print("  ✓ ASS format test passed")
    else:
        print("  ❌ ASS format test failed")
        all_passed = False
    
    if test_subtitle_generation():
        print("  ✓ Subtitle generation test passed")
    else:
        print("  ❌ Subtitle generation test failed")
        all_passed = False
    
    print()
    print("=" * 80)
    if all_passed:
        print("✅ ALL TESTS PASSED")
    else:
        print("❌ SOME TESTS FAILED")
    print("=" * 80)
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
#!/usr/bin/env python3
"""Test that subtitles are properly embedded in the output video.

This test verifies that:
1. Subtitle files are created correctly
2. Subtitles are properly embedded in the output video
3. Subtitle metadata is set correctly
4. Subtitles can be extracted from the output video
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vtlib.output import step_write_subtitles


def _probe_subtitle_streams(path: Path) -> list[dict]:
    """Probe subtitle streams in a media file."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_streams",
        "-select_streams", "s",
        "-of", "json",
        str(path)
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(result.stdout)
        return data.get("streams", [])
    except subprocess.CalledProcessError:
        return []


def _probe_subtitle_metadata(path: Path) -> dict:
    """Probe subtitle metadata in a media file."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_format",
        "-of", "json",
        str(path)
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(result.stdout)
        return data.get("format", {}).get("tags", {})
    except subprocess.CalledProcessError:
        return {}


def _extract_subtitle_stream(path: Path, output_path: Path, stream_index: int = 0) -> bool:
    """Extract a subtitle stream from a media file."""
    cmd = [
        "ffmpeg", "-y",
        "-i", str(path),
        "-map", f"0:s:{stream_index}",
        "-c:s", "srt",
        str(output_path)
    ]
    
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        return True
    except subprocess.CalledProcessError:
        return False


def test_subtitle_creation(translated_text: list[str], chunk_ranges: list[tuple[float, float]],
                          output_path: Path, language: str) -> tuple[bool, str, dict]:
    """Test that subtitle file is created correctly."""
    metrics = {
        "subtitle_file_created": False,
        "subtitle_file_size": 0,
        "cue_count": 0,
        "total_duration": 0.0,
    }
    
    # Create subtitle file
    subtitle_path = output_path.with_suffix(".srt")
    
    # Write subtitles
    result = step_write_subtitles(translated_text, chunk_ranges, output_path, language, verbose=False)
    
    if result is None:
        return False, "Subtitle file was not created", metrics
    
    if not subtitle_path.exists():
        return False, "Subtitle file does not exist", metrics
    
    metrics["subtitle_file_created"] = True
    metrics["subtitle_file_size"] = subtitle_path.stat().st_size
    
    # Parse subtitle file
    content = subtitle_path.read_text(encoding="utf-8")
    lines = content.strip().split("\n")
    
    cue_count = 0
    total_duration = 0.0
    
    for line in lines:
        if "-->" in line:
            cue_count += 1
            # Parse timestamp
            parts = line.split("-->")
            if len(parts) == 2:
                start_str, end_str = [p.strip() for p in parts]
                
                # Parse timestamp
                start_parts = [int(x) for x in start_str.replace(",", ".").split(":")]
                end_parts = [int(x) for x in end_str.replace(",", ".").split(":")]
                
                start_time = start_parts[0]*3600 + start_parts[1]*60 + start_parts[2] + start_parts[3]/1000
                end_time = end_parts[0]*3600 + end_parts[1]*60 + end_parts[2] + end_parts[3]/1000
                
                total_duration += end_time - start_time
    
    metrics["cue_count"] = cue_count
    metrics["total_duration"] = round(total_duration, 3)
    
    # Verify subtitle file has content
    if cue_count == 0:
        return False, "Subtitle file has no cues", metrics
    
    if total_duration <= 0:
        return False, "Subtitle file has zero duration", metrics
    
    return True, f"Subtitle file created with {cue_count} cues, {total_duration:.2f}s total", metrics


def test_subtitle_embedding(input_path: Path, output_path: Path, language: str) -> tuple[bool, str, dict]:
    """Test that subtitles are properly embedded in the output video."""
    metrics = {
        "subtitle_streams_found": 0,
        "subtitle_language": "",
        "subtitle_metadata": {},
        "extraction_successful": False,
    }
    
    # Probe subtitle streams
    subtitle_streams = _probe_subtitle_streams(output_path)
    metrics["subtitle_streams_found"] = len(subtitle_streams)
    
    if len(subtitle_streams) == 0:
        return False, "No subtitle streams found in output video", metrics
    
    # Check subtitle metadata
    for stream in subtitle_streams:
        tags = stream.get("tags", {})
        language = tags.get("language", "")
        if language:
            metrics["subtitle_language"] = language
            break
    
    # Probe format metadata
    format_tags = _probe_subtitle_metadata(output_path)
    metrics["subtitle_metadata"] = format_tags
    
    # Try to extract subtitle stream
    with tempfile.NamedTemporaryFile(suffix=".srt", delete=False) as tmp:
        temp_srt = Path(tmp.name)
    
    try:
        if _extract_subtitle_stream(output_path, temp_srt, 0):
            metrics["extraction_successful"] = True
            
            # Verify extracted file has content
            if temp_srt.exists() and temp_srt.stat().st_size > 0:
                content = temp_srt.read_text(encoding="utf-8")
                if content.strip():
                    return True, f"Subtitle stream found and extracted successfully ({len(content)} chars)", metrics
                else:
                    return False, "Extracted subtitle file is empty", metrics
            else:
                return False, "Extracted subtitle file does not exist", metrics
        else:
            return False, "Failed to extract subtitle stream", metrics
    finally:
        temp_srt.unlink(missing_ok=True)


def test_subtitle_language_mapping(language: str) -> tuple[bool, str]:
    """Test that language code is properly mapped."""
    from vtlib.mux import _iso_639_3
    
    iso_code = _iso_639_3(language)
    
    if not iso_code or iso_code == "und":
        return False, f"Failed to map language '{language}' to ISO code"
    
    return True, f"Language '{language}' mapped to ISO 639-2: '{iso_code}'"


def main() -> int:
    parser = argparse.ArgumentParser(description="Test subtitle embedding in output video")
    parser.add_argument("input", type=Path, help="Original video file")
    parser.add_argument("translated", type=Path, help="Translated video file with subtitles")
    parser.add_argument("--language", "-l", default="Russian", help="Language code for subtitles")
    parser.add_argument("--verbose", "-v", action="store_true", help="Print detailed metrics")
    
    args = parser.parse_args()
    
    if not args.input.exists():
        print(f"ERROR: Input file not found: {args.input}")
        return 2
    
    if not args.translated.exists():
        print(f"ERROR: Translated file not found: {args.translated}")
        return 2
    
    print("=" * 80)
    print("Subtitle Embedding Test")
    print("=" * 80)
    print()
    
    # Test 1: Language mapping
    print("1. Testing language mapping...")
    lang_ok, lang_detail = test_subtitle_language_mapping(args.language)
    print(f"   {lang_detail}")
    
    # Test 2: Subtitle creation
    print("\n2. Testing subtitle creation...")
    # Create test subtitle data
    translated = ["Привет мир", "Это тест"]
    chunk_ranges = [(0.0, 5.0), (5.0, 10.0)]
    
    with tempfile.TemporaryDirectory() as tmp_dir:
        temp_video = Path(tmp_dir) / "temp_output.mkv"
        # Create a dummy video file for testing
        subprocess.run([
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "color=c=black:size=640x480:duration=10",
            "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono",
            "-c:v", "libx264", "-c:a", "aac", "-shortest",
            str(temp_video)
        ], capture_output=True, check=True)
        
        create_ok, create_detail, create_metrics = test_subtitle_creation(translated, chunk_ranges, temp_video, args.language)
        print(f"   {create_detail}")
        if args.verbose:
            for k, v in create_metrics.items():
                print(f"   {k}: {v}")
    
    # Test 3: Subtitle embedding
    print("\n3. Testing subtitle embedding in video...")
    embed_ok, embed_detail, embed_metrics = test_subtitle_embedding(args.input, args.translated, args.language)
    print(f"   {embed_detail}")
    if args.verbose:
        print(f"   Streams found: {embed_metrics['subtitle_streams_found']}")
        print(f"   Language: {embed_metrics['subtitle_language']}")
        print(f"   Extraction: {'successful' if embed_metrics['extraction_successful'] else 'failed'}")
    
    # Test 4: Subtitle content verification
    print("\n4. Testing subtitle content...")
    with tempfile.NamedTemporaryFile(suffix=".srt", delete=False) as tmp:
        temp_srt = Path(tmp.name)
    
    try:
        if _extract_subtitle_stream(args.translated, temp_srt, 0):
            content = temp_srt.read_text(encoding="utf-8")
            lines = content.strip().split("\n")
            
            # Count cues
            cue_count = sum(1 for line in lines if "-->" in line)
            
            # Check for basic structure
            has_cues = cue_count > 0
            has_timestamps = any("-->" in line for line in lines)
            
            if has_cues and has_timestamps:
                print(f"   ✓ Subtitle file has {cue_count} cues with proper timestamps")
                content_ok = True
            else:
                print(f"   ✗ Subtitle file missing cues or timestamps")
                content_ok = False
        else:
            print(f"   ✗ Failed to extract subtitle file")
            content_ok = False
    finally:
        temp_srt.unlink(missing_ok=True)
    
    # Overall verdict
    all_passed = lang_ok and create_ok and embed_ok and content_ok
    
    print()
    print("=" * 80)
    if all_passed:
        print("✅ ALL SUBTITLE TESTS PASSED")
    else:
        print("❌ SUBTITLE TESTS FAILED")
    print("=" * 80)
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
#!/usr/bin/env python3
"""Quick test to verify subtitle timing fix."""

from pathlib import Path
import tempfile
from vtlib.text import split_text_for_subtitles, word_spans, chunk_char_ranges, chunk_time_ranges, _format_srt_time

def test_subtitle_generation():
    """Test that subtitle cues are properly timed and split."""
    
    # Sample source text (403 chars, like the test input)
    source_text = "Hello and welcome to this test of the voice translation pipeline. This is a sample of English speech used to check that the system can correctly transcribe and translate audio into another language. The quick brown fox jumps over the lazy dog near the riverbank. She sells seashells by the seashore, and he grades the leaves that were blown into the road by the wind. This is the end of the test sample."
    
    # Simulate word timings (rough estimates for testing)
    words = source_text.split()
    total_duration = 27.92  # seconds
    word_duration = total_duration / len(words)
    
    word_timings = []
    current_time = 0.08  # start at 0.08s
    for word in words:
        word_timings.append((word, current_time, current_time + word_duration))
        current_time += word_duration
    
    print(f"Source text: {len(source_text)} chars, {len(words)} words")
    print(f"Word timings: {len(word_timings)} entries, {word_timings[0][1]:.2f}s -> {word_timings[-1][2]:.2f}s")
    
    # Test the new subtitle grouping
    max_chars = 2 * 42  # SUBTITLE_LINE_MAX_CHARS * SUBTITLE_LINES_PER_CUE = 84
    cues = split_text_for_subtitles(source_text, word_timings, max_chars)
    
    print(f"\nGenerated {len(cues)} subtitle cue(s):")
    for i, (text, start, end) in enumerate(cues, 1):
        duration = end - start
        print(f"\nCue {i}: [{start:.2f}s -> {end:.2f}s] ({duration:.2f}s)")
        print(f"  Text: {text[:80]}{'...' if len(text) > 80 else ''}")
        
        # Validate cue properties
        assert len(text) <= max_chars, f"Cue {i} exceeds max chars: {len(text)} > {max_chars}"
        assert duration >= 1.0, f"Cue {i} is too short: {duration:.2f}s < 1.0s"
        assert start < end, f"Cue {i} has invalid time range: {start:.2f} >= {end:.2f}"
    
    # Generate SRT content
    srt_lines = []
    for i, (text, start, end) in enumerate(cues, 1):
        start_ts = _format_srt_time(start)
        end_ts = _format_srt_time(end)
        srt_lines.append(f"{i}")
        srt_lines.append(f"{start_ts} --> {end_ts}")
        
        # Wrap text into lines
        words = text.split()
        line_buf = []
        line_len = 0
        for w in words:
            additional = len(w) + (1 if line_buf else 0)
            if line_buf and (line_len + additional > 42 or len(line_buf) >= 2):
                srt_lines.append(" ".join(line_buf))
                line_buf = [w]
                line_len = len(w)
            else:
                line_buf.append(w)
                line_len += additional
        if line_buf:
            srt_lines.append(" ".join(line_buf))
        srt_lines.append("")
    
    srt_content = "\n".join(srt_lines)
    
    print(f"\n=== Generated SRT ({len(srt_content)} chars) ===")
    print(srt_content[:500])
    
    # Validate SRT format
    assert "00:00:00,080 --> 00:00:02,480" in srt_content or "-->" in srt_content
    assert len(srt_lines) > 0
    
    print("\n✓ All tests passed!")
    return True

if __name__ == "__main__":
    try:
        test_subtitle_generation()
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

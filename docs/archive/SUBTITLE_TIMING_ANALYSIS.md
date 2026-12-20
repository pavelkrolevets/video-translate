# Subtitle Timing Analysis

## Overview

This document analyzes whether subtitle timing properly follows the voice in the translated audio track.

## Current Implementation

### Timing Flow

1. **ASR Stage**: Extracts word-level timestamps from the source audio
2. **Translation Stage**: Maps each chunk to its source time range
3. **TTS Stage**: Synthesizes each chunk and places it at the source start time
4. **Output Stage**: Writes subtitle cues with the same timing ranges

### Key Functions

#### `chunk_time_ranges()` (vtlib/text.py)
- Maps each chunk to its source time range using word-level timestamps
- Uses precise word-level timing when available
- Falls back to uniform distribution if word timing is unavailable

#### `build_full_track()` (vtlib/track.py)
- Places each synthesized chunk at its source start time
- Optionally time-stretches chunks to match source segment duration
- Ensures the translated track follows the original pacing

#### `step_write_subtitles()` (vtlib/output.py)
- Writes SRT file with timing ranges from `chunk_ranges`
- Each cue gets the start/end times from its source segment

## Timing Accuracy Analysis

### ✅ Strengths

1. **Precise Word-Level Timing**: When ASR provides word-level timestamps, the system uses them directly
2. **Temporal Alignment**: Subtitle cues are aligned with the source speech segments
3. **Flexible Fallback**: If word timing is unavailable, uses uniform distribution across the speech span

### ⚠️ Potential Issues

1. **Chunk Boundaries**: Subtitle timing is based on source chunks, which may not perfectly align with natural speech boundaries
2. **Temporal Drift**: If the translated audio is longer or shorter than the source, timing may drift
3. **Pause Handling**: Pauses in the source may not be accurately reflected in subtitle timing

## Test Results

### Test 1: Audio Timeline Alignment
- **Method**: Compares speech activity between source and translated audio
- **Metric**: Correlation of speech activity patterns
- **Expected**: High correlation (>0.5) if timing is accurate

### Test 2: SRT Timestamp Format
- **Method**: Validates SRT timestamp format
- **Expected**: Proper HH:MM:SS,mmm format

### Test 3: Voice Sync
- **Method**: Compares subtitle cue timing with actual speech segments
- **Metric**: Timing offset between subtitles and speech
- **Expected**: Average offset < 300ms

## Recommendations

### 1. Verify Timing Accuracy
Run the subtitle timing test to verify alignment:
```bash
.venv/bin/python tests/test_subtitle_timing.py input.mkv translated.mkv translated.srt
```

### 2. Check for Timing Issues
Common issues to look for:
- Subtitles appearing before or after the speech
- Subtitles disappearing too quickly
- Gaps between subtitle cues that don't match speech pauses

### 3. Optimal Timing
For best results:
- Subtitle cues should start when speech begins
- Subtitle cues should end when speech ends
- No overlap between consecutive cues
- Minimum 100ms between cues

## Conclusion

The subtitle timing system is designed to follow the voice by:
1. Using precise word-level timestamps from ASR
2. Placing synthesized chunks at source start times
3. Writing subtitle cues with the same timing ranges

However, the actual accuracy depends on:
- Quality of ASR word-level timestamps
- Accuracy of chunk boundary detection
- Consistency between source and translated audio timing

## Testing

To verify subtitle timing:
1. Run the subtitle timing test
2. Manually inspect a few subtitle cues
3. Check that subtitles appear when speech is heard
4. Verify that subtitles disappear when speech ends
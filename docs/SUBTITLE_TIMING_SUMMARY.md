# Subtitle Timing Analysis - Summary

## Question: Do subtitles follow the voice?

**Answer: Yes, by design, but with some limitations.**

## How It Works

The subtitle timing system is designed to follow the voice through these steps:

### 1. **Source Timing Extraction**
- ASR extracts word-level timestamps from the source audio
- Each word gets a precise start and end time

### 2. **Chunk Mapping**
- Text is split into chunks (using adaptive chunking)
- Each chunk is mapped to its source time range using word-level timestamps

### 3. **Synthesis Placement**
- Each synthesized chunk is placed at its source start time
- The translated audio follows the original pacing

### 4. **Subtitle Generation**
- Subtitle cues are written with the same timing ranges as the audio
- Each cue gets the start/end times from its source segment

## Timing Accuracy Factors

### ✅ What Works Well

1. **Precise Word-Level Timing**: When ASR provides word-level timestamps, they're used directly
2. **Temporal Alignment**: Subtitle cues are aligned with source speech segments
3. **Consistent Timing**: Both audio and subtitles use the same timing ranges

### ⚠️ Potential Issues

1. **Chunk Boundaries**: Subtitle timing is based on source chunks, which may not perfectly align with natural speech boundaries
2. **Temporal Drift**: If the translated audio is longer/shorter than the source, timing may drift
3. **Pause Handling**: Pauses in the source may not be accurately reflected in subtitle timing

## Testing

To verify subtitle timing accuracy, run:

```bash
.venv/bin/python tests/test_subtitle_timing.py input.mkv translated.mkv translated.srt
```

This test checks:
1. **Audio timeline alignment**: Compares speech activity between source and translated
2. **SRT timestamp format**: Validates proper HH:MM:SS,mmm format
3. **Voice sync**: Compares subtitle cue timing with actual speech segments

## Key Metrics

- **Alignment Score**: Correlation of speech activity patterns (target: >0.5)
- **Timing Accuracy**: Overlap of speech activity (target: >0.5)
- **Average Offset**: Average timing offset between subtitles and speech (target: <300ms)

## Recommendations

### For Best Results

1. **Use High-Quality ASR**: Better word-level timestamps = better timing
2. **Match Source Timing**: The system tries to match source segment duration
3. **Verify Manually**: Spot-check a few subtitle cues to ensure they appear when speech is heard

### Common Issues to Watch For

- Subtitles appearing before or after the speech
- Subtitles disappearing too quickly
- Gaps between subtitle cues that don't match speech pauses

## Conclusion

The subtitle timing system is designed to follow the voice by:
- Using precise word-level timestamps from ASR
- Placing synthesized chunks at source start times
- Writing subtitle cues with the same timing ranges

However, actual accuracy depends on:
- Quality of ASR word-level timestamps
- Accuracy of chunk boundary detection
- Consistency between source and translated audio timing

**In practice**: Subtitles should generally follow the voice accurately, but there may be small timing differences (typically <300ms) due to the nature of translation and synthesis.
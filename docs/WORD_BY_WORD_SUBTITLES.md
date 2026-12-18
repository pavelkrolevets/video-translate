# Word-by-Word Subtitle Synchronization

## Overview

Word-by-word subtitle synchronization is a feature where each word appears on screen exactly when it's spoken. This is different from traditional subtitle systems that show entire phrases or sentences.

## Current Implementation

### What We Have Now

The current system provides **chunk-level timing**:

1. **ASR provides word-level timestamps**: Each word has precise start/end times
2. **Text is split into chunks**: Multiple words are grouped together
3. **Subtitles show entire chunks**: Each subtitle cue contains multiple words
4. **Timing is at chunk level**: Subtitles appear/disappear at chunk boundaries

### Limitations

- **Not word-by-word**: Subtitles show entire chunks, not individual words
- **Delayed appearance**: Words appear when the chunk starts, not when each word is spoken
- **No word-level precision**: Cannot show individual words as they're spoken

## Word-by-Word Subtitle System

### How It Would Work

To implement word-by-word subtitles, we would need:

1. **Word-level timing**: Each word gets its own start/end time
2. **Individual word cues**: Each word appears as a separate subtitle
3. **Real-time synchronization**: Words appear exactly when spoken

### Technical Implementation

#### Option 1: Karaoke-Style Subtitles

Similar to karaoke, where words highlight as they're spoken:

```srt
1
00:00:00,000 --> 00:00:05,000
Привет
```

Each word appears as a separate cue with precise timing.

#### Option 2: Word-by-Word Display

Words appear one by one, synchronized with speech:

```srt
1
00:00:00,000 --> 00:00:00,500
Привет

2
00:00:00,500 --> 00:00:01,000
мир
```

#### Option 3: Progressive Word Display

Words accumulate as they're spoken:

```srt
1
00:00:00,000 --> 00:00:05,000
Привет
```

Each word appears and stays on screen.

## Implementation Challenges

### 1. Timing Precision

**Challenge**: Need precise word-level timing from ASR

**Solution**: The current system already has this via forced aligner:
```python
def _word_timings_from_asr(asr_result) -> list[tuple[str, float, float]]:
    """Extract (word, start, end) tuples from an ASR result's timestamps."""
    stamps = asr_result.time_stamps
    items = stamps.items if stamps is not None else None
    if not items:
        return []
    return [(it.text, it.start_time, it.end_time) for it in items]
```

### 2. Subtitle Format Limitations

**Challenge**: SRT format doesn't support word-level timing well

**Solution**: Use advanced subtitle formats:
- **ASS/SSA**: Advanced SubStation Alpha (supports word-level timing)
- **WebVTT**: Web Video Text Tracks (supports word-level timing)
- **TTML**: Timed Text Markup Language (supports word-level timing)

### 3. Video Player Support

**Challenge**: Not all video players support word-level subtitles

**Solution**: Use standard subtitle formats that are widely supported

## Implementation Options

### Option 1: Word-by-Word SRT (Limited)

Create separate SRT cues for each word:

```srt
1
00:00:00,000 --> 00:00:00,500
Привет

2
00:00:00,500 --> 00:00:01,000
мир
```

**Pros**: 
- Works with any subtitle player
- Simple to implement

**Cons**:
- May cause timing issues
- Some players may not handle rapid cue changes well

### Option 2: Karaoke-Style ASS/SSA

Use ASS/SSA format with word-level timing:

```ass
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.00,0:00:00.500,Default,,0,0,0,,{\k40}Привет{\k0}
Dialogue: 0,0:00:00.500,0:00:01.000,Default,,0,0,0,,{\k40}мир{\k0}
```

**Pros**:
- Native support for word-level timing
- Karaoke-style highlighting
- Smooth animations

**Cons**:
- Limited player support
- More complex to implement

### Option 3: WebVTT with Word Timing

Use WebVTT with word-level timing:

```vtt
WEBVTT

00:00:00.000 --> 00:00:00.500
<v voice="male">Привет</v>

00:00:00.500 --> 00:00:01.000
<v voice="male">мир</v>
```

**Pros**:
- Web standard
- Supports word-level timing
- Good player support

**Cons**:
- Limited to web videos
- May not work in all video players

## Recommended Approach

### Best Solution: Hybrid Approach

1. **Keep current chunk-level subtitles** for compatibility
2. **Add optional word-level timing** for supported players
3. **Use ASS/SSA format** for word-level subtitles
4. **Provide fallback** to chunk-level for unsupported players

### Implementation Steps

1. **Extract word-level timing** from ASR (already available)
2. **Generate word-level subtitle file** in ASS/SSA format
3. **Embed both formats** in output video
4. **Let player choose** which format to use

## Code Example

### Word-by-Word Subtitle Generation

```python
def step_write_word_subtitles(word_timings: list[tuple[str, float, float]],
                             output_path: Path, language: str, verbose: bool) -> Path | None:
    """Write word-by-word subtitles in ASS format."""
    
    ass_lines = [
        "[Script Info]",
        "Title: Word-by-Word Subtitles",
        "ScriptType: v4.00+",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: Default,Arial,48,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,10,10,10,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    
    for word, start, end in word_timings:
        # Calculate timing in ASS format (seconds, centiseconds)
        start_cs = int(start * 100)  # centiseconds
        end_cs = int(end * 100)
        
        # Create word cue with timing
        ass_lines.append(
            f"Dialogue: 0,{start_cs//360000}:{(start_cs//6000)%60}:{(start_cs//100)%60},{end_cs//360000}:{(end_cs//6000)%60}:{(end_cs//100)%60},Default,,0,0,0,,{word}"
        )
    
    ass_path = output_path.with_suffix(".ass")
    ass_path.write_text("\n".join(ass_lines), encoding="utf-8")
    
    return ass_path
```

## Conclusion

### Can We Make Word-by-Word Subtitles?

**Yes, but with limitations:**

1. **Technical feasibility**: Yes, word-level timing is available from ASR
2. **Format support**: Limited to formats that support word-level timing (ASS/SSA, WebVTT)
3. **Player support**: Not all video players support word-level subtitles
4. **User experience**: May be distracting for some users

### Recommendation

**For most use cases, chunk-level subtitles are better:**

- ✅ More readable
- ✅ Better player support
- ✅ Less distracting
- ✅ Easier to implement

**For special cases (karaoke, language learning), word-by-word subtitles can be useful:**

- ✅ Precise synchronization
- ✅ Engaging for language learning
- ✅ Karaoke-style implementation

### Best Approach

**Provide both options:**

1. **Default**: Chunk-level subtitles (current system)
2. **Optional**: Word-by-word subtitles (for supported players)

This way, users get the best experience regardless of their player's capabilities.
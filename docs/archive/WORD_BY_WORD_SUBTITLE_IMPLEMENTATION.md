# Word-by-Word Subtitle Implementation

## Overview

This document explains how to implement word-by-word subtitle synchronization, where each word appears on screen exactly when it's spoken.

## Current System Limitations

The current system provides **chunk-level timing**:
- Multiple words grouped together
- Subtitles appear/disappear at chunk boundaries
- No word-level precision

## Word-by-Word Implementation

### Option 1: Word-by-Word SRT (Simple)

Create separate SRT cues for each word:

```srt
1
00:00:00,000 --> 00:00:00,500
Привет

2
00:00:00,500 --> 00:00:01,000
мир
```

**Implementation:**

```python
def step_write_word_subtitles(word_timings: list[tuple[str, float, float]],
                             output_path: Path, language: str, verbose: bool) -> Path | None:
    """Write word-by-word subtitles in SRT format."""
    
    srt_lines = []
    cue_number = 0
    
    for word, start, end in word_timings:
        cue_number += 1
        start_ts = _format_srt_time(start)
        end_ts = _format_srt_time(end)
        
        srt_lines.append(f"{cue_number}")
        srt_lines.append(f"{start_ts} --> {end_ts}")
        srt_lines.append(word)
        srt_lines.append("")
    
    subtitle_path = output_path.with_suffix(".words.srt")
    subtitle_path.write_text("\n".join(srt_lines), encoding="utf-8")
    
    return subtitle_path
```

### Option 2: Karaoke-Style ASS/SSA (Advanced)

Use ASS/SSA format with word-level timing and highlighting:

```ass
[Script Info]
Title: Word-by-Word Subtitles
ScriptType: v4.00+

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,48,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,10,10,10,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.00,0:00:00.500,Default,,0,0,0,,{\k40}Привет{\k0}
Dialogue: 0,0:00:00.500,0:00:01.000,Default,,0,0,0,,{\k40}мир{\k0}
```

**Implementation:**

```python
def step_write_karaoke_subtitles(word_timings: list[tuple[str, float, float]],
                                output_path: Path, language: str, verbose: bool) -> Path | None:
    """Write word-by-word subtitles in ASS format with karaoke effects."""
    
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
        start_ass = f"{start_cs//360000}:{(start_cs//6000)%60}:{(start_cs//100)%60}"
        end_ass = f"{end_cs//360000}:{(end_cs//6000)%60}:{(end_cs//100)%60}"
        
        # Create karaoke timing commands
        duration = end - start
        word_karaoke = _generate_karaoke_effects(word, start, duration)
        
        ass_lines.append(
            f"Dialogue: 0,{start_ass},{end_ass},Default,,0,0,0,,{word_karaoke}"
        )
    
    subtitle_path = output_path.with_suffix(".ass")
    subtitle_path.write_text("\n".join(ass_lines), encoding="utf-8")
    
    return subtitle_path

def _generate_karaoke_effects(text: str, start: float, duration: float) -> str:
    """Generate karaoke timing effects for a word."""
    # Simple karaoke effect: word appears and stays
    return f"{{\\k40}}{text}{{\\k0}}"
```

### Option 3: WebVTT with Word Timing

Use WebVTT with word-level timing:

```vtt
WEBVTT

00:00:00.000 --> 00:00:00.500
<v voice="male">Привет</v>

00:00:00.500 --> 00:00:01.000
<v voice="male">мир</v>
```

**Implementation:**

```python
def step_write_webvtt_subtitles(word_timings: list[tuple[str, float, float]],
                               output_path: Path, language: str, verbose: bool) -> Path | None:
    """Write word-by-word subtitles in WebVTT format."""
    
    vtt_lines = ["WEBVTT", ""]
    
    for word, start, end in word_timings:
        start_ts = _format_vtt_time(start)
        end_ts = _format_vtt_time(end)
        
        vtt_lines.append(f"{start_ts} --> {end_ts}")
        vtt_lines.append(f"<v voice=\"male\">{word}</v>")
        vtt_lines.append("")
    
    subtitle_path = output_path.with_suffix(".vtt")
    subtitle_path.write_text("\n".join(vtt_lines), encoding="utf-8")
    
    return subtitle_path

def _format_vtt_time(seconds: float) -> str:
    """Format seconds as WebVTT timestamp (HH:MM:SS.mmm)."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"
```

## Integration with Pipeline

### Adding Word-by-Word Subtitles to Pipeline

```python
# In pipeline.py, add option for word-by-word subtitles
p.add_argument("--word-subtitles", action="store_true",
               help="Generate word-by-word subtitles (one word per cue)")

# In main(), add word-by-word subtitle generation
if args.word_subtitles:
    word_timings = _word_timings_from_asr(asr_result)
    word_subtitle_path = step_write_word_subtitles(word_timings, output_path, args.language, verbose)
    log(f"Wrote word-by-word subtitles: {word_subtitle_path}", verbose)
```

## Best Practices

### 1. Timing Precision

- Use forced aligner for precise word-level timing
- Ensure minimum 100ms per word
- Add small padding (50ms) for natural timing

### 2. Readability

- Don't make words too short (< 200ms)
- Group very short words with following words
- Maintain natural reading pace

### 3. Player Compatibility

- Provide fallback to chunk-level subtitles
- Use widely-supported formats (SRT, ASS)
- Test with major video players

## Conclusion

### Can We Make Word-by-Word Subtitles?

**Yes, technically possible**, but with limitations:

1. **Technical feasibility**: Yes, word-level timing is available from ASR
2. **Format support**: Limited to formats that support word-level timing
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
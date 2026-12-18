# Word-by-Word Subtitle System

## Overview

The word-by-word subtitle system provides precise synchronization between subtitles and speech by showing each word exactly when it's spoken. This is similar to karaoke-style subtitles where words appear one by one in sync with the audio.

## How It Works

### 1. Word-Level Timing from ASR

The ASR system provides precise word-level timestamps via the forced aligner:

```python
word_timings = _word_timings_from_asr(asr_result)
# Returns: [("word1", 0.0, 0.5), ("word2", 0.5, 1.0), ...]
```

### 2. Multiple Subtitle Formats

The system generates subtitles in multiple formats for maximum compatibility:

- **SRT** (SubRip) - Most widely supported
- **WebVTT** - Web standard
- **ASS** (Advanced SubStation Alpha) - Karaoke-style timing
- **JSON** - Machine-readable format

### 3. Karaoke-Style Timing

For ASS format, the system generates karaoke-style timing effects:

```ass
Dialogue: 0,0:00:00.00,0:00:00.50,Default,,0,0,0,,{\k40}Привет{\k0}
```

## Usage

### Command Line

```bash
# Generate word-by-word subtitles
python pipeline.py input.mkv --output translated.mkv --word-subtitles

# Specify subtitle format
python pipeline.py input.mkv --output translated.mkv --word-subtitles --word-subtitle-format vtt

# Generate both word and traditional subtitles
python pipeline.py input.mkv --output translated.mkv --word-subtitles --embed-subtitles
```

### Web Interface

1. Check the "📝 Embed subtitles" checkbox
2. Check the "🎤 Word-by-word subtitles" checkbox
3. Select your desired subtitle format
4. Upload your video and click "Translate"

## Subtitle Formats

### SRT (SubRip)

```srt
1
00:00:00,000 --> 00:00:00,500
Привет

2
00:00:00,500 --> 00:00:01,000
мир
```

**Pros**: 
- Most widely supported
- Simple and readable
- Works with almost all video players

**Cons**: 
- No native karaoke timing support
- May cause timing issues with rapid word changes

### WebVTT (Web Video Text Tracks)

```vtt
WEBVTT

00:00:00.000 --> 00:00:00.500
Привет

00:00:00.500 --> 00:00:01.000
мир
```

**Pros**:
- Web standard
- Good browser support
- Can support timing hints

**Cons**:
- Limited player support
- Not as widely used as SRT

### ASS (Advanced SubStation Alpha)

```ass
[Script Info]
Title: Translated Subtitles
ScriptType: v4.00+

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,48,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,10,10,10,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.00,0:00:00.50,Default,,0,0,0,,{\k40}Привет{\k0}
Dialogue: 0,0:00:00.50,0:00:01.00,Default,,0,0,0,,{\k40}мир{\k0}
```

**Pros**:
- Native support for karaoke timing
- Smooth animations
- Precise control over styling

**Cons**:
- Limited player support
- More complex to implement

### JSON

```json
{
  "language": "ru",
  "words": [
    {"text": "Привет", "start": 0.0, "end": 0.5},
    {"text": "мир", "start": 0.5, "end": 1.0}
  ],
  "timing": {
    "total_words": 2,
    "total_duration": 1.0,
    "average_word_duration": 0.5
  }
}
```

**Pros**:
- Machine-readable
- Easy to parse and manipulate
- Can be used for custom applications

**Cons**:
- Not a standard subtitle format
- Requires custom player support

## Implementation

### Core Module

The word-by-word subtitle system is implemented in `vtlib/word_subtitles.py`:

```python
def step_write_word_subtitles(word_timings: list[tuple[str, float, float]],
                             output_path: Path, language: str, verbose: bool) -> Path | None:
    """Write word-by-word subtitles in multiple formats."""
    # Generate multiple subtitle formats
    formats = {
        'srt': _write_srt_subtitles,
        'vtt': _write_vtt_subtitles,
        'ass': _write_ass_subtitles,
        'json': _write_json_subtitles,
    }
    
    # Write subtitle files
    subtitle_files = {}
    temp_dir = output_path.parent / f"{output_path.stem}_subtitles"
    temp_dir.mkdir(exist_ok=True)
    
    for fmt, writer in formats.items():
        filepath = temp_dir / f"translated.{fmt}"
        writer(word_timings, filepath, language)
        subtitle_files[fmt] = filepath
    
    return subtitle_files['srt'] if 'srt' in subtitle_files else None
```

### Format Writers

Each format has its own writer function:

- `_write_srt_subtitles()` - Writes SubRip format
- `_write_vtt_subtitles()` - Writes WebVTT format
- `_write_ass_subtitles()` - Writes ASS format with karaoke effects
- `_write_json_subtitles()` - Writes JSON format

## Advantages

### 1. Precise Synchronization

Word-by-word subtitles provide exact synchronization with the voice:

- Each word appears exactly when spoken
- No delay between speech and subtitle
- Perfect for language learning

### 2. Better Readability

- Each word is displayed separately
- Easy to read and follow
- Good for accessibility

### 3. Language Learning

- Helps learners follow along with spoken content
- Useful for vocabulary building
- Good for pronunciation practice

## Disadvantages

### 1. Player Compatibility

- Not all video players support word-level subtitles
- May cause timing issues with some players
- Requires player with proper subtitle support

### 2. Visual Distraction

- Moving text can be distracting
- May not be suitable for all video types
- Can be overwhelming with fast speech

### 3. Implementation Complexity

- More complex than traditional subtitles
- Requires precise word-level timing
- May not work well with all languages

## Use Cases

### Good Use Cases

1. **Language Learning**: Precise timing helps learners follow along
2. **Karaoke**: Perfect for singing lyrics
3. **Accessibility**: Good for hard-of-hearing users
4. **Video Subtitles**: Clear, precise timing

### Poor Use Cases

1. **Fast-paced Dialogue**: Words may appear too quickly
2. **Technical Content**: May be distracting
3. **Background Subtitles**: Can be overwhelming
4. **Multiple Languages**: May not support all languages well

## Best Practices

### 1. Timing

- Ensure minimum 100ms per word
- Don't make words too short
- Add small padding for natural timing

### 2. Formatting

- Use clear, readable fonts
- Ensure good contrast
- Position subtitles consistently

### 3. Testing

- Test with multiple video players
- Verify timing accuracy
- Check readability

## Comparison with Traditional Subtitles

| Feature | Word-by-Word | Traditional |
|---------|--------------|-------------|
| **Precision** | High (word-level) | Medium (chunk-level) |
| **Readability** | Good | Very Good |
| **Player Support** | Limited | Excellent |
| **Implementation** | Complex | Simple |
| **Visual Impact** | High | Medium |

## Conclusion

The word-by-word subtitle system provides precise synchronization with the voice using word-level timing from the ASR. This is useful for language learning, karaoke, and accessibility applications.

**Recommendation**: Use word-by-word subtitles when precise timing is important, but provide traditional subtitles as a fallback for compatibility.
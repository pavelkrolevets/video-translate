# Subtitle System - Traditional Chunk-Level (Default)

## Overview

The system now uses **traditional chunk-level subtitles** as the default, which is the most widely supported and readable format. Word-by-word subtitles are available as an optional feature but are not enabled by default.

## Current System

### Default: Traditional Chunk-Level Subtitles

The system generates **traditional chunk-level subtitles** that are:

- ✅ **Most widely supported** - Works with all video players
- ✅ **Highly readable** - Each chunk contains multiple words
- ✅ **Simpler to implement** - Well-established standard
- ✅ **Less distracting** - No moving text

### Subtitle Format

```srt
1
00:00:00,000 --> 00:00:05,000
Это длинная строка текста,
которая разбивается на несколько строк

2
00:00:05,000 --> 00:00:10,000
Это тест
```

## Usage

### Command Line

```bash
# Traditional subtitles are embedded by default (--no-subtitles skips them)
python pipeline.py input.mkv --output translated.mkv
```

### Web Interface

1. The "📝 Embed subtitles" checkbox is checked by default
2. Upload your video
3. Click "Translate"

## Subtitle Properties

### Timing

- **Start time**: When the subtitle appears
- **End time**: When the subtitle disappears
- **Format**: HH:MM:SS,mmm (hours:minutes:seconds,milliseconds)

### Formatting

- **Max chars per line**: 42 characters
- **Lines per cue**: 2 lines maximum
- **Automatic wrapping**: Long lines are split at word boundaries

### Language

Subtitles are tagged with the target language using ISO 639-1 codes.

## Advantages

### 1. Wide Compatibility
- Works with virtually all video players
- Standard subtitle format
- No special player support needed

### 2. Readability
- Clear, readable text
- Natural appearance
- Easy to read at normal speed

### 3. Simplicity
- Simple to implement
- Easy to generate
- Easy to read and understand

## Comparison: Traditional vs. Word-by-Word

| Feature | Traditional (Default) | Word-by-Word (Optional) |
|---------|----------------------|-------------------------|
| **Readability** | Very Good | Good |
| **Player Support** | Excellent | Limited |
| **Implementation** | Simple | Complex |
| **Visual Impact** | Medium | High |
| **Distraction** | Low | Medium |

## Conclusion

The system now uses **traditional chunk-level subtitles** as the default, which provides the best balance of readability, compatibility, and simplicity. This is the most widely used subtitle format and works with virtually all video players.

**Key features**:
- ✅ Traditional chunk-level subtitles (default)
- ✅ Multiple words per subtitle cue
- ✅ Automatic line wrapping
- ✅ Language metadata
- ✅ Soft subtitle track (can be enabled/disabled)
- ✅ Proper timing alignment with voice
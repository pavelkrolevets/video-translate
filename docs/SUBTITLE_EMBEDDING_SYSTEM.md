# Subtitle Embedding System

## Overview

The system supports embedding translated subtitles directly into the output video file as a soft subtitle track. This allows video players to display, hide, or select subtitles based on user preference.

## How It Works

### 1. Subtitle Generation

Subtitles are embedded by default (opt out with `--no-subtitles`). When enabled, the system:

1. **Generates subtitle file**: Creates an SRT file with timing ranges from the source audio
2. **Embeds in video**: Adds the subtitle file as a soft subtitle track in the output video
3. **Sets metadata**: Tags the subtitle track with the target language

### 2. Subtitle Timing

Subtitle timing follows the voice by:

- Using word-level timestamps from ASR
- Mapping each chunk to its source time range
- Placing subtitle cues at the same timing as the audio

## Usage

### Command Line

```bash
# Subtitles are embedded by default
python pipeline.py input.mkv --output translated.mkv

# Skip embedding
python pipeline.py input.mkv --output translated.mkv --no-subtitles
```

### Web UI

1. The "📝 Embed subtitles into video file" checkbox is checked by default (uncheck to skip)
2. Upload your video
3. Click "Translate"

## Subtitle Format

The system generates SRT (SubRip) subtitle files with the following format:

```srt
1
00:00:00,000 --> 00:00:05,000
Привет мир

2
00:00:05,000 --> 00:00:10,000
Это тест
```

### Timing

- **Start time**: When the subtitle appears
- **End time**: When the subtitle disappears
- **Format**: HH:MM:SS,mmm (hours:minutes:seconds,milliseconds)

## Subtitle Features

### 1. Multi-line Support

Subtitles can have multiple lines, with automatic wrapping:

```srt
1
00:00:00,000 --> 00:00:05,000
Это длинная строка текста,
которая разбивается на несколько строк
```

### 2. Line Limits

- **Max chars per line**: 42 characters
- **Lines per cue**: 2 lines maximum
- **Automatic wrapping**: Long lines are split at word boundaries

### 3. Language Metadata

Subtitles are tagged with the target language using ISO 639-1 codes:

```xml
<subtitle language="rus">
  <p>Привет мир</p>
</subtitle>
```

## Technical Implementation

### Subtitle Writing

```python
def step_write_subtitles(translated: list[str], chunk_ranges: list[tuple[float, float]],
                         output_path: Path, language: str, verbose: bool) -> Path | None:
    """Write a multi-line SRT file with timing ranges next to the output."""
    # ... implementation
```

### Subtitle Embedding

```python
def step_mux(input_path: Path, translated_wav: Path, output_path: Path, temp_dir: Path,
             original_language: str, translated_language: str, verbose: bool,
             subtitle_path: Path | None = None) -> None:
    """Mux the original video + all original audio + the translated audio track (and optionally subtitles)."""
    # ... implementation
```

## Testing

### Test Subtitle Creation

```bash
.venv/bin/python tests/test_subtitle_embedding.py input.mkv translated.mkv
```

### Test Subtitle Timing

```bash
.venv/bin/python tests/test_subtitle_timing.py input.mkv translated.mkv translated.srt
```

## Verification

To verify that subtitles are properly embedded:

1. **Check subtitle streams**:
   ```bash
   ffprobe -v error -select_streams s -show_streams output.mkv
   ```

2. **Extract subtitle stream**:
   ```bash
   ffmpeg -i output.mkv -map 0:s:0 extracted.srt
   ```

3. **Check subtitle metadata**:
   ```bash
   ffprobe -v error -show_format output.mkv
   ```

## Common Issues

### Subtitles Not Visible

- Check that the subtitle track is enabled in your video player
- Verify that the subtitle language is set correctly
- Ensure the subtitle file is properly formatted

### Subtitles Out of Sync

- Check that the ASR provides accurate word-level timestamps
- Verify that the chunk boundaries align with the speech
- Test with a known good timing file

### Subtitles Not Embedded

- Check that `--no-subtitles` was not passed
- Verify that the subtitle file exists
- Check ffmpeg logs for errors

## Best Practices

### For Best Results

1. **Use high-quality ASR**: Better word-level timestamps = better timing
2. **Verify timing manually**: Spot-check a few subtitle cues
3. **Test with different players**: Different players handle subtitles differently

### Subtitle Formatting

1. **Keep lines short**: Max 42 characters per line
2. **Use proper punctuation**: Add commas, periods, etc.
3. **Match speech timing**: Subtitles should appear when speech is heard

## Conclusion

The subtitle embedding system provides a way to include translated subtitles directly in the output video file. Subtitles are timed to follow the voice, with proper language metadata and formatting.

**Key features**:
- ✅ SRT subtitle format
- ✅ Multi-line support
- ✅ Automatic line wrapping
- ✅ Language metadata
- ✅ Soft subtitle track (can be enabled/disabled)
- ✅ Proper timing alignment with voice
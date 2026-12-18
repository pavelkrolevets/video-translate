# Subtitle Embedding - Summary

## Question: Are translated subtitles added to the resulting video?

**Answer: Yes, but only when explicitly requested.**

## How It Works

### 1. Command Line Usage

Subtitles are embedded only when the `--embed-subtitles` flag is used:

```bash
# Without subtitles (default)
python pipeline.py input.mkv --output translated.mkv

# With subtitles
python pipeline.py input.mkv --output translated.mkv --embed-subtitles
```

### 2. Web UI Usage

In the web interface, subtitles are embedded only when the checkbox is checked:

```
☐ 📝 Embed subtitles into video file
```

When checked, the system:
1. Generates an SRT subtitle file
2. Embeds it as a soft subtitle track in the output video
3. Sets the language metadata

## What Gets Embedded

### Subtitle File Format

The system generates SRT (SubRip) subtitle files:

```srt
1
00:00:00,000 --> 00:00:05,000
Привет мир

2
00:00:05,000 --> 00:00:10,000
Это тест
```

### Subtitle Track Properties

- **Format**: SRT (SubRip)
- **Type**: Soft subtitle track (can be enabled/disabled)
- **Language**: Tagged with target language (e.g., "rus" for Russian)
- **Timing**: Follows the voice using word-level timestamps from ASR

## Technical Implementation

### Pipeline Flow

1. **Translation**: Text is translated
2. **Subtitle generation**: SRT file is created with timing ranges
3. **Muxing**: Subtitle file is embedded as a soft subtitle track
4. **Output**: Final video contains both audio and subtitle tracks

### Code Locations

- **Subtitle writing**: `vtlib/output.py` - `step_write_subtitles()`
- **Subtitle embedding**: `vtlib/mux.py` - `step_mux()`
- **Command-line flag**: `pipeline.py` - `--embed-subtitles`
- **Web UI checkbox**: `templates/index.html` - "Embed subtitles" checkbox

## Verification

To verify that subtitles are properly embedded:

```bash
# Check subtitle streams
ffprobe -v error -select_streams s -show_streams output.mkv

# Extract subtitle stream
ffmpeg -i output.mkv -map 0:s:0 extracted.srt

# Check subtitle metadata
ffprobe -v error -show_format output.mkv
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

## Key Points

### ✅ What Works

- **Subtitle generation**: SRT files are created with proper timing
- **Subtitle embedding**: Subtitles are embedded as soft tracks
- **Language metadata**: Subtitles are tagged with target language
- **Timing alignment**: Subtitles follow the voice using ASR timestamps

### ⚠️ Important Notes

- **Not embedded by default**: Subtitles are only embedded when explicitly requested
- **Soft track**: Subtitles can be enabled/disabled in video players
- **Multi-language**: Supports multiple subtitle languages (one per language)

## Conclusion

**Yes, translated subtitles are added to the resulting video**, but only when explicitly requested via:
- Command-line flag: `--embed-subtitles`
- Web UI checkbox: "📝 Embed subtitles into video file"

When enabled, the system:
1. Generates an SRT subtitle file with proper timing
2. Embeds it as a soft subtitle track in the output video
3. Sets the language metadata

The subtitles are timed to follow the voice using word-level timestamps from ASR, ensuring proper synchronization.
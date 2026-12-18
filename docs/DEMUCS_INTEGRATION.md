# Vocal Separation Integration

**Date:** 2026-12-15  
**Status:** ✅ Complete

## Summary

Added Demucs-based vocal separation to improve ASR accuracy by removing background music/noise before transcription.

## Changes

### New module: `vtlib/separate.py`
- `separate_vocals(audio_path, output_dir, model)` — separate audio into vocals + accompaniment using Demucs
- `separate_vocals_fallback(audio_path, output_dir)` — frequency-based fallback (when Demucs is not available)
- `get_demucs_model_info()` — list available Demucs models

### Updated modules

**`vtlib/config.py`**
- Added `DEMUCS_MODEL = "htdemucs"` (default model)

**`vtlib/__init__.py`**
- Exported `separate_vocals`, `separate_vocals_fallback`, `get_demucs_model_info`

**`pipeline.py`**
- Added `--separate-vocals` flag (default: off)
- Added `--demucs-model` flag (default: htdemucs)
- Integrated vocal separation into Stage 1 (after audio extraction, before ASR)
- When enabled, uses separated vocals for transcription (improved accuracy)

**`requirements.txt`**
- Added `demucs==4.1.0` and dependencies (`julius`, `lameenc`, `sphn`, `pyyaml`)

**`README.md`**
- Added "Vocal separation (optional)" section with usage examples
- Updated pipeline stages table to include vocal separation step
- Added CLI flags documentation

## Usage

```bash
# Vocal separation is enabled by default
.venv/bin/python pipeline.py input.mkv

# Disable vocal separation
.venv/bin/python pipeline.py input.mkv --no-separate-vocals

# Use a specific Demucs model
.venv/bin/python pipeline.py input.mkv --demucs-model htdemucs_ft
```

## How it works

1. Audio is extracted from the video as usual
2. If `--separate-vocals` is enabled, Demucs separates the audio into "vocals" and "accompaniment" stems
3. The vocals stem is used for transcription (cleaner speech, better ASR accuracy)
4. The accompaniment stem stays part of the mixed output at low volume

## Benefits

- **Better ASR accuracy** — removing background music/noise improves transcription quality
- **Cleaner source audio** — vocals-only input for translation and TTS
- **Enabled by default** — vocal separation is always on unless explicitly disabled

## Available Demucs models

| Model | Description |
|-------|-------------|
| `mdx_extra` | MDX Extra model, great quality (default) |
| `htdemucs` | Hybrid transformer model, good quality |
| `htdemucs_ft` | Fine-tuned version, better quality (slower) |
| `htdemucs_6s` | 6-stem model (adds guitar & piano) |

---

**Impact:** Vocal separation is enabled by default for better ASR accuracy. Use `--no-separate-vocals` to disable.
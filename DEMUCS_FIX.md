# Demucs Integration Fix

## Problem

The pipeline was failing with the error:
```
demucs.separate: error: unrecognized arguments: --wav
```

## Root Cause

The code in `vtlib/separate.py` was using the `--wav` flag when calling Demucs, but this flag doesn't exist in Demucs 4.1.0. Demucs outputs WAV files by default.

## Solution

Fixed the Demucs command construction in `vtlib/separate.py`:

### Before (incorrect):
```python
cmd = [
    "demucs",
    "--wav",  # ❌ This flag doesn't exist
    "--two-stems=vocals",
    "-o", str(demucs_output),
    str(audio_path),
]
```

### After (correct):
```python
cmd = [
    sys.executable,
    "-m", "demucs.separate",
    "--two-stems=vocals",
    "-o", str(demucs_output),
    str(audio_path),
]
```

## Key Changes

1. **Removed `--wav` flag**: Demucs outputs WAV by default, no flag needed
2. **Use `python -m demucs.separate`**: Ensures we use the correct Python environment and module
3. **Use `sys.executable`**: Guarantees we use the same Python interpreter that's running the pipeline

## Why This Works

- **`python -m demucs.separate`**: Invokes the demucs module directly, ensuring the correct environment
- **No `--wav` flag**: Demucs 4.1.0 outputs WAV files by default
- **`--two-stems=vocals`**: Tells Demucs to separate into "vocals" and "no_vocals" (accompaniment)
- **`-o <output_dir>`**: Specifies the output directory

## Demucs Command Structure

The correct Demucs command is:
```bash
python -m demucs.separate --two-stems=vocals -o <output_dir> <input_file>
```

This produces:
- `<output_dir>/<model>/<track_name>/vocals.wav`
- `<output_dir>/<model>/<track_name>/no_vocals.wav` (or "accompaniment.wav")

## Available Models

The following models are available in Demucs 4.1.0:
- `htdemucs` (default, good quality)
- `htdemucs_ft` (fine-tuned, better quality but slower)
- `htdemucs_6s` (6-stem version, adds guitar & piano)
- `mdx_extra` (MDX Extra challenge winner)
- `mdx_extra_q` (quantized version)
- `mdx` (standard MDX model)
- `mdx_q` (quantized version)

## Testing

To test the fix:
```bash
.venv/bin/python tests/test_demucs_fix.py
```

This creates a test audio file and runs the separation, verifying that:
1. The command is constructed correctly
2. Demucs produces the expected output files
3. The output files exist and are valid

## Files Changed

- `vtlib/separate.py`: Fixed command construction in `separate_vocals()` function
- `tests/test_demucs_fix.py`: New test to verify the fix works

## Migration Notes

No migration needed - this is a bug fix that makes the existing code work correctly with Demucs 4.1.0.
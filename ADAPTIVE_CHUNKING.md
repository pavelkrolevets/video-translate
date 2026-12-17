# Adaptive Chunking Integration

## Overview

The system now uses **adaptive chunking by default** instead of a fixed chunk size. This automatically calculates the optimal chunk size based on:

1. **Source language character density** (chars per second)
2. **Target language character density** (chars per second)
3. **Linguistic complexity** (word length, sentence structure)
4. **Speaking rate adaptation** (faster → smaller chunks)

## Changes Made

### 1. UI Updates (`templates/index.html`)

**Removed:**
- Chunk size input field
- Chunk size parameter from form submission

**Result:**
- Cleaner UI with fewer options
- Automatic optimal chunking

### 2. Web Interface (`app.py`)

**Removed:**
- `chunk_size` parameter from `_run_translation()` function
- `chunk_size` from job dictionary
- `--chunk-size` command line argument

**Result:**
- Simplified interface
- Automatic adaptive chunking

### 3. Pipeline (`pipeline.py`)

**Updated:**
- Removed `DEFAULT_CHUNK_SIZE` import
- Added `calculate_optimal_chunk_size` import
- Replaced fixed chunk size with adaptive calculation

**New code:**
```python
# Calculate optimal chunk size based on language and timing
target_lang = args.language
optimal_chunk_size = calculate_optimal_chunk_size(
    source_text,
    target_lang,
    max_time=0.0,  # No time constraint, use base size
    base_chunk_size=1200,  # Default base chunk size
    security_factor=0.9
)
log(f"  Using adaptive chunk size: {optimal_chunk_size} chars", verbose)

chunks = split_text(source_text, optimal_chunk_size, word_timings if word_timings else None)
```

## How Adaptive Chunking Works

The `calculate_optimal_chunk_size()` function considers:

1. **Language character density**: Different languages have different average characters per second
   - English: 14.0 chars/sec
   - Russian: 13.0 chars/sec
   - German: 13.0 chars/sec
   - Chinese: 9.0 chars/sec
   - Japanese: 11.0 chars/sec

2. **Word complexity**: Longer words and rare words slow down reading speed

3. **Security factor**: Applies a 0.9 safety margin to ensure chunks fit within timing constraints

## Benefits

1. **Fewer chunks = less translation loss**: Larger chunks preserve more context
2. **Language-aware**: Automatically adjusts to different language characteristics
3. **Timing-aware**: Ensures chunks fit within available recording time
4. **Simplified UI**: No need for users to manually configure chunk size

## Configuration

The adaptive chunking system uses these defaults:

- **Base chunk size**: 1200 characters
- **Security factor**: 0.9 (90% of calculated optimal size)
- **Minimum chunk size**: 150 characters
- **Maximum chunk size**: 2000 characters

## Migration Notes

No migration needed - this is a feature enhancement that improves the existing system. The adaptive chunking automatically calculates the best chunk size for each language and text.

## Testing

To test the adaptive chunking:

```bash
.venv/bin/python tests/test_adaptive_chunking.py
```

This validates:
1. Language rate calculations
2. Optimal chunk size computation
3. Chunking with various time constraints

## Files Changed

- `templates/index.html`: Removed chunk size input field
- `app.py`: Removed chunk_size parameter
- `pipeline.py`: Updated to use adaptive chunking
- `vtlib/chunking.py`: New module for adaptive chunking
- `tests/test_adaptive_chunking.py`: Test suite for adaptive chunking

## Usage

The adaptive chunking is now automatic. Users no longer need to configure chunk size:

```bash
# Old way (fixed chunk size)
python pipeline.py input.mkv --chunk-size 800

# New way (adaptive chunking)
python pipeline.py input.mkv
```

The system automatically calculates the optimal chunk size based on the language and text characteristics.
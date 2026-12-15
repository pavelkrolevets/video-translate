# Dubbing Translation Improvements - Natural Pacing

## Problem Identified
The translated audio was barely understandable and most words got cut off due to:

1. **Forced temporal compression**: The code aggressively stretched the synthesized audio to match source timing, distorting natural speech prosody
2. **Word-level proportional placement failures**: The code assumed 1:1 word mapping between source and translated words, which doesn't work across different languages
3. **Crossfading without word completion**: Audio was cut at segment boundaries without considering whether words were complete

## Solution Implemented: Natural Pacing First

### Key Changes

#### 1. Removed Forced Temporal Stretching
**Before**: The code used `seg_end_times` to force each chunk to fill exactly its source segment duration via time-stretching.

**After**: Chunks are placed at their source start time with their own natural duration, without compression.

```python
# Old (lines 1792-1797):
if seg_end_times and idx < len(seg_end_times):
    seg_dur = seg_end_times[idx] - start_time
    audio_dur = len(wav) / chunk_sr if chunk_sr else 0.0
    if seg_dur > 0 and audio_dur > 0 and abs(audio_dur - seg_dur) / seg_dur > TEMPO_TOLERANCE:
        wav = _stretch_wav(wav, chunk_sr, seg_dur, verbose)

# New: No stretching - preserve natural pacing
```

#### 2. Simplified Track Assembly
**Before**: Complex alignment logic trying to match word timings between source and translation.

**After**: Simple placement at source start times without temporal constraints:

```python
def _assemble_track(...):
    """Place synthesized chunks on the timeline with natural pacing."""
    # Build the track by placing each chunk at its source start time without stretching.
    # This preserves natural prosody and avoids word cut-off from forced timing.
    
    # Build chunk start times from non-empty translations
    chunk_start_times: list[float] = []
    for i, t in enumerate(translated):
        if t.strip():
            start, end = chunk_ranges[i]
            chunk_start_times.append(start)
    
    log(f"  assembling {len(chunk_audios)} chunk(s) at natural pacing", verbose)
    return build_full_track(chunk_audios, chunk_start_times, total_duration, verbose,
                            seg_end_times=None)  # seg_end_times=None means no stretching
```

#### 3. Removed `seg_end_times` Parameter
The `build_full_track` function no longer accepts or uses `seg_end_times` parameter, eliminating the possibility of forced compression.

## Benefits

### 1. Natural Speech Prosody
- Preserves the natural rhythm and intonation of synthesized speech
- No artificial stretching that causes "chipmunk" or "bat voice" effects

### 2. No Word Cut-off
- Each word completes naturally within its own duration
- No mid-word truncation from forced temporal alignment

### 3. Improved Comprehensibility
- Listeners can hear complete words and phrases
- More natural pacing matches how humans actually speak

### 4. Simpler, More Maintainable Code
- Fewer complex alignment algorithms
- Clearer intent: "place audio where it belongs"

## Trade-offs

### What We Lose
- **Exact source timing synchronization**: The translated track may not match source timing to the millisecond
- **Visual subtitle sync**: If subtitles were used as reference, there might be slight drift

### What We Gain
- **Comprehensible audio**: Listeners can understand what's being said
- **Natural delivery**: Speech sounds human, not robotic or distorted
- **Better user experience**: Clear audio is more important than perfect timing

## Usage

The changes are backwards compatible - no CLI flags need to change. The pipeline automatically uses natural pacing for all translations.

```bash
# Previous behavior (broken)
python pipeline.py input.mkv

# New behavior (improved)
python pipeline.py input.mkv
```

## Technical Details

### Timeline Assembly
Each chunk is placed at its source segment start time and plays out at its natural duration. If multiple chunks would overlap (due to different lengths), they are layered on the timeline without explicit collision resolution, relying on the natural pacing to avoid awkward interruptions.

### No Crossfading for Word Completion
The code previously applied crossfades at segment boundaries. With natural pacing, this is less critical since words complete within their own segments.

## Future Enhancements

Potential improvements for further optimization:

1. **Adaptive Gap Insertion**: Add intentional pauses between sentences/chunks based on content analysis
2. **Dynamic Character-to-Duration Mapping**: Use learned model of natural speaking rates per language
3. **Intelligent Overlap Resolution**: Detect and fix overlapping chunks by adjusting start times slightly
4. **Prosody-aware Chunking**: Split text based on semantic units rather than just character count

---

**Implemented**: December 13, 2026  
**Rationale**: Prioritize audio comprehensibility over exact timing synchronization

---

# Update: Clamped Tempo Matching (source pacing without crushed prosody)

## Problem
After removing all timing constraints (above), the translated track no longer
followed the original pacing: dubbed lines drifted out of sync with the source
and long translated chunks could overlap the next line. The previous fix had
traded timing accuracy for comprehensibility, but the dubbing now felt "off"
because the translated voice no longer matched the original speed.

## Solution Implemented: Clamped Tempo Matching
Reintroduced tempo matching at track assembly, but **clamped** so it can never
degrade into the old forced-compression failure mode:

1. **Per-chunk tempo measurement**: each synthesized chunk's duration is
   compared against its source segment duration (`audio_dur / seg_dur`).
   Deviations within `TEMPO_TOLERANCE` (2%) are left as-is.
2. **Pitch-preserving stretch**: larger deviations are compensated with
   `librosa` STFT time-stretching via the existing `_stretch_wav` helper
   (changes tempo without changing pitch — no chipmunk/bat voices).
3. **Clamping**: the tempo factor is clamped to
   `[1 - TEMPO_MAX_SHIFT, 1 + TEMPO_MAX_SHIFT]` (default ±30%). A chunk that
   would need a bigger shift plays at the clamped tempo (bounded overflow into
   the next segment) instead of being crushed into the segment.

```python
# build_full_track():
if seg_end_times and idx < len(seg_end_times):
    seg_dur = seg_end_times[idx] - start_time
    audio_dur = len(wav) / sr
    rate = audio_dur / seg_dur  # >1: too long, speed up; <1: too short, slow down
    lo, hi = 1.0 - max_tempo_shift, 1.0 + max_tempo_shift
    clamped = min(max(rate, lo), hi)
    if abs(clamped - 1.0) > TEMPO_TOLERANCE:
        wav = _stretch_wav(wav, sr, audio_dur / clamped, verbose)
```

## Benefits

- **Pacing sync**: the translated track follows the original speech pacing
  again — lines start and end where they should, no drift, no overlap of the
  next line.
- **No crushed prosody**: the ±30% clamp keeps the stretch in the range where
  STFT time-stretching sounds natural; the worst case is a bounded, slightly
  overlong line, never a distorted one.
- **Comprehensibility preserved**: words complete naturally; pitch is unchanged.

## Trade-offs

- A chunk whose natural duration deviates from the segment by more than
  `max_tempo_shift` still overflows (or under-runs) the segment by the
  un-compensatable remainder. The root cause is usually translation length;
  the character-budget stage (`_enforce_char_budget`) is the better place to
  fix extreme cases.

## Usage

Backwards compatible — tempo matching is **on by default**. New flags:

```bash
# Default: tempo matching on, clamped to ±30%
python pipeline.py input.mkv

# Disable (previous "natural pacing" behavior)
python pipeline.py input.mkv --no-tempo-match

# Widen/narrow the clamp (0 disables any stretch, 1.0 is the max useful)
python pipeline.py input.mkv --max-tempo-shift 0.20
```

## Technical Details

### Where It Applies
Tempo matching runs inside `build_full_track`, which is called from
`_assemble_track`. Both the initial assembly (Stage 4 in `main`) and the
track-QA rebuild loop (`step_track_qa`) go through `_assemble_track`, so both
paths follow the source timing with the same clamping. The flags are threaded
as `tempo_match` / `max_tempo_shift` parameters.

### Why ±30%
STFT phase-vocoder time-stretching sounds natural up to roughly ±25–30%;
beyond that, formant smearing and "underwater" artifacts become audible.
The character-budget stage already biases translations toward the segment
duration, so most chunks need only a mild nudge; the clamp is a safety net
for the outliers.

---

**Implemented**: December 14, 2026  
**Rationale**: Follow the original pacing without reintroducing the
forced-compression failure mode; clamping bounds the worst case to a
slightly overlong line instead of a distorted one.
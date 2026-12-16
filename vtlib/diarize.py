"""Speaker diarization using pyannote-audio.

Separates audio by speaker, identifying who speaks when.
"""

from __future__ import annotations

from pathlib import Path

from .config import DIARIZATION_MODEL
from .util import log


def step_diarize(audio_path: Path, verbose: bool = True, num_speakers: int | None = None):
    """Perform speaker diarization on audio file.

    Args:
        audio_path: Path to audio file (wav, mp3, etc.)
        verbose: Print progress messages
        num_speakers: Expected number of speakers (None = auto-detect)

    Returns:
        List of (start_time, end_time, speaker_id) tuples
    """
    log(f"Performing speaker diarization using pyannote...", verbose)

    try:
        from pyannote.audio import Pipeline
        import torch
    except ImportError as e:
        raise RuntimeError(
            f"pyannote-audio is not installed. Install it with: pip install pyannote-audio\n{e}"
        )

    try:
        # Load the diarization pipeline (model downloads on first use)
        log(f"  Loading model: {DIARIZATION_MODEL}", verbose)
        pipeline = Pipeline.from_pretrained(DIARIZATION_MODEL)

        # Move to GPU if available (MPS on Apple Silicon)
        if torch.backends.mps.is_available():
            pipeline = pipeline.to(torch.device("mps"))
        elif torch.cuda.is_available():
            pipeline = pipeline.to(torch.device("cuda"))

        log(f"  Running diarization on: {audio_path.name}", verbose)

        # Run diarization
        diarization = pipeline(str(audio_path), num_speakers=num_speakers)

        # Extract segments
        segments = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            segments.append((turn.start, turn.end, speaker))

        log(f"  Found {len(set(s for _, _, s in segments))} speaker(s)", verbose)
        log(f"  Created {len(segments)} segment(s)", verbose)

        return segments

    except Exception as e:
        raise RuntimeError(f"Diarization failed: {e}")


def segments_to_speaker_map(segments: list[tuple[float, float, str]]) -> dict[str, str]:
    """Create a mapping from speaker ID to representative name.

    Args:
        segments: List of (start, end, speaker_id) tuples

    Returns:
        Dict mapping speaker_id to display name
    """
    if not segments:
        return {}

    # Group segments by speaker
    speaker_times: dict[str, float] = {}
    for start, end, speaker in segments:
        if speaker not in speaker_times:
            speaker_times[speaker] = 0.0
        speaker_times[speaker] += end - start

    # Sort by total time (most speaking time first) to assign S1, S2, ...
    sorted_speakers = sorted(speaker_times.keys(), key=lambda s: speaker_times[s], reverse=True)

    # Create mapping S1 -> most time, S2 -> second most, etc.
    return {old: f"S{idx + 1}" for idx, old in enumerate(sorted_speakers)}


def assign_speaker_to_text(text: str, segments: list[tuple[float, float, str]]) -> str:
    """Assign speaker labels to text based on timing.

    This is a placeholder - the actual integration would need to align
    the text with the audio timing.
    """
    # TODO: Implement proper text-speaker alignment
    return text
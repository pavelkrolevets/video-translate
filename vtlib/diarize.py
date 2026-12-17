"""Speaker diarization using DiariZen (BUT Speech@FIT).

Separates audio by speaker, identifying who speaks when.

Runs DiariZen in an isolated sub-environment (.venv-diarizen) to avoid
dependency conflicts with the main environment (DiariZen requires an
older stack: numpy<2, torch 2.2-era API).
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from .config import (
    DIARIZATION_MODEL,
    DIARIZATION_MODEL_DIARIZEN,
    DIARIZATION_BACKEND,
)
from .util import log

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIARIZEN_VENV = PROJECT_ROOT / ".venv-diarizen"


def _get_diarizen_python() -> str:
    """Return the python executable of the DiariZen sub-environment."""
    python = DIARIZEN_VENV / "bin" / "python"
    if not python.exists():
        raise RuntimeError(
            "DiariZen sub-environment not found. "
            "Run ./install_dependencies.sh to set it up "
            "(creates .venv-diarizen)."
        )
    return str(python)


def _list_available_models() -> list[dict[str, str]]:
    """List available speaker diarization models.

    Returns list of model info dictionaries.
    """
    return [
        {
            "name": "diarizen-wavlm-large",
            "label": "DiariZen WavLM Large (BUT FIT, default)",
            "id": DIARIZATION_MODEL_DIARIZEN,
            "source": "DiariZen",
        },
    ]


def get_available_models() -> list[dict[str, str]]:
    """Get available diarization models."""
    try:
        return _list_available_models()
    except Exception:
        # Fallback to hardcode
        return [
            {
                "name": "diarizen-wavlm-large",
                "label": "DiariZen WavLM Large (BUT FIT, default)",
                "id": "BUT-FIT/diarizen-wavlm-large-s80-md",
                "source": "DiariZen",
            },
        ]


def get_model_info(model_id: str) -> dict[str, Any]:
    """Get detailed information about a specific model."""
    info: dict[str, Any] = {
        "id": model_id,
        "type": "diarizen",
        "name": model_id.split("/")[-1] if "/" in model_id else model_id,
    }

    if "diarizen" in model_id.lower():
        info["description"] = "DiariZen WavLM Large (BUT FIT, 200k+ speakers, 16k)"
        info["language"] = "multilingual"
        info["size_mb"] = 10.0  # approximate
    else:
        info["description"] = f"Unknown model: {model_id}"

    return info


def _write_worker_script() -> Path:
    """Write the diarization worker script into a temp dir, return its path.

    The worker runs inside .venv-diarizen, performs diarization and prints
    a single JSON object with the segments to stdout.
    """
    worker = f'''
import json
import sys

from diarizen.pipelines.inference import DiariZenPipeline

def main():
    if len(sys.argv) < 2:
        print("usage: worker.py <audio> [model_id] [num_speakers]", file=sys.stderr)
        sys.exit(2)

    audio_path = sys.argv[1]
    model_id = sys.argv[2] if len(sys.argv) > 2 else "{DIARIZATION_MODEL_DIARIZEN}"
    num_speakers = int(sys.argv[3]) if len(sys.argv) > 3 else None

    pipeline = DiariZenPipeline.from_pretrained(model_id)

    kwargs = {{"sess_name": "audio"}}
    if num_speakers is not None:
        kwargs["num_speakers"] = num_speakers

    result = pipeline(audio_path, **kwargs)

    segments = []
    for turn, _, speaker in result.itertracks(yield_label=True):
        segments.append({{"start": round(turn.start, 3), "end": round(turn.end, 3), "speaker": str(speaker)}})

    print(json.dumps({{"segments": segments}}))

if __name__ == "__main__":
    main()
'''
    tmp_dir = Path(tempfile.mkdtemp(prefix="diarizen_worker_"))
    worker_path = tmp_dir / "worker.py"
    worker_path.write_text(worker, encoding="utf-8")
    return worker_path


def _diarize_with_diarizen(audio_path: Path, model_id: str = None, num_speakers: int | None = None):
    """Run speaker diarization with DiariZen toolkit via subprocess.

    Args:
        audio_path: Path to audio file
        model_id: HuggingFace model id
        num_speakers: Expected number of speakers (None = auto-detect)

    Returns:
        List of (start_time, end_time, speaker_id) tuples
    """
    if model_id is None:
        model_id = DIARIZATION_MODEL_DIARIZEN

    log(f"  Running DiariZen diarization on: {audio_path.name}", False)

    worker_path = _write_worker_script()

    cmd = [_get_diarizen_python(), str(worker_path), str(audio_path), model_id]
    if num_speakers is not None:
        cmd.append(str(num_speakers))

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,  # 5 minutes max for diarization
        )
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"Diarization failed: {e}") from e

    if result.returncode != 0:
        error_msg = result.stderr.strip() if result.stderr else "unknown error"
        raise RuntimeError(f"DiariZen diarization failed: {error_msg}")

    try:
        # Extract JSON from stdout (last line should be the JSON)
        output_lines = result.stdout.strip().split("\n")
        json_line = output_lines[-1]
        data = json.loads(json_line)

        segments = []
        for seg in data.get("segments", []):
            segments.append((float(seg["start"]), float(seg["end"]), str(seg["speaker"])))

        log(f"  Found {len(set(s for _, _, s in segments))} speaker(s)", False)
        log(f"  Created {len(segments)} segment(s)", False)

        return segments

    except (json.JSONDecodeError, KeyError) as e:
        raise RuntimeError(f"Failed to parse DiariZen output: {e}") from e


def step_diarize(audio_path: Path, verbose: bool = True, num_speakers: int | None = None,
                 backend: str = DIARIZATION_BACKEND):
    """Perform speaker diarization on audio file.

    Args:
        audio_path: Path to audio file (wav, mp3, etc.)
        verbose: Print progress messages
        num_speakers: Expected number of speakers (None = auto-detect)
        backend: Diarization backend name (default: from config; only
            "diarizen" is implemented)

    Returns:
        List of (start_time, end_time, speaker_id) tuples
    """
    if backend != "diarizen":
        raise ValueError(
            f"Unknown diarization backend: {backend!r}. Available: diarizen"
        )
    log("Using DiariZen backend...", verbose)
    return _diarize_with_diarizen(audio_path, DIARIZATION_MODEL, num_speakers)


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
"""Speaker diarization using DiariZen (BUT Speech@FIT).

Separates audio by speaker, identifying who speaks when.

Runs DiariZen in an isolated sub-environment (.venv-diarizen) to avoid
dependency conflicts with the main environment (DiariZen requires an
older stack: numpy<2, torch 2.2-era API).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import (
    DIARIZATION_MODEL,
    DIARIZATION_MODEL_DIARIZEN,
    DIARIZATION_BACKEND,
    DIARIZATION_MIN_TIMEOUT,
    DIARIZATION_TIMEOUT_PER_AUDIO_SECOND,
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


def _write_worker_script(work_dir: Path) -> Path:
    """Write the diarization worker script into `work_dir`, return its path.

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
    work_dir.mkdir(parents=True, exist_ok=True)
    worker_path = work_dir / "diarizen_worker.py"
    worker_path.write_text(worker, encoding="utf-8")
    return worker_path


@dataclass
class DiarizationJob:
    """A DiariZen worker running in the background (see start_diarization)."""
    proc: subprocess.Popen
    stdout_path: Path
    stderr_path: Path
    started: float      # time.monotonic() at start
    deadline: float     # time.monotonic() after which the worker is killed


def diarization_timeout(audio_duration_s: float) -> float:
    """Deadline (seconds) for diarizing audio of the given length on CPU."""
    return max(DIARIZATION_MIN_TIMEOUT, DIARIZATION_TIMEOUT_PER_AUDIO_SECOND * audio_duration_s)


def start_diarization(audio_path: Path, num_speakers: int | None = None,
                      backend: str = DIARIZATION_BACKEND, work_dir: Path | None = None,
                      timeout: float = DIARIZATION_MIN_TIMEOUT, model_id: str | None = None,
                      verbose: bool = True) -> DiarizationJob:
    """Start DiariZen in the background and return a job handle.

    DiariZen runs on CPU (it only selects CUDA) and takes minutes on long audio, while
    its output only feeds the sidecar JSON - so the pipeline starts it before ASR and
    collects it with finish_diarization() at the end, hiding its run time behind
    ASR/translation/TTS (which run on the GPU). The worker runs under `nice` so it
    yields CPU to the main pipeline; its stdout/stderr go to files in `work_dir`
    (a full pipe would block it).
    """
    if backend != "diarizen":
        raise ValueError(f"Unknown diarization backend: {backend!r}. Available: diarizen")
    work_dir = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="diarizen_"))
    worker = _write_worker_script(work_dir)
    cmd = [_get_diarizen_python(), str(worker), str(audio_path), model_id or DIARIZATION_MODEL]
    if num_speakers is not None:
        cmd.append(str(num_speakers))
    nice = shutil.which("nice")
    if nice:
        cmd = [nice, "-n", "10"] + cmd
    stdout_path, stderr_path = work_dir / "diarizen_stdout.txt", work_dir / "diarizen_stderr.txt"
    with open(stdout_path, "wb") as out, open(stderr_path, "wb") as err:
        proc = subprocess.Popen(cmd, stdout=out, stderr=err, stdin=subprocess.DEVNULL)
    now = time.monotonic()
    log(f"  DiariZen started in the background (pid {proc.pid}, deadline {timeout:.0f}s)", verbose)
    return DiarizationJob(proc, stdout_path, stderr_path, now, now + timeout)


def cancel_diarization(job: DiarizationJob | None) -> None:
    """Kill a background diarization worker that is still running."""
    if job is not None and job.proc.poll() is None:
        job.proc.kill()
        job.proc.wait()


def finish_diarization(job: DiarizationJob, verbose: bool = True,
                       raise_on_error: bool = False) -> list[tuple[float, float, str]]:
    """Wait for a background diarization job (until its deadline) and parse its segments.

    A worker still running at the deadline is killed. Failures are logged and give []
    (single-speaker fallback) unless `raise_on_error`.
    """
    try:
        remaining = job.deadline - time.monotonic()
        if job.proc.poll() is None:
            log(f"  waiting up to {max(0.0, remaining):.0f}s for diarization to finish ...", verbose)
            try:
                job.proc.wait(timeout=max(0.0, remaining))
            except subprocess.TimeoutExpired:
                cancel_diarization(job)
                raise RuntimeError(
                    f"DiariZen timed out after {time.monotonic() - job.started:.0f}s") from None
        if job.proc.returncode != 0:
            err = job.stderr_path.read_text(encoding="utf-8", errors="replace").strip()
            raise RuntimeError(f"DiariZen diarization failed: {err[-2000:] or 'unknown error'}")
        lines = job.stdout_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        try:
            data = json.loads(lines[-1]) if lines else {}
            segments = [(float(s["start"]), float(s["end"]), str(s["speaker"]))
                        for s in data.get("segments", [])]
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
            raise RuntimeError(f"Failed to parse DiariZen output: {e}") from e
        log(f"  diarization collected after {time.monotonic() - job.started:.0f}s: "
            f"{len(set(s for _, _, s in segments))} speaker(s), {len(segments)} segment(s)", verbose)
        return segments
    except Exception as e:  # noqa: BLE001
        if raise_on_error:
            raise
        log(f"  WARNING: diarization failed: {e}; continuing in single-speaker mode", verbose)
        return []


def _diarize_with_diarizen(audio_path: Path, model_id: str = None, num_speakers: int | None = None,
                           timeout: float = DIARIZATION_MIN_TIMEOUT):
    """Run speaker diarization with DiariZen toolkit via subprocess (blocking).

    Args:
        audio_path: Path to audio file
        model_id: HuggingFace model id
        num_speakers: Expected number of speakers (None = auto-detect)
        timeout: Seconds before the worker is killed

    Returns:
        List of (start_time, end_time, speaker_id) tuples
    """
    with tempfile.TemporaryDirectory(prefix="diarizen_") as tmp:
        job = start_diarization(audio_path, num_speakers=num_speakers, work_dir=Path(tmp),
                                timeout=timeout, model_id=model_id or DIARIZATION_MODEL_DIARIZEN,
                                verbose=False)
        try:
            return finish_diarization(job, verbose=False, raise_on_error=True)
        finally:
            cancel_diarization(job)


def step_diarize(audio_path: Path, verbose: bool = True, num_speakers: int | None = None,
                 backend: str = DIARIZATION_BACKEND, timeout: float = DIARIZATION_MIN_TIMEOUT):
    """Perform speaker diarization on audio file (blocking; see start_diarization for background).

    Args:
        audio_path: Path to audio file (wav, mp3, etc.)
        verbose: Print progress messages
        num_speakers: Expected number of speakers (None = auto-detect)
        backend: Diarization backend name (default: from config; only
            "diarizen" is implemented)
        timeout: Seconds before the worker is killed

    Returns:
        List of (start_time, end_time, speaker_id) tuples
    """
    if backend != "diarizen":
        raise ValueError(
            f"Unknown diarization backend: {backend!r}. Available: diarizen"
        )
    log("Using DiariZen backend...", verbose)
    return _diarize_with_diarizen(audio_path, DIARIZATION_MODEL, num_speakers, timeout=timeout)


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
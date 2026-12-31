"""Per-folder workspace for batch (`--folder`) runs.

A picked folder keeps only its sources and the finished `.translated.mkv`
outputs at its top level. Everything else a batch produces lives in one
hidden subfolder, `<folder>/.translate/`:

    .translate/
      checkpoint.json          batch checkpoint: completed files + in-flight file
      state.json               persistent progress: done / failed / temp files
      work/<stem>/             per-file temp dir (audio, stems, diarize, ...),
                               plus checkpoint.json and the stage payloads
                               (asr.json, translation.json, synthesis.json)
      files/<stem>/            per-file durable artifacts: sidecars
                               (*.timestamps.json, *.translated.json, *.srt,
                               *.quality.json, *.stage-timings.json, *.dub.wav)
                               and <stem>.translated.dubcache/

The per-file checkpoints are what make a stopped batch resumable *inside*
a file, not just between files: each completed stage (extract+separate,
ASR, translation, synthesis) is recorded atomically once its artifacts are
on disk, so a restart re-enters `run_one` at the next stage instead of
redoing ASR / Demucs / translation / TTS. A checkpoint is only trusted
when the source file's identity (size + mtime) and the run options match
the ones recorded in it, and when every artifact it names still exists.

Legacy runs wrote `.translate_checkpoint.json` / `.translate_state.json`
and sidecars/dubcaches at the folder root; `read_batch_checkpoint` /
`read_batch_state` fall back to those files, and a file whose
`.translated.mkv` already exists is still counted as done. Legacy files
are never moved or deleted by this module.
"""

from __future__ import annotations

import json
import os
import types
from pathlib import Path

from .units import DubUnit, Word

WORKSPACE_DIRNAME = ".translate"
CHECKPOINT_NAME = "checkpoint.json"
STATE_NAME = "state.json"
LEGACY_CHECKPOINT_NAME = ".translate_checkpoint.json"
LEGACY_STATE_NAME = ".translate_state.json"
CHECKPOINT_VERSION = 2
STATE_VERSION = 2

# Resume stages, in order. A checkpoint at stage S means every stage up to
# and including S finished and its artifacts are on disk; the next run
# resumes at the stage after S.
STAGES = ("separated", "asr", "translation", "synthesis")


def workspace_dir(folder) -> Path:
    """The `.translate/` subfolder of a picked folder."""
    return Path(folder) / WORKSPACE_DIRNAME


def batch_checkpoint_path(folder) -> Path:
    return workspace_dir(folder) / CHECKPOINT_NAME


def batch_state_path(folder) -> Path:
    return workspace_dir(folder) / STATE_NAME


def file_key(source) -> str:
    """Workspace subfolder name for a source file (its stem)."""
    return Path(source).stem


def work_dir(folder, source) -> Path:
    """Per-file temp directory inside the workspace."""
    return workspace_dir(folder) / "work" / file_key(source)


def files_dir(folder, source) -> Path:
    """Per-file durable-artifacts directory inside the workspace."""
    return workspace_dir(folder) / "files" / file_key(source)


def file_checkpoint_path(folder, source) -> Path:
    return work_dir(folder, source) / "checkpoint.json"


def write_json_atomic(path: Path, payload: dict) -> None:
    """Write JSON via a sibling tmp file + rename (a kill mid-write never
    leaves a half-written checkpoint behind)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> dict | None:
    """Parse a JSON object file, or None when missing / unreadable / not a dict."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def read_batch_checkpoint(folder) -> tuple[dict | None, Path | None]:
    """The batch checkpoint, from `.translate/checkpoint.json`, falling back
    to the legacy `.translate_checkpoint.json` at the folder root.

    Returns (data, path) or (None, None)."""
    for path in (batch_checkpoint_path(folder), Path(folder) / LEGACY_CHECKPOINT_NAME):
        data = read_json(path)
        if data is not None:
            return data, path
    return None, None


def read_batch_state(folder) -> tuple[dict | None, Path | None]:
    """The persistent batch state, new location first, legacy root fallback."""
    for path in (batch_state_path(folder), Path(folder) / LEGACY_STATE_NAME):
        data = read_json(path)
        if data is not None:
            return data, path
    return None, None


def write_batch_checkpoint(path: Path, folder, options: dict,
                           completed: list[str], current: str | None = None) -> None:
    write_json_atomic(Path(path), {
        "version": CHECKPOINT_VERSION,
        "folder": str(Path(folder)),
        "options": dict(options),
        "completed": list(completed),
        "current": current,
    })


def workspace_temp_files(folder) -> list[str]:
    """Durable workspace artifacts, as paths relative to the workspace root.

    Per-file dubcaches (kept for `--update`) and any in-flight `work/`
    directories, so the state file records exactly what the batch left
    behind inside `.translate/`."""
    root = workspace_dir(folder)
    out: list[str] = []
    files_root = root / "files"
    if files_root.is_dir():
        for d in sorted(files_root.glob("*/*.dubcache")):
            if d.is_dir():
                out.append(str(d.relative_to(root)))
    work_root = root / "work"
    if work_root.is_dir():
        for d in sorted(work_root.iterdir()):
            if d.is_dir():
                out.append(str(d.relative_to(root)))
    return out


def write_batch_state(path: Path, folder, options: dict,
                      completed: list[str], failures: list[str], total: int) -> None:
    import time
    write_json_atomic(Path(path), {
        "version": STATE_VERSION,
        "folder": str(Path(folder)),
        "updated_at": round(time.time(), 3),
        "total": total,
        "done": list(completed),
        "failed": list(failures),
        "options": dict(options),
        "temp_files": workspace_temp_files(folder),
    })


def input_fingerprint(path) -> dict | None:
    """Source identity a per-file checkpoint is validated against."""
    try:
        st = Path(path).stat()
    except OSError:
        return None
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def _json_safe(value):
    """Recursively convert tuples (phrase spans, slots) to JSON lists."""
    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    return value


def write_file_checkpoint(folder, source, *, stage: str, options: dict,
                          input_path, artifacts: dict) -> Path:
    """Atomically record that `stage` finished for `source`.

    `artifacts` maps artifact names to paths relative to the work dir
    (e.g. {"audio": "audio.wav", "asr": "asr.json"})."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}")
    payload = {
        "version": CHECKPOINT_VERSION,
        "key": file_key(source),
        "source": Path(source).name,
        "input": input_fingerprint(input_path),
        "options": dict(options),
        "stage": stage,
        "artifacts": dict(artifacts),
    }
    path = file_checkpoint_path(folder, source)
    write_json_atomic(path, payload)
    return path


def _artifact_ok(work: Path, name: str, artifacts: dict) -> bool:
    rel = artifacts.get(name)
    return bool(rel) and (work / rel).is_file()


def load_file_checkpoint(folder, source, *, input_path, options: dict) -> dict | None:
    """The resumable per-file checkpoint, or None when there is none usable.

    A checkpoint counts only when its version, source, input identity and
    run options all match, and the artifacts of its stage are still on
    disk (for `synthesis`, every unit WAV named by synthesis.json too)."""
    data = read_json(file_checkpoint_path(folder, source))
    if not data or data.get("version") != CHECKPOINT_VERSION:
        return None
    if data.get("key") != file_key(source) or data.get("source") != Path(source).name:
        return None
    if data.get("input") != input_fingerprint(input_path):
        return None
    if data.get("options") != dict(options):
        return None
    stage = data.get("stage")
    if stage not in STAGES:
        return None
    artifacts = data.get("artifacts") or {}
    work = work_dir(folder, source)
    # Cumulative: every stage depends on all earlier artifacts, so a later
    # stage's checkpoint is only usable when the whole chain is still there.
    required = ["audio"]
    if stage in ("asr", "translation", "synthesis"):
        required.append("asr")
    if stage in ("translation", "synthesis"):
        required.append("translation")
    if stage != "separated":  # "separated" is a boolean flag, not an artifact file
        required.append(stage)
    if not all(_artifact_ok(work, name, artifacts) for name in required):
        return None
    if artifacts.get("separated") and not (_artifact_ok(work, "vocals", artifacts)
                                           and _artifact_ok(work, "background", artifacts)):
        return None
    if stage == "synthesis":
        synth = read_json(work / artifacts["synthesis"])
        if not synth or not synth.get("unit_wavs"):
            return None
        if not all((work / name).is_file() for name in synth["unit_wavs"]):
            return None
    return data


def serialize_asr(source_text: str, language: str, items, words, n_repaired: int,
                  units) -> dict:
    return {
        "text": source_text,
        "language": language,
        "items": [{"text": it.text, "start_time": it.start_time,
                   "end_time": it.end_time} for it in items],
        "n_repaired": int(n_repaired),
        "words": [{"text": w.text, "start": w.start, "end": w.end,
                   "boundary": w.boundary, "char_start": w.char_start,
                   "char_end": w.char_end, "index": w.index} for w in words],
        "units": [{"text": u.text, "start": u.start, "end": u.end,
                   "next_start": u.next_start, "first": u.first, "last": u.last}
                  for u in units],
    }


def deserialize_asr(payload: dict) -> dict:
    """Rebuild the run_one locals ASR produced: a duck-typed asr_result
    (step_write_timestamps only reads .text / .language / .time_stamps.items),
    the repaired word list, and the DubUnit list."""
    items = [types.SimpleNamespace(text=it["text"], start_time=it["start_time"],
                                   end_time=it["end_time"]) for it in payload.get("items", [])]
    asr_result = types.SimpleNamespace(
        text=payload.get("text", ""), language=payload.get("language"),
        time_stamps=types.SimpleNamespace(items=items))
    words = [Word(text=w["text"], start=w["start"], end=w["end"],
                  boundary=w.get("boundary", "none"), char_start=w.get("char_start", -1),
                  char_end=w.get("char_end", -1), index=w.get("index", 0))
             for w in payload.get("words", [])]
    units = [DubUnit(text=u["text"], start=u["start"], end=u["end"],
                     next_start=u["next_start"], first=u["first"], last=u["last"])
             for u in payload.get("units", [])]
    return {"asr_result": asr_result, "words": words,
            "n_repaired": int(payload.get("n_repaired", 0)), "units": units}


def serialize_translation(translated, brief: str, translate_info: dict) -> dict:
    return {"translated": list(translated), "brief": brief,
            "translate_info": _json_safe(translate_info)}


def serialize_synthesis(translated, chunk_audios, kept_idx, unit_meta,
                        unit_speakers, unit_wav_names) -> dict:
    """Synthesis-stage payload; the caller writes `chunk_audios` to the
    `unit_wav_names` files first, then records this payload."""
    return {
        "translated": list(translated),
        "kept_idx": list(kept_idx),
        "unit_speakers": list(unit_speakers) if unit_speakers else None,
        "unit_wavs": list(unit_wav_names),
        "unit_meta": _json_safe([m or {} for m in unit_meta]),
        "srs": [int(sr) for _wav, sr in chunk_audios],
    }


def deserialize_synthesis(payload: dict, work) -> dict:
    """Rebuild (translated, chunk_audios, kept_idx, unit_meta, unit_speakers)
    from a synthesis checkpoint, reading the per-unit WAVs back."""
    import soundfile as sf
    work = Path(work)
    chunk_audios = []
    for name, sr in zip(payload["unit_wavs"], payload["srs"]):
        wav, read_sr = sf.read(str(work / name), dtype="float32", always_2d=False)
        chunk_audios.append((wav, int(sr or read_sr)))
    return {"translated": list(payload["translated"]),
            "chunk_audios": chunk_audios,
            "kept_idx": list(payload["kept_idx"]),
            "unit_meta": payload.get("unit_meta") or [],
            "unit_speakers": payload.get("unit_speakers")}

"""Per-folder workspace for batch (`--folder`) runs.

A picked folder keeps only its sources and the finished `.translated.mkv`
outputs at its top level. Everything else a batch produces lives in one
hidden subfolder, `<folder>/.translate/`:

    .translate/
      checkpoint.json          batch checkpoint: completed files + in-flight file
      state.json               persistent progress: done / failed / temp files
      work/<name>/             per-file temp dir (audio, stems, diarize, ...),
                               plus checkpoint.json and the stage payloads
                               (asr.json, translation.json, synthesis.json)
      files/<name>/            per-file durable artifacts: sidecars
                               (*.timestamps.json, *.translated.json, *.srt,
                               *.quality.json, *.stage-timings.json, *.dub.wav)
                               and <stem>.translated.dubcache/

The per-file checkpoints are what make a stopped batch resumable *inside*
a file, not just between files: each completed stage (extract+separate,
ASR, translation, synthesis) is recorded atomically once its artifacts are
on disk, so a restart re-enters `run_one` at the next stage instead of
redoing ASR / Demucs / translation / TTS. A checkpoint is only trusted
when the source file's identity (size, mtime, inode, device) and the run
options match the ones recorded in it, and when every artifact it names
still exists and its payload is well-formed.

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
    """Workspace subfolder name for a source file (its full file name).

    The full name, not the stem: `a.mp4` and `a.mkv` must not share work
    or files directories and overwrite each other's checkpoints."""
    return Path(source).name


def work_dir(folder, source) -> Path:
    """Per-file temp directory inside the workspace."""
    return workspace_dir(folder) / "work" / file_key(source)


def files_dir(folder, source) -> Path:
    """Per-file durable-artifacts directory inside the workspace."""
    return workspace_dir(folder) / "files" / file_key(source)


def file_checkpoint_path(folder, source) -> Path:
    return work_dir(folder, source) / "checkpoint.json"


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def write_json_atomic(path: Path, payload: dict) -> None:
    """Write JSON via a unique sibling tmp file + rename, fsynced before
    and after the rename, so a kill mid-write never leaves a half-written
    checkpoint behind and concurrent writers cannot interleave on a
    shared tmp name."""
    import tempfile
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp",
                                    dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False, indent=1))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
        _fsync_dir(path.parent)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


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
    # inode/device catch same-size, mtime-preserved replacements
    # (cp --preserve, touch -r, restored backups) that size+mtime alone miss.
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns,
            "ino": st.st_ino, "dev": st.st_dev}


def _json_safe(value):
    """Recursively convert tuples (phrase spans, slots) to JSON lists,
    plus sets, Paths and NumPy scalars, so payload writes never fail on
    a value json.dumps cannot encode."""
    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, (list, set, frozenset)):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item") and not isinstance(value, (str, bytes, bytearray)):
        try:
            return value.item()
        except Exception:  # noqa: BLE001
            return value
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


def _safe_work_path(work: Path, rel) -> Path | None:
    """`work / rel` when rel is a relative string staying inside `work`."""
    if not isinstance(rel, str) or not rel or Path(rel).is_absolute():
        return None
    candidate = (work / rel).resolve()
    if candidate != work.resolve() and work.resolve() not in candidate.parents:
        return None
    return candidate


def _artifact_ok(work: Path, name: str, artifacts: dict) -> bool:
    candidate = _safe_work_path(work, artifacts.get(name))
    return candidate is not None and candidate.is_file()


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _valid_asr_payload(data) -> bool:
    if not isinstance(data, dict) or not isinstance(data.get("text"), str):
        return False
    if not isinstance(data.get("items"), list) or not isinstance(data.get("words"), list) \
            or not isinstance(data.get("units"), list):
        return False
    for it in data["items"]:
        if not isinstance(it, dict) or not isinstance(it.get("text"), str) \
                or not _is_num(it.get("start_time")) or not _is_num(it.get("end_time")):
            return False
    for u in data["units"]:
        if not isinstance(u, dict) or not isinstance(u.get("text"), str) \
                or not all(_is_num(u.get(k)) for k in ("start", "end", "next_start")) \
                or not all(isinstance(u.get(k), int) and not isinstance(u.get(k), bool)
                           for k in ("first", "last")):
            return False
    return True


def _valid_translation_payload(data) -> bool:
    return (isinstance(data, dict)
            and isinstance(data.get("translated"), list)
            and all(isinstance(t, str) for t in data["translated"])
            and isinstance(data.get("brief"), str)
            and isinstance(data.get("translate_info"), dict))


def _valid_synthesis_payload(data, work: Path) -> bool:
    if not isinstance(data, dict):
        return False
    translated, kept, wavs, meta, srs = (data.get("translated"), data.get("kept_idx"),
                                         data.get("unit_wavs"), data.get("unit_meta"),
                                         data.get("srs"))
    if not all(isinstance(v, list) for v in (translated, kept, wavs, meta, srs)):
        return False
    if not (len(translated) == len(kept) == len(wavs) == len(meta) == len(srs)):
        return False
    if not all(isinstance(t, str) for t in translated) \
            or not all(isinstance(m, dict) for m in meta) \
            or not all(_is_num(s) for s in srs):
        return False
    if not all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in kept) \
            or kept != sorted(set(kept)):
        return False
    for name in wavs:
        candidate = _safe_work_path(work, name)
        if candidate is None or not candidate.is_file():
            return False
    return True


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
    artifacts = data.get("artifacts")
    if not isinstance(artifacts, dict):
        return None
    if any(not isinstance(v, (str, bool)) for v in artifacts.values()):
        return None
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
    # A payload that is corrupt or inconsistent must not poison every retry:
    # treat it as no checkpoint so the stage simply re-runs.
    if stage in ("asr", "translation", "synthesis"):
        asr = read_json(_safe_work_path(work, artifacts["asr"]))
        if not _valid_asr_payload(asr):
            return None
    if stage in ("translation", "synthesis"):
        if not _valid_translation_payload(
                read_json(_safe_work_path(work, artifacts["translation"]))):
            return None
    if stage == "synthesis":
        if not _valid_synthesis_payload(
                read_json(_safe_work_path(work, artifacts["synthesis"])), work):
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
    if not isinstance(payload, dict) or not _valid_asr_payload(payload):
        raise ValueError("malformed ASR checkpoint payload")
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
    if not _valid_synthesis_payload(payload, work):
        raise ValueError("malformed synthesis checkpoint payload")
    chunk_audios = []
    for name, sr in zip(payload["unit_wavs"], payload["srs"]):
        wav, read_sr = sf.read(str(work / name), dtype="float32", always_2d=False)
        chunk_audios.append((wav, int(sr or read_sr)))
    return {"translated": list(payload["translated"]),
            "chunk_audios": chunk_audios,
            "kept_idx": list(payload["kept_idx"]),
            "unit_meta": payload.get("unit_meta") or [],
            "unit_speakers": payload.get("unit_speakers")}

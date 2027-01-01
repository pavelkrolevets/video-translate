#!/usr/bin/env python3
"""Simple Flask web UI for the Qwen3 voice-translation pipeline.

Usage:
    .venv/bin/python app.py

Then open http://127.0.0.1:5000/ in a browser.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

from flask import Flask, render_template, request, jsonify, send_file, abort

from vtlib.util import model_dir_missing_files

PROJECT_ROOT = Path(__file__).resolve().parent
VENV_PYTHON = PROJECT_ROOT / ".venv" / "bin" / "python"
PIPELINE = PROJECT_ROOT / "pipeline.py"

# Allow up to 2GB uploads (videos can be large).
MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024

# Job registry: job_id -> dict(status, log, created_at, input_path, output_path,
#                              timestamps_path, error, argv)
JOBS: dict[str, dict] = {}
_JOB_LOCK = threading.Lock()

# Only one translation pipeline may use the GPU at a time; extra jobs wait on
# this semaphore (their status stays "queued" until they actually start).
_PIPELINE_SEMAPHORE = threading.Semaphore(1)

# Finished jobs older than this are pruned from the registries and their temp
# directories (uploaded input + output video) are deleted. Override with the
# QWEN3_UI_JOB_TTL environment variable (seconds).
JOB_TTL_SECONDS = float(os.environ.get("QWEN3_UI_JOB_TTL", 24 * 3600))

# Media extensions accepted for upload (the pipeline extracts audio via ffmpeg).
ALLOWED_UPLOAD_EXTENSIONS = {
    ".mkv", ".mp4", ".mov", ".avi", ".webm", ".ts", ".mts", ".m2ts", ".wmv", ".flv",
    ".m4a", ".mka", ".wav", ".mp3", ".flac", ".ogg", ".oga", ".opus", ".wma", ".aac",
    ".mpg", ".mpeg", ".3gp",
}

# Model registry: local dir name -> (repo id, required file)
MODELS = {
    "Hy-MT3-1.8B": ("tencent/Hy-MT3-1.8B", "model.safetensors"),
    "Qwen3-ASR-1.7B": ("Qwen/Qwen3-ASR-1.7B", "model.safetensors.index.json"),
    "Qwen3-TTS-12Hz-1.7B-CustomVoice": ("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "model.safetensors"),
    "Qwen3-TTS-12Hz-1.7B-Base": ("Qwen/Qwen3-TTS-12Hz-1.7B-Base", "model.safetensors"),
    "Qwen3-ForcedAligner-0.6B": ("Qwen/Qwen3-ForcedAligner-0.6B", "model.safetensors"),
}

# Default translation model (must exist in the MODELS registry or models/ dir).
DEFAULT_TRANSLATE_MODEL = "Hy-MT3-7B"


def _model_dir_complete(d: Path) -> bool:
    """Return True if a model directory looks like a complete download.

    Completeness is config + full weights + a usable tokenizer, via
    vtlib.util.model_dir_missing_files - weights alone must not report a
    snapshot as complete when its tokenizer files are still downloading
    (that state crashed the pipeline inside AutoTokenizer).
    """
    return not model_dir_missing_files(d)


def models_present() -> bool:
    """Return True if every registered model directory is a complete download."""
    models_dir = PROJECT_ROOT / "models"
    return all(_model_dir_complete(models_dir / name) for name in MODELS)


def _model_dir_partial(d: Path) -> bool:
    """Return True if a model directory holds a partial (incomplete) download.

    Any file on disk - including snapshot_download's ``.incomplete`` partials -
    but not a complete model set. This distinguishes "never started" (no dir or
    empty) from "interrupted mid-download", which a re-run resumes from where
    it stopped instead of starting over.
    """
    if not d.is_dir() or _model_dir_complete(d):
        return False
    try:
        for _root, _dirs, files in os.walk(d):
            if files:
                return True
    except OSError:
        return False
    return False


def list_translation_models() -> list[str]:
    """List subdirectories under models/ that look like a causal-LM translation model.

    A model directory is considered translation-capable if it has a config.json
    whose architectures include a *ForCausalLM class (text-generation model),
    and is NOT one of the ASR/TTS models used by other pipeline stages.
    """
    models_dir = PROJECT_ROOT / "models"
    if not models_dir.is_dir():
        return []
    # Model types that are not translation models (used by other pipeline stages).
    non_translation = {"qwen3_asr", "qwen3_tts"}
    out: list[str] = []
    for d in sorted(models_dir.iterdir()):
        if not d.is_dir():
            continue
        cfg_path = d / "config.json"
        if not cfg_path.exists():
            continue
        try:
            with open(cfg_path, encoding="utf-8") as f:
                cfg = json.load(f)
            model_type = (cfg.get("model_type") or "").lower()
            if model_type in non_translation:
                continue
            architectures = cfg.get("architectures") or []
            if not any("ForCausalLM" in str(a) for a in architectures):
                continue
        except (json.JSONDecodeError, OSError):
            continue
        out.append(d.name)
    return out


# Known translation models that can be downloaded from HuggingFace.
# Each entry: local dir name -> (repo id, required file, human-readable label)
AVAILABLE_TRANSLATION_MODELS = {
    "Qwen3-14B": ("Qwen/Qwen3-14B", "model.safetensors.index.json", "Qwen3-14B"),
    "TowerInstruct-7B": ("Unbabel/TowerInstruct-7B-v0.2", "model.safetensors.index.json", "TowerInstruct-7B"),
    # HunYuanDenseV1ForCausalLM (transformers >= 4.57.1, already pinned):
    # a plain causal-LM, so the standard AutoModelForCausalLM load applies.
    "Hy-MT3-7B": ("tencent/Hy-MT3-7B", "model.safetensors.index.json", "Hy-MT3-7B (default)"),
    "Hy-MT3-1.8B": ("tencent/Hy-MT3-1.8B", "model.safetensors", "Hy-MT3-1.8B"),
}


def _all_models() -> dict[str, tuple[str, str]]:
    """Map local dir name -> (repo id, required file) for every downloadable model.

    Merges the pipeline model registry and the translation model registry so
    that any model listed in either can be requested for download.
    """
    out: dict[str, tuple[str, str]] = {}
    for name, (repo, required) in MODELS.items():
        out[name] = (repo, required)
    for name, (repo, required, _label) in AVAILABLE_TRANSLATION_MODELS.items():
        out[name] = (repo, required)
    return out


# Download job registry: job_id -> dict(status, log, created_at, error, models, repo_map)
DOWNLOAD_JOBS: dict[str, dict] = {}
_DOWNLOAD_LOCK = threading.Lock()

# Models with a download job currently in flight: local dir name -> job_id.
# Tracked separately from DOWNLOAD_JOBS so the UI can label a model as
# "downloading" even before/while its job is running.
_ACTIVE_DOWNLOADS: dict[str, str] = {}


def _model_download_state(name: str) -> dict:
    """Return {'downloading': bool, 'percent': int} for a model, from its active job.

    Percent is derived from on-disk bytes vs. the repo's total size.
    """
    state = {"downloading": False, "paused": False, "percent": 0}
    with _DOWNLOAD_LOCK:
        job_id = _ACTIVE_DOWNLOADS.get(name)
        job = DOWNLOAD_JOBS.get(job_id) if job_id else None
        if not job or job.get("status") not in ("queued", "running", "paused"):
            return state
    state["downloading"] = True
    state["paused"] = job.get("status") == "paused"
    try:
        # Prefer the totals pre-computed when the job started (no network on poll);
        # fall back to the cached lookup for jobs that predate this or are queued.
        repo_map = job.get("repo_map") or {}
        repo = repo_map.get(name)
        total = (job.get("repo_totals") or {}).get(name, 0)
        if not total and repo:
            total = _remote_repo_size(repo)
        local_dir = PROJECT_ROOT / "models" / name
        downloaded = _model_dir_bytes(local_dir) if local_dir.is_dir() else 0
        if total > 0:
            state["percent"] = min(100, round(downloaded * 100 / total))
    except Exception:  # noqa: BLE001
        pass
    return state


def get_available_translation_models() -> list[dict]:
    """Return a list of available translation models with their download status.

    Each entry is a dict with: name, label, downloaded, repo_id, local_dir,
    plus a 'status' string ('downloaded', 'downloading' or 'available').
    """
    models_dir = PROJECT_ROOT / "models"
    out = []
    for local_name, (repo_id, _required, label) in AVAILABLE_TRANSLATION_MODELS.items():
        local_dir = models_dir / local_name
        downloaded = _model_dir_complete(local_dir)
        dl = _model_download_state(local_name)
        partial = not downloaded and _model_dir_partial(local_dir)
        percent = dl["percent"]
        if downloaded:
            status = "downloaded"
        elif dl["downloading"]:
            status = "paused" if dl.get("paused") else "downloading"
        elif partial:
            status = "partial"
            # No active job: report the static progress of the partial files
            # (including .incomplete partials) so the UI can offer a resume.
            total = _remote_repo_size(repo_id)
            if total > 0:
                percent = min(100, round(_model_dir_bytes(local_dir, include_incomplete=True)
                                         * 100 / total))
        else:
            status = "available"
        out.append({
            "name": local_name,
            "label": label,
            "repo_id": repo_id,
            "local_dir": str(local_dir.relative_to(PROJECT_ROOT)) if local_dir.exists() else None,
            "downloaded": downloaded,
            "downloading": dl["downloading"],
            "paused": bool(dl.get("paused")),
            "partial": partial,
            "percent": percent,
            "status": status,
        })
    return out


# Cache of repo_id -> total bytes, queried from the HuggingFace API.
_REMOTE_SIZE_CACHE: dict[str, int] = {}
_REMOTE_SIZE_LOCK = threading.Lock()


def _model_dir_bytes(d: Path, include_incomplete: bool = False) -> int:
    """Total on-disk size of a model directory (bytes).

    By default ``.incomplete`` partial files are ignored; pass
    ``include_incomplete=True`` to count them, for progress reporting of an
    interrupted download (snapshot_download resumes from those bytes).
    """
    total = 0
    try:
        for root, _dirs, files in os.walk(d):
            if ".cache" in root:
                continue
            for fn in files:
                if not include_incomplete and (fn.endswith(".incomplete") or ".incomplete." in fn):
                    continue
                try:
                    total += (Path(root) / fn).stat().st_size
                except OSError:
                    continue
    except OSError:
        pass
    return total


def _remote_repo_size(repo_id: str) -> int:
    """Query the HuggingFace API for the total size of a repo (bytes), cached."""
    with _REMOTE_SIZE_LOCK:
        if repo_id in _REMOTE_SIZE_CACHE:
            return _REMOTE_SIZE_CACHE[repo_id]
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(repo_id, files_metadata=True)
        total = sum((getattr(s, "size", 0) or 0) for s in (info.siblings or []))
    except Exception:
        total = 0
    with _REMOTE_SIZE_LOCK:
        _REMOTE_SIZE_CACHE[repo_id] = total
    return total


def _demucs_cache_dir() -> Path:
    """Return the directory where Demucs (torch.hub) caches downloaded weights."""
    try:
        import torch
        return Path(torch.hub.get_dir()) / "checkpoints"
    except Exception:
        return Path.home() / ".cache" / "torch" / "hub" / "checkpoints"


def _demucs_remote_dir() -> Path | None:
    """Return the demucs package's remote/ directory (yaml + files.txt), or None."""
    try:
        import demucs
        remote = Path(demucs.__file__).parent / "remote"
        return remote if remote.is_dir() else None
    except Exception:
        return None


def _demucs_model_files(model: str) -> list[str]:
    """Resolve a demucs model name to the weight filenames it needs.

    Reads the model's yaml (which lists member signatures) and maps each
    signature to its weight file via the package's files.txt index.
    """
    remote = _demucs_remote_dir()
    if remote is None:
        return []
    yaml_path = remote / f"{model}.yaml"
    if not yaml_path.exists():
        return []
    try:
        import yaml
        with open(yaml_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        sigs = (cfg.get("models") or [])
    except Exception:
        return []

    # files.txt lists one weight filename per line (with '#' comments and
    # 'root:' lines). Each filename is "<sig>-<hash>.th", where <sig> is the
    # model signature (the part before the first '-').
    sig_to_file: dict[str, str] = {}
    files_txt = remote / "files.txt"
    if files_txt.exists():
        try:
            for line in files_txt.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or line.startswith("root:"):
                    continue
                sig = line.split("-", 1)[0]
                sig_to_file[sig] = line
        except Exception:
            pass

    out: list[str] = []
    for sig in sigs:
        found = sig_to_file.get(sig)
        if found:
            out.append(found)
        else:
            # Fallback: assume <sig>.th exists (some older demucs versions).
            out.append(sig + ".th")
    return out


def demucs_model_status(model: str) -> dict:
    """Return {'downloaded': bool, 'path': str | None} for a demucs model."""
    files = _demucs_model_files(model)
    if not files:
        return {"downloaded": False, "path": None, "error": f"unknown model '{model}'"}
    cache = _demucs_cache_dir()
    missing = [f for f in files if not (cache / f).exists()]
    if missing:
        return {"downloaded": False, "path": str(cache), "missing": missing}
    return {"downloaded": True, "path": str(cache)}


def _hf_hub_cache_dir() -> Path:
    """Return the HuggingFace hub cache directory (where HF-hosted diarization models live)."""
    try:
        from huggingface_hub import constants
        cache = getattr(constants, "HF_HUB_CACHE", None)
        if cache:
            return Path(cache)
    except Exception:
        pass
    return Path.home() / ".cache" / "huggingface" / "hub"


def _audio_model_downloaded_bytes(kind: str, name: str) -> int:
    """Sum the on-disk size of an audio model's downloaded files.

    For demucs: the model's weight files in the torch hub cache (including
    any in-flight .part files, which grow as the download progresses).
    For diarization: all files in the model's HF cache snapshot directory.
    """
    total = 0
    if kind == "demucs":
        cache = _demucs_cache_dir()
        for fname in _demucs_model_files(name):
            stem = fname.rsplit(".", 1)[0] if "." in fname else fname
            for suffix in (".th", ".part"):
                f = cache / (stem + suffix)
                if f.is_file():
                    try:
                        total += f.stat().st_size
                    except OSError:
                        pass
    elif kind == "diarization":
        if "/" in name:
            org, repo = name.split("/", 1)
            repo_dir = _hf_hub_cache_dir() / f"models--{org}--{repo}"
            if repo_dir.is_dir():
                for f in repo_dir.rglob("*"):
                    if f.is_file() and ".incomplete" not in f.name and ".lock" not in f.name:
                        try:
                            total += f.stat().st_size
                        except OSError:
                            pass
    return total


def _audio_model_total_bytes(kind: str, name: str) -> int:
    """Return the expected total size (bytes) of an audio model's files.

    For demucs: open each weight URL with a GET request, read the
    Content-Length header, and close the connection without downloading
    the body (same mechanism urlretrieve uses internally).
    For diarization: the HF API's file metadata.
    """
    total = 0
    if kind == "demucs":
        import urllib.request
        for _filename, url in _demucs_model_urls(name):
            try:
                req = urllib.request.Request(url)
                with urllib.request.urlopen(req, timeout=10) as resp:
                    length = resp.headers.get("Content-Length")
                    if length:
                        total += int(length)
                    resp.close()
            except Exception:
                pass
    elif kind == "diarization":
        try:
            from huggingface_hub import HfApi
            info = HfApi().model_info(name, files_metadata=True)
            total = sum((getattr(s, "size", 0) or 0) for s in (info.siblings or []))
        except Exception:
            pass
    return total


def diarize_model_status(model: str) -> dict:
    """Return {'downloaded': bool, ...} for a diarization model.

    Checks the HuggingFace hub cache for the model snapshot without
    triggering a download (no network calls, no auth prompts).
    """
    if "/" not in model:
        return {"downloaded": False, "error": f"invalid model id '{model}'"}
    org, name = model.split("/", 1)
    # HF cache layout: models--<org>--<name>/snapshots/<ref>/...
    repo_dir = _hf_hub_cache_dir() / f"models--{org}--{name}"
    if not repo_dir.exists():
        return {"downloaded": False, "error": "not downloaded"}
    snapshots = repo_dir / "snapshots"
    if not snapshots.is_dir():
        return {"downloaded": False, "error": "no snapshots"}
    # A model counts as downloaded if at least one snapshot contains
    # pytorch weights (the pipeline needs config + weight files).
    for snap in snapshots.iterdir():
        if not snap.is_dir():
            continue
        for f in snap.rglob("*"):
            if f.is_file() and f.suffix in (".bin", ".pt", ".ckpt", ".safetensors"):
                return {"downloaded": True, "path": str(repo_dir)}
    return {"downloaded": False, "error": "no weights found"}


# --- HuggingFace access checks (for gated repos) ---------------------------------


def _hf_login_status() -> dict:
    """Return the current HuggingFace login status."""
    try:
        from huggingface_hub import whoami

        ident = whoami()
        name = ""
        if isinstance(ident, dict):
            name = (ident.get("name") or "").strip()
        return {"logged_in": bool(name), "username": name or None}
    except Exception:  # noqa: BLE001
        return {"logged_in": False, "username": None}


def _hf_repo_access(repo_id: str) -> dict:
    """Check whether the current HF user can access a (possibly gated) repo.

    Uses a lightweight HEAD request on a small file so no weights are
    downloaded. Returns {'accessible': bool, 'gated': bool, 'error': str|None}.
    """
    result = {"accessible": False, "gated": False, "error": None}

    # Resolve the token the same way huggingface_hub does.
    try:
        from huggingface_hub import get_token

        token = get_token()
    except Exception:  # noqa: BLE001
        token = None

    # Pick a small, likely-present file to probe access with (prefer config/
    # readme over weights so the check is fast and doesn't pull large files).
    probe = None
    try:
        from huggingface_hub import HfApi

        files = HfApi().list_repo_files(repo_id)
        for suffix in (".yaml", ".yml", ".md", ".txt", ".json"):
            for f in files:
                if f.endswith(suffix) and "/" not in f:
                    probe = f
                    break
            if probe:
                break
        if not probe and files:
            probe = files[0]
    except Exception as exc:  # noqa: BLE001
        result["error"] = str(exc)
        return result

    if not probe:
        result["error"] = "repository has no files"
        return result

    url = f"https://huggingface.co/{repo_id}/resolve/main/{probe}"
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        import requests

        r = requests.head(url, headers=headers, allow_redirects=True, timeout=10)
        if r.status_code == 403:
            result["gated"] = True
            result["error"] = "access denied (gated repository)"
        elif r.status_code in (200, 302):
            result["accessible"] = True
        else:
            result["error"] = f"HTTP {r.status_code}"
    except Exception as exc:  # noqa: BLE001
        result["error"] = str(exc)

    return result


# --- audio model downloads (Demucs + diarization) ---------------------------------

AUDIO_DOWNLOAD_JOBS: dict[str, dict] = {}
_AUDIO_LOCK = threading.Lock()


def _demucs_model_urls(model: str) -> list[tuple[str, str]]:
    """Resolve a demucs model name to a list of (filename, url) weight files.

    Reads the model's yaml (member signatures) and the package's files.txt
    index (signature -> filename), then builds the full download URL from
    the package's ROOT_URL.
    """
    remote = _demucs_remote_dir()
    if remote is None:
        return []
    try:
        from demucs.pretrained import ROOT_URL
    except Exception:
        ROOT_URL = "https://dl.fbaipublicfiles.com/demucs/"

    yaml_path = remote / f"{model}.yaml"
    if not yaml_path.exists():
        return []
    try:
        import yaml
        with open(yaml_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        sigs = (cfg.get("models") or [])
    except Exception:
        return []

    # files.txt maps signatures to filenames, with 'root:' lines setting the
    # path prefix. Build sig -> (root, filename).
    sig_to_file: dict[str, tuple[str, str]] = {}
    files_txt = remote / "files.txt"
    if files_txt.exists():
        try:
            root = ""
            for line in files_txt.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("root:"):
                    root = line.split(":", 1)[1].strip()
                    continue
                sig = line.split("-", 1)[0]
                sig_to_file[sig] = (root, line)
        except Exception:
            pass

    out: list[tuple[str, str]] = []
    for sig in sigs:
        found = sig_to_file.get(sig)
        if found is None:
            # Fallback: assume <sig>.th under the default root.
            found = ("", sig + ".th")
        root, filename = found
        out.append((filename, ROOT_URL + root + filename))
    return out


def _audio_download_error(name: str, exc: Exception) -> str:
    """Turn a download exception into an actionable message (esp. gated repos)."""
    msg = str(exc)
    low = msg.lower()
    if "403" in msg or "gated" in low or "restricted" in low or "authorized" in low:
        return (
            f"You do not have access to '{name}'.\n"
            f"This is a gated repository on HuggingFace.\n"
            f"To download it:\n"
            f"  1. Request access: https://huggingface.co/{name}\n"
            f"  2. Log in to HuggingFace and accept the model terms.\n"
            f"Original error: {msg}"
        )
    return f"failed to download {name}: {msg}"


def _run_audio_download(job_id: str, kind: str, name: str) -> None:
    """Download an audio model (demucs or diarization) in the background."""
    def _log(msg: str) -> None:
        with _AUDIO_LOCK:
            if job_id in AUDIO_DOWNLOAD_JOBS:
                AUDIO_DOWNLOAD_JOBS[job_id]["log"].append(msg)
                AUDIO_DOWNLOAD_JOBS[job_id]["last_line"] = msg

    try:
        with _AUDIO_LOCK:
            AUDIO_DOWNLOAD_JOBS[job_id]["status"] = "running"

        if kind == "demucs":
            _log(f"[download] demucs model '{name}'")
            urls = _demucs_model_urls(name)
            if not urls:
                raise RuntimeError(f"unknown demucs model '{name}'")
            cache = _demucs_cache_dir()
            cache.mkdir(parents=True, exist_ok=True)
            for filename, url in urls:
                target = cache / filename
                if target.exists() and target.stat().st_size > 0:
                    _log(f"[skip] {filename} already present")
                    continue
                _log(f"[download] {filename}")
                try:
                    import urllib.request
                    temp = target.with_suffix(".part")
                    urllib.request.urlretrieve(url, str(temp))
                    temp.replace(target)
                    _log(f"[done] {filename}")
                except Exception as exc:  # noqa: BLE001
                    if temp.exists():
                        temp.unlink(missing_ok=True)
                    raise RuntimeError(f"failed to download {filename}: {exc}")

        elif kind == "diarization":
            _log(f"[download] diarization model '{name}'")
            try:
                # Download via the diarizen sub-environment (it has its own
                # pinned huggingface-hub compatible with the DiariZen stack).
                diarizen_py = PROJECT_ROOT / ".venv-diarizen" / "bin" / "python"
                if not diarizen_py.exists():
                    raise RuntimeError(
                        "DiariZen sub-environment not found. "
                        "Run ./install_dependencies.sh first."
                    )
                download_script = (
                    "from huggingface_hub import snapshot_download; "
                    f"snapshot_download({name!r})"
                )
                result = subprocess.run(
                    [str(diarizen_py), "-c", download_script],
                    capture_output=True, text=True, timeout=600,
                )
                if result.returncode != 0:
                    raise RuntimeError(result.stderr.strip() or "download failed")
                _log(f"[done] {name}")
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(_audio_download_error(name, exc))

        else:
            raise RuntimeError(f"unknown model kind '{kind}'")

        with _AUDIO_LOCK:
            AUDIO_DOWNLOAD_JOBS[job_id]["status"] = "done"
            AUDIO_DOWNLOAD_JOBS[job_id]["result"] = {"kind": kind, "name": name}
    except Exception as exc:  # noqa: BLE001
        with _AUDIO_LOCK:
            AUDIO_DOWNLOAD_JOBS[job_id]["status"] = "error"
            AUDIO_DOWNLOAD_JOBS[job_id]["error"] = str(exc)
        _log(f"[error] {exc}")


def _job_progress(job_id: str) -> dict:
    """Return progress info for a download job: bytes downloaded/total and percent."""
    try:
        with _DOWNLOAD_LOCK:
            job = DOWNLOAD_JOBS.get(job_id)
            if not job:
                return {}
            names = job.get("models") or []
            repo_map = job.get("repo_map") or {}
            repo_totals = job.get("repo_totals") or {}
        downloaded = 0
        for name in names:
            local_dir = PROJECT_ROOT / "models" / name
            if local_dir.is_dir():
                downloaded += _model_dir_bytes(local_dir)
        total = 0
        for name in names:
            # Prefer the totals pre-computed at job start (no network on poll).
            if repo_totals.get(name):
                total += repo_totals[name]
            else:
                repo = repo_map.get(name)
                if repo:
                    total += _remote_repo_size(repo)
        percent = 0
        if total > 0:
            percent = min(100, round((downloaded / total) * 100))
        return {
            "downloaded": downloaded,
            "total": total,
            "percent": percent,
        }
    except Exception:
        return {}


class _DownloadCancelled(Exception):
    """Raised inside _run_download when a cancel was requested for the job."""


def _signal_download_proc(proc, sig) -> bool:
    """Send `sig` to a download subprocess's whole process group.

    Returns False when the process has already exited. The subprocess is
    spawned in its own session (start_new_session), so signalling the group
    also reaches any children.
    """
    try:
        if proc.poll() is not None:
            return False
        if os.name == "posix":
            os.killpg(os.getpgid(proc.pid), sig)
        else:
            proc.send_signal(sig)
        return True
    except (ProcessLookupError, PermissionError, OSError):
        return False


def _cancel_requested(job_id: str) -> bool:
    with _DOWNLOAD_LOCK:
        job = DOWNLOAD_JOBS.get(job_id)
        return bool(job and job.get("cancel_requested"))


def _download_one(job_id: str, local_name: str, repo_id: str, target: Path) -> None:
    """Download one model in a subprocess, so the UI can pause/cancel it.

    snapshot_download runs in VENV_PYTHON (its own process group); pausing is
    SIGSTOP on the group, resuming SIGCONT, cancelling SIGTERM (see the
    /download-models/{pause,cancel,resume} routes). Partial files left by a
    paused/cancelled download are kept: a re-run resumes them via range
    requests instead of starting over.
    """
    script = ("from huggingface_hub import snapshot_download; "
              f"snapshot_download({repo_id!r}, local_dir={str(target)!r})")
    proc = subprocess.Popen(
        [str(VENV_PYTHON), "-c", script],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        start_new_session=(os.name == "posix"),
    )
    with _DOWNLOAD_LOCK:
        if job_id in DOWNLOAD_JOBS:
            DOWNLOAD_JOBS[job_id]["proc"] = proc
    try:
        out, _ = proc.communicate()
    finally:
        with _DOWNLOAD_LOCK:
            if DOWNLOAD_JOBS.get(job_id, {}).get("proc") is proc:
                DOWNLOAD_JOBS[job_id]["proc"] = None
    if _cancel_requested(job_id):
        raise _DownloadCancelled(local_name)
    if proc.returncode != 0:
        tail = (out or "").strip().splitlines()[-5:]
        raise RuntimeError("download exited with code %s%s" % (
            proc.returncode, ": " + " | ".join(tail) if tail else ""))
    # Verify the download produced a usable model directory.
    if not _model_dir_complete(target):
        raise RuntimeError("download completed but model directory is incomplete")


def _run_download(job_id: str, only: list[str] | None = None) -> None:
    """Download missing models into models/ via snapshot_download.

    If `only` is provided, only those models are downloaded. Otherwise, all
    models in the registry are checked and missing ones are downloaded.
    Each model downloads in its own subprocess (see _download_one) so the
    job can be paused / cancelled / resumed from the UI.
    """
    log_lines: list[str] = []

    def _log(msg: str) -> None:
        log_lines.append(msg)
        with _DOWNLOAD_LOCK:
            DOWNLOAD_JOBS[job_id]["log"] = log_lines[-50:]
            DOWNLOAD_JOBS[job_id]["last_line"] = msg

    all_models = _all_models()
    if only is None:
        # No explicit list: download the full pipeline set (MODELS registry).
        registry = {name: MODELS[name] for name in MODELS}
    else:
        # Explicit list: accept any model known to either registry.
        registry = {name: all_models[name] for name in only if name in all_models}

    # Pre-compute the per-model totals once (outside the lock — this hits the
    # network) so status polling never has to; _remote_repo_size caches anyway.
    repo_totals = {name: _remote_repo_size(repo_id) for name, (repo_id, _r) in registry.items()}

    failures: list[str] = []
    cancelled = False
    try:
        with _DOWNLOAD_LOCK:
            DOWNLOAD_JOBS[job_id]["status"] = "running"
            DOWNLOAD_JOBS[job_id]["models"] = list(registry.keys())
            DOWNLOAD_JOBS[job_id]["repo_map"] = {name: repo for name, (repo, _r) in registry.items()}
            DOWNLOAD_JOBS[job_id]["repo_totals"] = repo_totals
            for name in registry:
                _ACTIVE_DOWNLOADS[name] = job_id

        try:
            for local_name, (repo_id, _required) in registry.items():
                if _cancel_requested(job_id):
                    cancelled = True
                    break
                target = PROJECT_ROOT / "models" / local_name
                # Skip if the model is already fully present.
                if _model_dir_complete(target):
                    _log(f"[skip] {local_name} already present")
                    continue
                if _model_dir_partial(target):
                    total = repo_totals.get(local_name, 0)
                    pct = (min(100, round(_model_dir_bytes(target, include_incomplete=True)
                                          * 100 / total)) if total > 0 else None)
                    _log(f"[resume] {repo_id} -> models/{local_name}"
                         + (f" (partial download, resuming from {pct}%)" if pct is not None
                            else " (partial download, resuming)"))
                else:
                    _log(f"[download] {repo_id} -> models/{local_name}")
                target.mkdir(parents=True, exist_ok=True)
                try:
                    _download_one(job_id, local_name, repo_id, target)
                    _log(f"[done] {local_name}")
                except _DownloadCancelled:
                    cancelled = True
                    break
                except Exception as exc:  # noqa: BLE001
                    _log(f"[error] {local_name}: {exc}")
                    failures.append(local_name)
        finally:
            with _DOWNLOAD_LOCK:
                for name in registry:
                    if _ACTIVE_DOWNLOADS.get(name) == job_id:
                        del _ACTIVE_DOWNLOADS[name]
        if cancelled:
            _log(f"[cancelled] download cancelled by user")
    except Exception as exc:  # noqa: BLE001
        if _cancel_requested(job_id):
            cancelled = True
            _log(f"[cancelled] download cancelled by user")
        else:
            with _DOWNLOAD_LOCK:
                DOWNLOAD_JOBS[job_id]["log"] = log_lines[-50:]
                DOWNLOAD_JOBS[job_id]["status"] = "error"
                DOWNLOAD_JOBS[job_id]["error"] = str(exc)
                for name in registry:
                    if _ACTIVE_DOWNLOADS.get(name) == job_id:
                        del _ACTIVE_DOWNLOADS[name]
            return

    with _DOWNLOAD_LOCK:
        DOWNLOAD_JOBS[job_id]["log"] = log_lines[-50:]
        if cancelled:
            DOWNLOAD_JOBS[job_id]["status"] = "cancelled"
            DOWNLOAD_JOBS[job_id]["error"] = None
        elif failures:
            DOWNLOAD_JOBS[job_id]["status"] = "error"
            DOWNLOAD_JOBS[job_id]["error"] = f"Failed to download: {', '.join(failures)}"
        else:
            DOWNLOAD_JOBS[job_id]["status"] = "done"


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES


def _job_dir(job_id: str) -> Path:
    return Path(tempfile.mkdtemp(prefix=f"qwen3_ui_{job_id}_"))


def _sweep_old_jobs() -> int:
    """Prune finished jobs older than JOB_TTL_SECONDS and delete their temp dirs.

    Returns the number of registry entries removed. Queued/running jobs are
    never touched (their files may still be in use); use /cleanup for those.
    The download/verify registries hold no temp files, so they are only pruned
    to keep memory bounded over long uptimes.
    """
    cutoff = time.time() - JOB_TTL_SECONDS
    removed = 0
    dirs_to_remove: list[Path] = []

    with _JOB_LOCK:
        stale = [jid for jid, job in JOBS.items()
                 if job.get("status") in ("done", "error", "stopped")
                 and job.get("created_at", 0) < cutoff]
        for jid in stale:
            job_dir = JOBS[jid].get("job_dir")
            if job_dir:
                dirs_to_remove.append(Path(job_dir))
            del JOBS[jid]
        removed += len(stale)

    for registry, lock in ((DOWNLOAD_JOBS, _DOWNLOAD_LOCK),
                           (AUDIO_DOWNLOAD_JOBS, _AUDIO_LOCK),
                           (VERIFY_JOBS, _VERIFY_LOCK)):
        with lock:
            stale = [jid for jid, job in registry.items()
                     if job.get("status") in ("done", "error") and job.get("created_at", 0) < cutoff]
            for jid in stale:
                del registry[jid]
            removed += len(stale)

    # Filesystem work happens outside the locks (it can be slow).
    for d in dirs_to_remove:
        shutil.rmtree(d, ignore_errors=True)
    return removed


def _remove_orphan_temp_dirs() -> int:
    """Delete leftover UI/pipeline temp dirs older than JOB_TTL_SECONDS.

    Only run at startup: after a server restart the in-memory registries are
    empty, so directories left behind by crashed runs would otherwise never be
    reclaimed. Directories modified recently belong to a live run and are kept.
    """
    cutoff = time.time() - JOB_TTL_SECONDS
    removed = 0
    temp_root = Path(tempfile.gettempdir())
    for pattern in ("qwen3_ui_*", "qwen3_asr_tss_*", "qwen3_asr_upd_*"):
        for d in temp_root.glob(pattern):
            try:
                if d.is_dir() and d.stat().st_mtime < cutoff:
                    shutil.rmtree(d, ignore_errors=True)
                    removed += 1
            except OSError:
                continue
    return removed


def _start_job_sweeper() -> None:
    """Prune stale jobs at startup, then every 10 minutes (daemon thread)."""

    def _loop():
        while True:
            time.sleep(600)
            try:
                n = _sweep_old_jobs()
                if n:
                    app.logger.info("Swept %d stale job(s) older than %.0fh",
                                    n, JOB_TTL_SECONDS / 3600)
            except Exception:  # noqa: BLE001 - the sweeper must never die
                pass

    threading.Thread(target=_loop, daemon=True, name="job-sweeper").start()


# --- Pipeline progress for the UI progress bar ---------------------------------
#
# The pipeline reports its progress as plain log text; _PipelineProgress turns
# those lines into a coarse percent + a short detail string the UI renders as a
# progress bar. Stage weights reflect the typical wall-clock share of each
# stage; the translation stage gets fine-grained per-window (or per-chunk)
# progress. Parsing is best-effort: unrecognised lines leave the state alone and
# the raw log is always shown alongside the bar.

_PIPELINE_STAGES: dict[int, tuple[str, float]] = {
    1: ("Transcribing", 30.0),          # (label, weight in percent of the run)
    2: ("Translating", 25.0),
    3: ("Synthesizing speech", 35.0),
    4: ("Mixing & muxing", 10.0),
}


def _stage_bases(stages: dict[int, tuple[str, float]]) -> dict[int, float]:
    """Percent at which each stage starts (cumulative weight of the earlier ones)."""
    bases: dict[int, float] = {}
    acc = 0.0
    for s, (_, w) in stages.items():
        bases[s] = acc
        acc += w
    return bases


_STAGE_BASE = _stage_bases(_PIPELINE_STAGES)

_RE_STAGE = re.compile(r"\bStage (\d):")
_RE_WINDOWS_PLAN = re.compile(r"translating \d+ chunk\(s\) in (\d+) context window")
_RE_WINDOW = re.compile(r"\bwindow \[(\d+)/(\d+)\]")
_RE_TRANSLATING_CHUNK = re.compile(r"\[(\d+)/(\d+)\] translating\b")
_RE_REVIEW_CHUNK = re.compile(r"\[(\d+)/(\d+)\] (passes QA|reviewing translation|QA check)")
_RE_SPLIT_UNITS = re.compile(r"Split into (\d+) dubbing unit")
_RE_QA_ROUND = re.compile(r"\bQA round (\d+)/(\d+)")
_RE_TTS_CHUNK = re.compile(r"\[(\d+)/(\d+)\] synthesizing\b")
_RE_QA_CHUNK = re.compile(r"\[chunk (\d+)/(\d+)\]")
_RE_BATCH = re.compile(r"\[batch (\d+)/(\d+)\]\s+(.+)")
_RE_BATCH_FILE_DONE = re.compile(r"\[batch done (\d+)/(\d+)\]\s+(.+)")
_RE_BATCH_FILE_FAILED = re.compile(r"\[batch failed (\d+)/(\d+)\]\s+(.+)")
_RE_BATCH_DONE = re.compile(r"Batch finished:")


class _PipelineProgress:
    """Derives overall + within-stage progress from the pipeline's log lines.

    Stage markers move the bar between stage bands; per-unit lines (translation
    windows, per-chunk translation/review, TTS synthesis, QA chunks) and named
    sub-steps (separation, brief/glossary, track QA, final verification,
    muxing) fill the current stage's band. The percent never moves backwards -
    sub-phase restarts (e.g. a second QA round) keep their high-water mark,
    and the detail/step strings say what is actually happening now.

    snapshot() carries both views the UI renders: `percent` (whole run) and
    `stage_percent`/`step` (progress and current sub-step within the stage).
    """

    def __init__(self) -> None:
        self._stage = 0
        self._frac = 0.0          # progress within the current stage, 0..1
        self._detail = ""
        self._step = ""           # current sub-step within the stage
        self._percent = 0.0
        self._windows_total = 0
        self._batch = None        # (index, total, name) in --folder batch mode
        self._batch_done = False  # the current batch file has finished
        self._failures: list[str] = []  # batch files that failed this run

    def snapshot(self) -> dict:
        label, _ = _PIPELINE_STAGES.get(self._stage, ("", 0.0))
        percent = min(100.0, max(0.0, self._percent))
        snap = {"stage": self._stage, "label": label,
                "percent": round(percent, 1),
                "stage_percent": round(min(100.0, max(0.0, self._frac * 100.0)), 1),
                "step": self._step,
                "detail": self._detail}
        if self._batch:
            i, total, name = self._batch
            # Whole-batch percent: the finished files plus the current file's
            # per-file progress. Monotonic across files - a finished file sits
            # at i/total and the next [batch] line restarts from that value.
            snap["percent"] = round(((i - 1) + percent / 100.0) / total * 100.0, 1)
            snap["batch"] = {"index": i, "total": total, "name": name,
                             "done": self._batch_done}
        if self._failures:
            snap["failures"] = list(self._failures)
        return snap

    def feed(self, line: str) -> None:
        """Parse one pipeline output line and update the state."""
        text = line.removeprefix("[pipeline] ").strip()

        if text == "Done.":
            self._percent = 100.0
            self._frac = 1.0
            self._detail = "done"
            self._step = "done"
            return

        m = _RE_BATCH.search(text)
        if m:
            self._batch = (int(m.group(1)), int(m.group(2)), m.group(3).strip())
            self._batch_done = False
            # Per-file state restarts for the next file; the whole-batch
            # percent in snapshot() stays monotonic because the index moved up.
            self._stage = 0
            self._frac = 0.0
            self._detail = ""
            self._step = ""
            self._percent = 0.0
            return

        m = _RE_BATCH_FILE_DONE.search(text)
        if m:
            # The file finished and its result is on disk; keep the batch
            # tuple (snapshot() then reports i/total) but flag it done so the
            # UI shows ✓ instead of ▶ until the next [batch] line.
            self._batch = (int(m.group(1)), int(m.group(2)), m.group(3).strip())
            self._batch_done = True
            self._percent = 100.0
            self._frac = 1.0
            self._detail = "done"
            self._step = "done"
            return

        m = _RE_BATCH_FILE_FAILED.search(text)
        if m:
            self._batch = (int(m.group(1)), int(m.group(2)), m.group(3).strip())
            self._batch_done = False
            name = m.group(3).strip()
            if name not in self._failures:
                self._failures.append(name)
            self._percent = 100.0
            self._frac = 1.0
            self._detail = "failed"
            self._step = "failed"
            return

        if _RE_BATCH_DONE.search(text):
            self._batch = None
            self._batch_done = False
            self._percent = 100.0
            self._frac = 1.0
            self._detail = "batch finished"
            self._step = "batch finished"
            return

        m = _RE_STAGE.search(text)
        if m:
            stage = int(m.group(1))
            if stage in _PIPELINE_STAGES and stage != self._stage:
                self._stage = stage
                self._frac = 0.0
                self._detail = ""
                self._step = ""
                self._recompute()
            return

        if self._stage == 1:
            self._feed_stage1(text)
        elif self._stage == 2:
            self._feed_stage2(text)
        elif self._stage == 3:
            self._feed_stage3(text)
        elif self._stage == 4:
            self._feed_stage4(text)

    # -- internals ---------------------------------------------------------
    def _set_sub(self, frac: float, detail: str, step: str | None = None) -> None:
        self._frac = max(self._frac, min(1.0, max(0.0, frac)))
        self._detail = detail
        self._step = step if step is not None else detail
        self._recompute()

    def _note(self, detail: str, step: str | None = None, frac: float | None = None) -> None:
        """Record a named sub-step; advance the stage fraction only if given.

        Named steps without a countable unit (brief, glossary, a QA round)
        still move the sub-bar via `frac` so it does not sit still during a
        long model call; without `frac` only the step/detail change.
        """
        if frac is not None:
            self._set_sub(frac, detail, step)
        else:
            self._detail = detail
            self._step = step if step is not None else detail

    def _recompute(self) -> None:
        _, weight = _PIPELINE_STAGES.get(self._stage, ("", 0.0))
        self._percent = max(self._percent,
                            _STAGE_BASE.get(self._stage, 0.0) + weight * self._frac)

    def _feed_stage1(self, text: str) -> None:
        # No per-unit progress is logged here; named sub-steps keep the bar
        # moving through extraction, separation, diarization and ASR instead
        # of sitting at 0% while a model loads or generates.
        if "Separating vocals" in text:
            self._set_sub(0.25, "separating vocals")
        elif "Performing speaker diarization" in text:
            self._set_sub(0.35, "diarizing speakers")
        elif "ASR model on" in text:
            self._set_sub(0.5, "loading ASR model")
        elif "Transcribing audio" in text:
            self._set_sub(0.6, "transcribing")
        elif "Aligned " in text and "token(s)" in text:
            self._set_sub(0.9, "aligning words")
        elif "Freeing ASR model" in text:
            self._set_sub(0.95, "freeing ASR model")

    def _feed_stage2(self, text: str) -> None:
        m = _RE_WINDOWS_PLAN.search(text)
        if m:
            self._windows_total = int(m.group(1))
            self._note(f"{self._windows_total} context window(s)",
                       step="translating windows", frac=0.15)
            return
        m = _RE_WINDOW.search(text)
        if m and self._windows_total:
            i, total = int(m.group(1)), int(m.group(2))
            # Windows are the long part of the stage; the shared per-chunk
            # review/QA loop below covers the rest (0.6 .. 1.0 of the band).
            self._set_sub(0.6 * i / total, f"window {i}/{total}")
            return
        m = _RE_TRANSLATING_CHUNK.search(text)
        if m:
            i, total = int(m.group(1)), int(m.group(2))
            self._set_sub(0.6 * i / total, f"chunk {i}/{total}")
            return
        m = _RE_REVIEW_CHUNK.search(text)
        if m:
            i, total = int(m.group(1)), int(m.group(2))
            self._set_sub(0.6 + 0.4 * i / total, f"review {i}/{total}")
            return
        m = _RE_SPLIT_UNITS.search(text)
        if m:
            self._note(f"{m.group(1)} dubbing unit(s)", step="chunking")
            return
        if "Building context brief" in text:
            self._note("building context brief", frac=0.05)
        elif "Building terminology glossary" in text:
            self._note("building glossary", frac=0.12)
        elif "Translation model on" in text:
            self._note("loading translation model", frac=0.02)
        elif "alignment:" in text:
            self._note("slot alignment", frac=0.6)
        elif "[terminology]" in text:
            self._note("checking terminology", frac=1.0)

    def _feed_stage3(self, text: str) -> None:
        m = _RE_QA_ROUND.search(text)
        if m:
            # A new round restarts the verification sub-step, but _set_sub
            # keeps the stage high-water mark so the bar never moves back.
            self._note(f"speech QA round {m.group(1)}/{m.group(2)}", frac=0.45)
            return
        if text.startswith("Synthesizing ") and "chunk(s)" in text:
            self._note("synthesizing", frac=0.05)
            return
        if "transcribing " in text and "unit(s) back" in text:
            self._note("verifying", frac=0.5)
            return
        if text.startswith("Speech QA:"):
            self._note("speech QA", frac=1.0)
            return
        m = _RE_TTS_CHUNK.search(text)
        if m:
            i, total = int(m.group(1)), int(m.group(2))
            # Synthesis fills the first part of the band; the ASR round-trip
            # verification that follows fills the rest.
            self._set_sub(0.45 * i / total, f"synthesizing {i}/{total}")
            return
        m = _RE_QA_CHUNK.search(text)
        if m:
            i, total = int(m.group(1)), int(m.group(2))
            self._set_sub(0.45 + 0.55 * i / total, f"verifying {i}/{total}")

    def _feed_stage4(self, text: str) -> None:
        # Sub-steps share the band: placement/mix first, track QA 0..0.6,
        # final-track verification, loudness, then muxing.
        if "assembling " in text and "chunk(s)" in text:
            self._note("assembling", frac=0.05)
            return
        if "placed " in text and "unit(s)" in text:
            self._note("placing units", frac=0.1)
            return
        if "mixed the dub over" in text:
            self._note("mixing", frac=0.2)
            return
        m = _RE_QA_ROUND.search(text)
        if m:
            self._note(f"track QA round {m.group(1)}/{m.group(2)}", frac=0.25)
            return
        m = _RE_QA_CHUNK.search(text)
        if m:
            i, total = int(m.group(1)), int(m.group(2))
            self._set_sub(0.6 * i / total, f"track QA {i}/{total}")
            return
        if "Final-track verification" in text:
            self._note("verifying final track", frac=0.65)
        elif "Normalizing loudness" in text:
            self._note("normalizing loudness", frac=0.75)
        elif "Muxing translated audio track" in text:
            self._note("muxing", frac=0.85)
        elif text.startswith("Wrote output"):
            self._note("muxed", frac=0.95)


def _terminate_job_process(proc) -> None:
    """Best-effort kill of the pipeline's whole process group.

    The pipeline is spawned in its own session (start_new_session), so killing
    the group also reaps children like ffmpeg.
    """
    try:
        if os.name == "posix":
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        else:
            proc.terminate()
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.terminate()
        except Exception:  # noqa: BLE001
            pass


def _cleanup_successful_job_temps(job_id: str) -> None:
    """Drop the temp files a successful upload job no longer needs.

    The pipeline's own temp dir is already removed by pipeline.py; what
    survives in the job dir is the uploaded source (a duplicate of the
    user's file) and the per-run .dubcache. Neither is downloadable, and
    the UI has no --update path for uploads, so both are pure disk usage.
    The translated output and its sidecars stay until the job TTL sweep
    (or /cleanup) so the download links keep working.

    Only called when the pipeline exited 0. A failed/stopped job keeps
    its input for retry/debugging. Guards: deletion only happens inside
    the job dir, and only once the output file actually exists - never
    touch a local-file/folder input or a missing result.
    """
    with _JOB_LOCK:
        job = JOBS.get(job_id) or {}
        job_dir = job.get("job_dir")
        input_path = job.get("input_path")
        output_path = job.get("output_path")
    if not job_dir or not input_path or not output_path:
        return
    job_dir = Path(job_dir)
    try:
        output_resolved = Path(output_path).resolve()
        if not output_resolved.is_file():
            return
        for target in (Path(input_path),
                       job_dir / (output_resolved.stem + ".dubcache")):
            try:
                resolved = target.resolve()
                # Never delete the result itself, and never reach outside
                # the job dir (e.g. a local-file / folder job's source).
                if resolved == output_resolved or resolved.parent != job_dir.resolve():
                    continue
            except OSError:
                continue
            if target.is_file():
                target.unlink(missing_ok=True)
            elif target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
    except OSError:
        pass


def _run_translation(job_id: str, input_path: Path, output_path: Path,
                     speaker: str, language: str,
                      translate_model: str | None, embed_subtitles: bool = True,
                     original_volume: float = 30.0, no_qa: bool = False,
                     no_phrase_level: bool = False,
                     demucs_model: str | None = None, no_diarize: bool = False,
                     source_language: str | None = None,
                     folder: str | None = None,
                     resume: bool = False,
                     no_separate_vocals: bool = False,
                     local_file: bool = False) -> None:
    """Run the pipeline as a subprocess and stream its output into the job."""
    if folder is not None:
        # Batch mode: the pipeline walks the folder itself and writes each
        # result next to its original, so no --output is passed.
        argv = [
            str(VENV_PYTHON), str(PIPELINE), "--folder", folder,
            "--speaker", speaker,
            "--language", language,
            "--original-volume", str(original_volume),
        ]
        if resume:
            argv.append("--resume")
    elif local_file:
        # Picked from disk via the native picker: run the pipeline directly on
        # the original, with no --output, so the result is saved next to the
        # source file (the pipeline's default) instead of a temp dir.
        argv = [
            str(VENV_PYTHON), str(PIPELINE), str(input_path),
            "--speaker", speaker,
            "--language", language,
            "--original-volume", str(original_volume),
        ]
    else:
        argv = [
            str(VENV_PYTHON), str(PIPELINE), str(input_path),
            "--output", str(output_path),
            "--speaker", speaker,
            "--language", language,
            "--original-volume", str(original_volume),
        ]
    if translate_model:
        argv += ["--translate-model", translate_model]
    if source_language:
        argv += ["--source-language", source_language]

    # Subtitles are embedded by default; the UI checkbox opts out
    if not embed_subtitles:
        argv.extend(["--no-subtitles"])
    
    # Add new flags
    if no_qa:
        argv.extend(["--no-qa"])
    if no_phrase_level:
        argv.extend(["--no-phrase-level"])
    if demucs_model:
        argv += ["--demucs-model", demucs_model]
    if no_diarize:
        argv.extend(["--no-diarize"])
    if no_separate_vocals:
        argv.extend(["--no-separate-vocals"])
    
    with _JOB_LOCK:
        job = JOBS[job_id]
        job["argv"] = argv

    log_lines: list[str] = []
    progress = _PipelineProgress()
    try:
        # Serialize GPU work: only one pipeline runs at a time; extra jobs wait
        # here (status stays "queued") until the slot frees up.
        _PIPELINE_SEMAPHORE.acquire()
        try:
            with _JOB_LOCK:
                if JOBS[job_id].get("status") == "stopped":
                    return  # stopped from the queue before the pipeline started
                JOBS[job_id]["status"] = "running"
                # When the pipeline actually started (vs. waiting on the GPU
                # semaphore as "queued") - elapsed/ETA count from here.
                JOBS[job_id]["started_at"] = time.time()
            proc = subprocess.Popen(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=(os.name == "posix"),
            )
            with _JOB_LOCK:
                JOBS[job_id]["proc"] = proc
                stop_now = JOBS[job_id].get("stop_requested")
            if stop_now:
                # Stopped in the window between Popen and the /stop route finding
                # the proc: kill it right away; wait() below reports it as stopped.
                _terminate_job_process(proc)
            if proc.stdout is None:
                raise RuntimeError("could not capture pipeline output")
            for line in proc.stdout:
                line = line.rstrip("\n")
                if line:
                    log_lines.append(line)
                    progress.feed(line)
                    with _JOB_LOCK:
                        JOBS[job_id]["log"] = log_lines[-50:]  # keep last 50 lines
                        JOBS[job_id]["last_line"] = line
                        JOBS[job_id]["progress"] = progress.snapshot()
            proc.wait()
            succeeded = proc.returncode == 0
            with _JOB_LOCK:
                JOBS[job_id]["log"] = log_lines[-50:]
                JOBS[job_id]["proc"] = None
                if succeeded:
                    JOBS[job_id]["status"] = "done"
                    snap = progress.snapshot()
                    snap["percent"] = 100.0
                    snap["detail"] = "done"
                    JOBS[job_id]["progress"] = snap
                elif JOBS[job_id].get("stop_requested"):
                    JOBS[job_id]["status"] = "stopped"
                    JOBS[job_id]["error"] = None
                    snap = progress.snapshot()
                    snap["detail"] = "stopped"
                    JOBS[job_id]["progress"] = snap
                else:
                    JOBS[job_id]["status"] = "error"
                    JOBS[job_id]["error"] = f"Pipeline exited with code {proc.returncode}"
            if succeeded:
                # Translation succeeded: drop the uploaded input and
                # dubcache temp files, keeping the downloadable result.
                _cleanup_successful_job_temps(job_id)
        finally:
            _PIPELINE_SEMAPHORE.release()
    except Exception as exc:  # noqa: BLE001
        with _JOB_LOCK:
            JOBS[job_id]["status"] = "error"
            JOBS[job_id]["error"] = str(exc)


@app.route("/")
def index():
    return render_template("index.html", models_present=models_present())


@app.route("/translate", methods=["POST"])
def translate():
    # Either an uploaded video, a file picked from disk (native picker), or a
    # server-side folder to translate in batch.
    folder_raw = (request.form.get("folder") or "").strip()
    local_file_raw = (request.form.get("local_file") or "").strip()
    f = request.files.get("video")
    has_file = f is not None and f.filename != ""
    chosen = sum(bool(x) for x in (folder_raw, local_file_raw, has_file))
    if chosen > 1:
        return jsonify({"error": "Choose either a file or a folder, not both."}), 400
    if not chosen:
        return jsonify({"error": "No video file uploaded."}), 400

    input_path = None
    output_path = None
    job_dir = None
    folder = None
    local_file = None
    original_name = None
    if has_file:
        # Reject obviously non-media uploads before buffering them to disk.
        original_name = Path(f.filename).name or "input.mkv"
        ext = Path(original_name).suffix.lower()
        if ext not in ALLOWED_UPLOAD_EXTENSIONS:
            return jsonify({"error": f"Unsupported file type '{ext or '(no extension)'}'. "
                                      "Upload a video or audio file (mkv, mp4, mov, wav, ...)."}), 400
    elif local_file_raw:
        # Picked on disk via /pick-file: validate again (the path is only
        # stored client-side), then dub in place next to the source.
        local_file = Path(local_file_raw).expanduser()
        if not local_file.is_file():
            return jsonify({"error": f"File not found: {local_file}"}), 400
        if local_file.suffix.lower() not in ALLOWED_UPLOAD_EXTENSIONS:
            return jsonify({"error": f"Unsupported file type '{local_file.suffix}'. "
                                      "Pick a video or audio file (mkv, mp4, mov, wav, ...)."}), 400
        if local_file.name.endswith(".translated.mkv"):
            return jsonify({"error": "Pick the original file, not a translated result."}), 400
        input_path = local_file
        output_path = local_file.with_name(local_file.stem + ".translated.mkv")
    else:
        folder = Path(folder_raw).expanduser()
        if not folder.is_dir():
            return jsonify({"error": f"Folder not found: {folder}"}), 400
        media = [p for p in sorted(folder.iterdir())
                 if p.is_file() and p.suffix.lower() in ALLOWED_UPLOAD_EXTENSIONS
                 and not p.name.endswith(".translated.mkv")]
        if not media:
            return jsonify({"error": f"No media files found in {folder}"}), 400

    speaker = (request.form.get("speaker") or "Uncle_Fu").strip() or "Uncle_Fu"
    language = (request.form.get("language") or "Russian").strip() or "Russian"
    # Empty (Auto-detect) or missing source language keeps the ASR auto-detection.
    source_language = (request.form.get("source_language") or "").strip() or None
    # Subtitles are on by default; a missing field keeps the default.
    embed_subtitles = request.form.get("embed_subtitles", "true") == "true"
    translate_model = (request.form.get("translate_model") or "").strip() or None
    try:
        original_volume = max(0.0, min(100.0, float(request.form.get("original_volume") or 30)))
    except ValueError:
        original_volume = 30.0
    no_qa = request.form.get("no_qa") == "true"
    no_phrase_level = request.form.get("no_phrase_level") == "true"
    no_diarize = request.form.get("no_diarize") == "true"
    no_separate_vocals = request.form.get("no_separate_vocals") == "true"
    demucs_model = (request.form.get("demucs_model") or "").strip() or None
    # Folder batches only: continue from the on-disk checkpoint instead of
    # starting over. The pipeline validates the checkpoint and refuses a
    # missing or mismatched one with a clear error.
    resume = request.form.get("resume") == "true"

    # If a specific translation model was requested, check that it's downloaded.
    if translate_model:
        model_path = PROJECT_ROOT / "models" / translate_model
        if not _model_dir_complete(model_path):
            return jsonify({"error": f"Translation model '{translate_model}' is not downloaded. "
                                      f"Please download it first or select a different model."}), 400

    job_id = uuid.uuid4().hex[:12]
    if has_file:
        job_dir = _job_dir(job_id)
        # original_name was validated (and sanitized) above, before the upload was buffered.
        input_path = job_dir / ("input_" + original_name)
        f.save(str(input_path))
        output_path = job_dir / (Path(original_name).stem + ".translated.mkv")

    with _JOB_LOCK:
        JOBS[job_id] = {
            "status": "queued",
            "log": [],
            "last_line": "Queued...",
            "progress": {"stage": 0, "label": "", "percent": 0.0, "detail": ""},
            "created_at": time.time(),
            "input_path": str(input_path) if input_path else None,
            "output_path": str(output_path) if output_path else None,
            "job_dir": str(job_dir) if job_dir else None,
            "folder": str(folder) if folder else None,
            "local_file": str(local_file) if local_file else None,
            "stop_requested": False,
            "proc": None,
            "error": None,
            "argv": [],
            "speaker": speaker,
            "language": language,
            "source_language": source_language,
            "translate_model": translate_model,
            "embed_subtitles": embed_subtitles,
            "original_volume": original_volume,
            "no_qa": no_qa,
            "no_phrase_level": no_phrase_level,
            "no_diarize": no_diarize,
            "no_separate_vocals": no_separate_vocals,
            "demucs_model": demucs_model,
        }

    t = threading.Thread(
        target=_run_translation,
        args=(job_id, input_path, output_path, speaker, language,
              translate_model, embed_subtitles, original_volume, no_qa, no_phrase_level,
              demucs_model, no_diarize, source_language,
              str(folder) if folder else None, resume, no_separate_vocals,
              local_file is not None),
        daemon=True,
    )
    t.start()

    return jsonify({"job_id": job_id})


@app.route("/status/<job_id>")
def status(job_id: str):
    with _JOB_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            return jsonify({"error": "Unknown job."}), 404
        started_at = job.get("started_at")
        input_path = job.get("input_path")
        return jsonify({
            "job_id": job_id,
            "status": job["status"],
            "last_line": job.get("last_line", ""),
            "log": job.get("log", []),
            "progress": job.get("progress"),
            "error": job.get("error"),
            "folder": job.get("folder"),
            "local_file": job.get("local_file"),
            "embed_subtitles": job.get("embed_subtitles"),
            # Display name for recent-runs/history: the source file, or the
            # folder for batch jobs.
            "input_name": (Path(input_path).name if input_path
                           else Path(job["folder"]).name if job.get("folder") else None),
            "started": started_at is not None,
            "elapsed": time.time() - job["created_at"],
            # Time since the pipeline actually spawned (excludes queue wait).
            "started_elapsed": (time.time() - started_at) if started_at else 0.0,
        })


@app.route("/stop/<job_id>", methods=["POST"])
def stop_job(job_id: str):
    """Stop a running (or queued) job by killing the pipeline's process tree.

    Folder batches keep a checkpoint (.translate/checkpoint.json) listing every
    completed file, so a stopped batch can be continued with /resume.
    """
    with _JOB_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            abort(404)
        status = job.get("status")
        if status not in ("queued", "running"):
            return jsonify({"error": f"Job is not running (status: {status})."}), 409
        job["stop_requested"] = True
        proc = job.get("proc")
        if proc is None:
            # Queued (or between Popen and registration): the runner notices the
            # request and exits without letting the pipeline do any work.
            job["status"] = "stopped"
            return jsonify({"stopped": True, "queued_cancelled": True})

    _terminate_job_process(proc)
    return jsonify({"stopped": True})


@app.route("/resume/<job_id>", methods=["POST"])
def resume_job(job_id: str):
    """Continue a stopped folder batch from its on-disk checkpoint.

    Starts a new job with the same options plus --resume; files recorded in the
    checkpoint as completed are skipped by the pipeline.
    """
    with _JOB_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            abort(404)
        if job.get("status") != "stopped" or not job.get("folder"):
            return jsonify({"error": "Job is not a stopped folder batch."}), 409
        folder = job["folder"]
        opts = {k: job.get(k) for k in (
            "speaker", "language", "source_language", "translate_model",
            "embed_subtitles", "original_volume", "no_qa", "no_phrase_level",
            "no_diarize", "no_separate_vocals", "demucs_model")}

    new_id = uuid.uuid4().hex[:12]
    with _JOB_LOCK:
        JOBS[new_id] = {
            "status": "queued",
            "log": [],
            "last_line": "Resuming...",
            "progress": {"stage": 0, "label": "", "percent": 0.0, "detail": ""},
            "created_at": time.time(),
            "input_path": None,
            "output_path": None,
            "job_dir": None,
            "folder": folder,
            "resume_of": job_id,
            "stop_requested": False,
            "proc": None,
            "error": None,
            "argv": [],
            **opts,
        }

    t = threading.Thread(
        target=_run_translation,
        args=(new_id, None, None, opts["speaker"], opts["language"],
              opts["translate_model"], opts["embed_subtitles"], opts["original_volume"],
              opts["no_qa"], opts["no_phrase_level"], opts["demucs_model"],
              opts["no_diarize"], opts["source_language"], folder, True,
              bool(opts.get("no_separate_vocals"))),
        daemon=True,
    )
    t.start()
    return jsonify({"job_id": new_id})


@app.route("/open-folder/<job_id>", methods=["POST"])
def open_folder(job_id: str):
    """Reveal a folder batch's results directory in the system file manager.

    Folder-batch results are written next to the originals, so the download
    links stay hidden and this is the only way to reach them from the UI. The
    path always comes from the job registry - the endpoint takes no path
    parameter - so it cannot be used to open unrelated directories.
    """
    with _JOB_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            abort(404)
        folder = job.get("folder")
        # A file picked from disk was dubbed next to its source, so its
        # results folder is the source file's directory.
        if not folder and job.get("local_file"):
            folder = str(Path(job["local_file"]).parent)
    if not folder or not Path(folder).is_dir():
        return jsonify({"error": "This job has no results folder."}), 400
    if sys.platform == "darwin":
        opener = "open"
    elif sys.platform.startswith("linux"):
        opener = "xdg-open"
    else:
        return jsonify({"error": "Opening folders is not supported here."}), 501
    try:
        subprocess.Popen([opener, folder])
    except OSError as exc:
        return jsonify({"error": f"Could not open the folder: {exc}"}), 500
    return jsonify({"opened": folder})


@app.route("/download/<job_id>")
def download(job_id: str):
    with _JOB_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            abort(404)
        if job["status"] != "done":
            abort(409)
        if not job.get("output_path"):
            abort(404)  # folder-batch job: results live next to the originals
        output_path = Path(job["output_path"])
        if not output_path.exists():
            abort(404)
        stem = output_path.stem
        download_name = stem + ".mkv"
        data = send_file(
            str(output_path),
            as_attachment=True,
            download_name=download_name,
            mimetype="video/x-matroska",
        )
        return data


@app.route("/download-timestamps/<job_id>")
def download_timestamps(job_id: str):
    with _JOB_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            abort(404)
        if not job.get("output_path"):
            abort(404)  # folder-batch job: results live next to the originals
        output_path = Path(job["output_path"])
        sidecar = output_path.with_suffix(".timestamps.json")
        if not sidecar.exists():
            abort(404)
        return send_file(str(sidecar), as_attachment=True,
                         download_name=sidecar.name, mimetype="application/json")


def _format_srt_time(seconds: float) -> str:
    """Format seconds as SRT timestamp (HH:MM:SS,mmm)."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds_part = seconds % 60
    milliseconds = int(round((seconds_part - int(seconds_part)) * 1000))
    seconds_int = int(seconds_part)
    # Handle millisecond overflow (e.g. 999.9 -> rounds to 1000)
    if milliseconds >= 1000:
        seconds_int += 1
        milliseconds -= 1000
    if seconds_int >= 60:
        minutes += 1
        seconds_int -= 60
    if minutes >= 60:
        hours += 1
        minutes -= 60
    return f"{hours:02d}:{minutes:02d}:{seconds_int:02d},{milliseconds:03d}"


def generate_srt_subtitles(translated_data: dict) -> str:
    """Generate SRT subtitle format from translated-text sidecar data.

    The sidecar contains a list of items, each with text/start_time/end_time.
    Fallback for jobs whose output has no .srt sidecar (subtitles not embedded).
    """
    srt_content = ""
    items = translated_data.get("items", [])
    cue_number = 0  # SRT cue numbers must stay sequential when items are skipped

    for item in items:
        text = (item.get("text") or "").strip()
        if not text:
            continue
        start_time = item.get("start_time", 0.0)
        end_time = item.get("end_time", 0.0)
        # Ensure end is after start (avoid zero-duration blocks)
        if end_time <= start_time:
            end_time = start_time + 0.5
        cue_number += 1
        srt_content += f"{cue_number}\n"
        srt_content += f"{_format_srt_time(start_time)} --> {_format_srt_time(end_time)}\n"
        srt_content += f"{text}\n\n"

    return srt_content


@app.route("/download-subtitles/<job_id>")
def download_subtitles(job_id: str):
    with _JOB_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            abort(404)
        if not job.get("output_path"):
            abort(404)  # folder-batch job: results live next to the originals
        output_path = Path(job["output_path"])

        # Prefer the SRT the pipeline already wrote next to the output (the same
        # file that gets muxed into the video when subtitles are embedded).
        srt_path = output_path.with_suffix(".srt")
        if srt_path.exists():
            return send_file(str(srt_path), as_attachment=True,
                             download_name=srt_path.name, mimetype="application/x-subrip")

        # Fallback: generate a plain SRT from the translated-text sidecar.
        sidecar = output_path.with_suffix(".translated.json")
        if not sidecar.exists():
            abort(404)
        with open(sidecar, 'r', encoding='utf-8') as f:
            translated_data = json.load(f)
        subtitles_content = generate_srt_subtitles(translated_data)

    # Serve from memory (no per-request temp file to leak).
    buf = io.BytesIO(subtitles_content.encode("utf-8"))
    return send_file(buf, as_attachment=True,
                     download_name=f"subtitles_{job_id}.srt", mimetype="application/x-subrip")


@app.route("/models-status")
def models_status():
    """Report whether every model snapshot is present, and which are missing.

    ``partial`` lists the missing models that already hold partial files from an
    interrupted download - a re-download resumes those from where they stopped.
    """
    missing = [name for name in MODELS if not _model_dir_complete(PROJECT_ROOT / "models" / name)]
    return jsonify({
        "present": len(missing) == 0,
        "missing": missing,
        "partial": [name for name in missing
                    if _model_dir_partial(PROJECT_ROOT / "models" / name)],
        "total": len(MODELS),
    })


@app.route("/demucs-models")
def demucs_models():
    """List available Demucs models with their download status."""
    try:
        remote = _demucs_remote_dir()
        if remote is None:
            return jsonify({"error": "demucs not installed", "models": []}), 500

        models = []
        for yaml_path in sorted(remote.glob("*.yaml")):
            name = yaml_path.stem
            try:
                import yaml
                with open(yaml_path, encoding="utf-8") as f:
                    cfg = yaml.safe_load(f)
                sigs = (cfg.get("models") or [])
            except Exception:
                sigs = []
            models.append({
                "name": name,
                "signatures": ", ".join(sigs[:2]) + ("…" if len(sigs) > 2 else "") if len(sigs) > 1 else (sigs[0] if sigs else "none"),
            })
        return jsonify({"models": models})
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc), "models": []}), 500


@app.route("/demucs-models/status/<name>")
def demucs_model_status_endpoint(name: str):
    """Return the download status for a specific Demucs model."""
    try:
        status = demucs_model_status(name)
        return jsonify(status)
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc), "downloaded": False}), 500


@app.route("/diarize-models")
def diarize_models():
    """List available diarization models with their download status."""
    try:
        from vtlib.config import DIARIZATION_MODEL
        # For now, return the configured model
        models = [{"name": DIARIZATION_MODEL, "label": "DiariZen WavLM Large (default)"}]
        return jsonify({"models": models})
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc), "models": []}), 500


@app.route("/diarize-models/status/<path:name>")
def diarize_model_status_endpoint(name: str):
    """Return the download status for a specific diarization model."""
    try:
        status = diarize_model_status(name)
        return jsonify(status)
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc), "downloaded": False}), 500


@app.route("/audio-models/status")
def audio_models_status():
    """Return the download status of all audio models (Demucs + diarization).

    Used by the "Check models" button to report whether the vocal separation
    and speaker diarization models are downloaded, alongside the main models.
    Also reports the current HuggingFace login status so the UI can warn about
    gated repositories before a download is attempted.
    """
    try:
        from vtlib.config import DEMUCS_MODEL, DIARIZATION_MODEL
        result = {
            "hf": _hf_login_status(),
            "demucs": {
                "model": DEMUCS_MODEL,
                **demucs_model_status(DEMUCS_MODEL),
            },
            "diarization": {
                "model": DIARIZATION_MODEL,
                **diarize_model_status(DIARIZATION_MODEL),
            },
        }
        return jsonify(result)
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc)}), 500


@app.route("/audio-models/hf-access", methods=["GET"])
def audio_models_hf_access():
    """Check whether the current HF user can access a (possibly gated) repo.

    Query param: ?repo=<repo_id>  (e.g. BUT-FIT/diarizen-wavlm-large-s80-md)
    Returns: {logged_in, username, accessible, gated, error}
    """
    repo = (request.args.get("repo") or "").strip()
    if not repo:
        return jsonify({"error": "missing 'repo' parameter", "accessible": False}), 400
    try:
        access = _hf_repo_access(repo)
        return jsonify({"repo": repo, **_hf_login_status(), **access})
    except Exception as exc:  # noqa: BLE001
        return jsonify({"repo": repo, "error": str(exc), "accessible": False}), 500


@app.route("/audio-models/download", methods=["POST"])
def audio_models_download():
    """Start a download job for a specific audio model.

    Accepts JSON: {"kind": "demucs"|"diarization", "name": "<model>"}
    The download runs in a background thread; poll
    /audio-models/download/status/<job_id> for progress.
    """
    data = request.get_json(silent=True) or {}
    kind = (data.get("kind") or "").strip()
    name = (data.get("name") or "").strip()

    if kind not in ("demucs", "diarization"):
        return jsonify({"error": "kind must be 'demucs' or 'diarization'"}), 400
    if not name:
        # Default to the configured model for the given kind.
        try:
            if kind == "demucs":
                from vtlib.config import DEMUCS_MODEL
                name = DEMUCS_MODEL
            else:
                from vtlib.config import DIARIZATION_MODEL
                name = DIARIZATION_MODEL
        except Exception:
            return jsonify({"error": "no default model configured"}), 400

    # Validate the model is known before starting the job.
    if kind == "demucs":
        if not _demucs_model_urls(name):
            return jsonify({"error": f"unknown demucs model '{name}'"}), 400

    # Compute the expected total size once, up front, and cache it in the
    # job so the status endpoint doesn't repeat the network calls.
    total_bytes = _audio_model_total_bytes(kind, name)

    job_id = uuid.uuid4().hex[:12]
    with _AUDIO_LOCK:
        AUDIO_DOWNLOAD_JOBS[job_id] = {
            "status": "queued",
            "log": [],
            "last_line": "Queued...",
            "created_at": time.time(),
            "kind": kind,
            "name": name,
            "total": total_bytes,
        }
    t = threading.Thread(target=_run_audio_download, args=(job_id, kind, name), daemon=True)
    t.start()
    return jsonify({"job_id": job_id, "kind": kind, "name": name})


@app.route("/audio-models/download/status/<job_id>")
def audio_models_download_status(job_id: str):
    """Return the progress of a audio model download job."""
    with _AUDIO_LOCK:
        job = AUDIO_DOWNLOAD_JOBS.get(job_id)
        if job is None:
            return jsonify({"error": "Unknown job."}), 404
        kind = job.get("kind")
        name = job.get("name")
        total = job.get("total") or 0
    # Compute progress from the on-disk bytes; the total was cached at
    # job start so no network calls happen on every poll.
    downloaded = _audio_model_downloaded_bytes(kind, name) if kind and name else 0
    percent = 0
    if total > 0:
        percent = min(100, round(downloaded * 100 / total))
    response = {
        "job_id": job_id,
        "status": job["status"],
        "last_line": job.get("last_line", ""),
        "log": job.get("log", []),
        "error": job.get("error"),
        "created_at": job.get("created_at", 0),
        "kind": kind,
        "name": name,
        "downloaded": downloaded,
        "total": total,
        "percent": percent,
    }
    return jsonify(response)


@app.route("/translation-models")
def translation_models():
    """List available translation models with their download status."""
    try:
        models = get_available_translation_models()
        return jsonify({"models": models})
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc), "models": []}), 500


@app.route("/translation-models/remove", methods=["POST"])
def remove_translation_model():
    """Delete a downloaded translation model from models/ (free its disk space).

    Only models in AVAILABLE_TRANSLATION_MODELS may be removed - never the
    ASR/TTS/aligner models, which are not offered in the translation dropdown.
    Refused while the model is downloading or a queued/running job uses it.
    Accepts a JSON body {"model": name} or a form field "model", like
    /download-models.
    """
    if request.is_json:
        data = request.get_json(silent=True) or {}
        name = str(data.get("model") or "").strip()
    else:
        name = (request.form.get("model") or "").strip()
    if not name:
        return jsonify({"error": "No model given."}), 400
    if name not in AVAILABLE_TRANSLATION_MODELS:
        return jsonify({"error": f"Unknown translation model '{name}'."}), 400
    with _JOB_LOCK:
        in_use = any(job.get("status") in ("queued", "running")
                     and job.get("translate_model") == name for job in JOBS.values())
    if in_use:
        return jsonify({"error": f"'{name}' is used by a running job."}), 409
    local_dir = PROJECT_ROOT / "models" / name
    # Hold _DOWNLOAD_LOCK for the check + delete so a download starting
    # concurrently cannot register (_ACTIVE_DOWNLOADS) and then write into
    # the directory being removed.
    with _DOWNLOAD_LOCK:
        if name in _ACTIVE_DOWNLOADS:
            return jsonify({"error": f"'{name}' is currently downloading."}), 409
        if not local_dir.is_dir():
            return jsonify({"removed": False, "already_absent": True, "model": name})
        try:
            shutil.rmtree(local_dir)
        except OSError as exc:  # noqa: BLE001
            return jsonify({"error": f"Could not remove '{name}': {exc}"}), 500
    repo_id = AVAILABLE_TRANSLATION_MODELS[name][0]
    with _REMOTE_SIZE_LOCK:
        _REMOTE_SIZE_CACHE.pop(repo_id, None)
    with _REMOTE_META_LOCK:
        _REMOTE_META_CACHE.pop(repo_id, None)
    return jsonify({"removed": True, "model": name})


@app.route("/download-models", methods=["POST"])
def download_models():
    # Optional: download only specific model(s) instead of all missing ones.
    # Accepts a list of model names via form field "model" (repeatable) or
    # a JSON body {"models": [...]}.
    requested: list[str] = []
    if request.is_json:
        data = request.get_json(silent=True) or {}
        requested = data.get("models") or []
        if isinstance(requested, str):
            requested = [requested]
    else:
        requested = request.form.getlist("model")
    requested = [str(m).strip() for m in requested if str(m).strip()]

    if requested:
        # Validate the requested models exist in either registry.
        known = _all_models()
        unknown = [m for m in requested if m not in known]
        if unknown:
            return jsonify({"error": f"Unknown model(s): {', '.join(unknown)}"}), 400
    else:
        # No specific model requested: download everything that is missing.
        missing = [name for name in MODELS if not _model_dir_complete(PROJECT_ROOT / "models" / name)]
        if not missing:
            return jsonify({"error": "Models are already present."}), 409
        requested = missing

    job_id = uuid.uuid4().hex[:12]
    with _DOWNLOAD_LOCK:
        DOWNLOAD_JOBS[job_id] = {
            "status": "queued",
            "log": [],
            "last_line": "Queued...",
            "created_at": time.time(),
            "error": None,
            "proc": None,
            "cancel_requested": False,
        }
    t = threading.Thread(target=_run_download, args=(job_id, requested), daemon=True)
    t.start()
    return jsonify({"job_id": job_id, "models": requested})


def _download_job_and_proc(job_id: str):
    """Return (job, proc) for a download job, or (None, None) if unknown."""
    with _DOWNLOAD_LOCK:
        job = DOWNLOAD_JOBS.get(job_id)
        if job is None:
            return None, None
        return job, job.get("proc")


@app.route("/download-models/pause/<job_id>", methods=["POST"])
def pause_download(job_id: str):
    """Pause a running download (SIGSTOP on its subprocess; partial files kept)."""
    job, proc = _download_job_and_proc(job_id)
    if job is None:
        return jsonify({"error": "Unknown job."}), 404
    if job.get("status") != "running" or proc is None or not _signal_download_proc(proc, signal.SIGSTOP):
        return jsonify({"error": f"Download is not running (status: {job.get('status')})."}), 409
    with _DOWNLOAD_LOCK:
        if DOWNLOAD_JOBS.get(job_id, {}).get("status") == "running":
            DOWNLOAD_JOBS[job_id]["status"] = "paused"
            return jsonify({"job_id": job_id, "status": "paused"})
    return jsonify({"error": "Download finished while pausing."}), 409


@app.route("/download-models/resume/<job_id>", methods=["POST"])
def resume_download(job_id: str):
    """Resume a paused download (SIGCONT), or restart a cancelled/errored one.

    A paused job continues in its original subprocess, keeping its partial
    files. A cancelled/errored job starts a fresh _run_download thread for
    the same models; snapshot_download resumes partial files on its own, so
    the restart does not re-fetch completed work. Returns the job_id to poll
    (a new one for a restart).
    """
    job, proc = _download_job_and_proc(job_id)
    if job is None:
        return jsonify({"error": "Unknown job."}), 404
    status = job.get("status")
    if status == "paused":
        if proc is None or not _signal_download_proc(proc, signal.SIGCONT):
            return jsonify({"error": "Download process is gone."}), 409
        with _DOWNLOAD_LOCK:
            if DOWNLOAD_JOBS.get(job_id, {}).get("status") == "paused":
                DOWNLOAD_JOBS[job_id]["status"] = "running"
                return jsonify({"job_id": job_id, "status": "running"})
        return jsonify({"error": "Download finished while resuming."}), 409
    if status in ("cancelled", "error"):
        models = list(job.get("models") or [])
        if not models:
            return jsonify({"error": "Cannot resume: the job has no model list."}), 409
        new_id = uuid.uuid4().hex[:12]
        with _DOWNLOAD_LOCK:
            DOWNLOAD_JOBS[new_id] = {
                "status": "queued", "log": [], "last_line": "Queued...",
                "created_at": time.time(), "error": None,
                "proc": None, "cancel_requested": False,
                "resume_of": job_id,
            }
        threading.Thread(target=_run_download, args=(new_id, models), daemon=True).start()
        return jsonify({"job_id": new_id, "status": "queued", "restarted": True})
    return jsonify({"error": f"Download cannot be resumed (status: {status})."}), 409


@app.route("/download-models/cancel/<job_id>", methods=["POST"])
def cancel_download(job_id: str):
    """Cancel a queued/running/paused download (SIGTERM; partial files kept)."""
    with _DOWNLOAD_LOCK:
        job = DOWNLOAD_JOBS.get(job_id)
        if job is None:
            return jsonify({"error": "Unknown job."}), 404
        status = job.get("status")
        if status not in ("queued", "running", "paused"):
            return jsonify({"error": f"Download is not active (status: {status})."}), 409
        job["cancel_requested"] = True
        proc = job.get("proc")
    if proc is not None:
        if status == "paused":
            # SIGTERM sent to a stopped process stays pending until SIGCONT.
            _signal_download_proc(proc, signal.SIGCONT)
        _signal_download_proc(proc, signal.SIGTERM)
    # Queued jobs (still computing totals, no subprocess yet) notice the
    # flag at the top of the model loop; running ones notice it when the
    # subprocess exits. Either way the runner marks the job "cancelled".
    return jsonify({"job_id": job_id, "status": "cancelling"})


@app.route("/download-models/status/<job_id>")
def download_models_status(job_id: str):
    with _DOWNLOAD_LOCK:
        job = DOWNLOAD_JOBS.get(job_id)
        if job is None:
            return jsonify({"error": "Unknown job."}), 404
        status = job["status"]
        log_lines = job.get("log", [])
        error = job.get("error")
        created_at = job["created_at"]
        models = job.get("models") or []
        repo_map = job.get("repo_map") or {}
        repo_totals = job.get("repo_totals") or {}
    progress = _job_progress(job_id)
    # Per-model download state, so the dropdown can label each model
    # as downloading/available while the job runs.
    model_states = {}
    for name in models:
        total = repo_totals.get(name, 0)
        if not total:
            repo = repo_map.get(name)
            total = _remote_repo_size(repo) if repo else 0
        local_dir = PROJECT_ROOT / "models" / name
        downloaded = _model_dir_bytes(local_dir) if local_dir.is_dir() else 0
        model_states[name] = {
            "downloading": status in ("queued", "running", "paused"),
            "paused": status == "paused",
            "percent": min(100, round(downloaded * 100 / total)) if total > 0 else 0,
            "downloaded": downloaded,
            "total": total,
        }
    return jsonify({
        "job_id": job_id,
        "status": status,
        "paused": status == "paused",
        "last_line": log_lines[-1] if log_lines else "",
        "log": log_lines,
        "error": error,
        "elapsed": time.time() - created_at,
        "models": model_states,
        **progress,
    })


# --- model verification (size + checksum) ------------------------------------
#
# "Check models" can do a deep verification: compare every file on disk against
# the remote repo metadata — existence, size, and (for LFS files) the SHA-256
# checksum. Because hashing multi-GB weight files is slow, verification runs as
# a background job with progress reporting, like downloads.

_REMOTE_META_CACHE: dict[str, dict[str, dict]] = {}
_REMOTE_META_LOCK = threading.Lock()


def _remote_file_metadata(repo_id: str) -> dict[str, dict]:
    """Return {filename: {'size': int, 'sha256': str | None}} for a repo, cached.

    ``sha256`` is only available for LFS-stored files (the weight files); the
    API does not expose a checksum for small regular files.
    """
    with _REMOTE_META_LOCK:
        if repo_id in _REMOTE_META_CACHE:
            return _REMOTE_META_CACHE[repo_id]
    meta: dict[str, dict] = {}
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(repo_id, files_metadata=True)
        for sib in (info.siblings or []):
            lfs = getattr(sib, "lfs", None)
            meta[sib.rfilename] = {
                "size": getattr(sib, "size", None),
                "sha256": getattr(lfs, "sha256", None) if lfs is not None else None,
            }
    except Exception:  # noqa: BLE001
        pass
    with _REMOTE_META_LOCK:
        _REMOTE_META_CACHE[repo_id] = meta
    return meta


VERIFY_JOBS: dict[str, dict] = {}
_VERIFY_LOCK = threading.Lock()


def _sha256_of_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _run_verification(job_id: str, only: list[str] | None) -> None:
    """Verify models by comparing on-disk files against remote metadata.

    For every file in the remote repo: check it exists locally, its size
    matches, and — for LFS files — its SHA-256 matches.
    """
    all_models = _all_models()
    if only is None:
        registry = {name: MODELS[name] for name in MODELS}
    else:
        registry = {name: all_models[name] for name in only if name in all_models}

    def _log(msg: str) -> None:
        with _VERIFY_LOCK:
            VERIFY_JOBS[job_id]["log"].append(msg)
            VERIFY_JOBS[job_id]["last_line"] = msg

    try:
        with _VERIFY_LOCK:
            VERIFY_JOBS[job_id]["status"] = "running"

        results: dict[str, dict] = {}
        for local_name, (repo_id, _required) in registry.items():
            local_dir = PROJECT_ROOT / "models" / local_name
            _log(f"[verify] {local_name}")
            remote = _remote_file_metadata(repo_id)
            issues: list[dict] = []
            n_files = 0
            for fname, meta in remote.items():
                local_path = local_dir / fname
                if not local_path.exists():
                    issues.append({"file": fname, "reason": "missing"})
                    continue
                n_files += 1
                if meta.get("size") is not None and local_path.stat().st_size != meta["size"]:
                    issues.append({"file": fname, "reason": "size mismatch"})
                    continue
                expected_sha = meta.get("sha256")
                if expected_sha:
                    _log(f"[hash] {fname}")
                    if _sha256_of_file(local_path) != expected_sha:
                        issues.append({"file": fname, "reason": "checksum mismatch"})
            results[local_name] = {
                "ok": len(issues) == 0,
                "issues": issues,
                "files_checked": n_files,
            }
            _log(f"[{'ok' if not issues else 'fail'}] {local_name} ({n_files} files)")

        with _VERIFY_LOCK:
            VERIFY_JOBS[job_id]["results"] = results
            VERIFY_JOBS[job_id]["status"] = "done"
    except Exception as exc:  # noqa: BLE001
        with _VERIFY_LOCK:
            VERIFY_JOBS[job_id]["status"] = "error"
            VERIFY_JOBS[job_id]["error"] = str(exc)


@app.route("/models/verify", methods=["POST"])
def models_verify():
    """Start a verification job (size + checksum) for specific model(s)."""
    data = request.get_json(silent=True) or {}
    requested = data.get("models") or []
    if isinstance(requested, str):
        requested = [requested]
    requested = [str(m).strip() for m in requested if str(m).strip()]

    if requested:
        known = _all_models()
        unknown = [m for m in requested if m not in known]
        if unknown:
            return jsonify({"error": f"Unknown model(s): {', '.join(unknown)}"}), 400
    else:
        requested = list(MODELS.keys())

    job_id = uuid.uuid4().hex[:12]
    with _VERIFY_LOCK:
        VERIFY_JOBS[job_id] = {
            "status": "queued",
            "log": [],
            "last_line": "Queued...",
            "created_at": time.time(),
            "error": None,
            "results": {},
        }
    t = threading.Thread(target=_run_verification, args=(job_id, requested), daemon=True)
    t.start()
    return jsonify({"job_id": job_id, "models": requested})


@app.route("/models/verify/status/<job_id>")
def models_verify_status(job_id: str):
    with _VERIFY_LOCK:
        job = VERIFY_JOBS.get(job_id)
        if job is None:
            return jsonify({"error": "Unknown job."}), 404
        return jsonify({
            "job_id": job_id,
            "status": job["status"],
            "last_line": job.get("last_line", ""),
            "log": job.get("log", []),
            "error": job.get("error"),
            "results": job.get("results", {}),
            "elapsed": time.time() - job["created_at"],
        })


def _native_folder_dialog() -> str | None:
    """Open a native folder picker and return the chosen path, or None.

    The UI runs on the same machine as the server (localhost), so the dialog
    opens on the user's desktop. macOS uses the native `choose folder` panel
    via osascript; other platforms fall back to a tkinter dialog. Raises
    RuntimeError when no picker is available or the user cancels.
    """
    if sys.platform == "darwin":
        script = ('POSIX path of (choose folder with prompt '
                  '"Choose the folder with videos to translate")')
        try:
            result = subprocess.run(["osascript", "-e", script],
                                    capture_output=True, text=True, timeout=300)
        except FileNotFoundError as exc:
            raise RuntimeError("osascript is not available") from exc
        if result.returncode != 0:
            # osascript error -23160/-128: the user pressed Cancel.
            raise RuntimeError("folder selection cancelled"
                               if "-128" in result.stderr else result.stderr.strip()
                               or "folder picker failed")
        path = result.stdout.strip()
        if not path:
            raise RuntimeError("folder selection cancelled")
        return path
    # Non-macOS: tkinter's directory chooser (needs a display; fine for a
    # localhost UI).
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as exc:
        raise RuntimeError("no native folder picker available on this platform") from exc
    root = tk.Tk()
    root.withdraw()
    try:
        path = filedialog.askdirectory(title="Choose the folder with videos to translate")
    finally:
        root.destroy()
    if not path:
        raise RuntimeError("folder selection cancelled")
    return path


@app.route("/pick-folder", methods=["POST"])
def pick_folder():
    """Open a native folder dialog server-side and return the chosen path.

    Browsers cannot hand a web page an absolute folder path, but this UI is
    served on the same machine, so the server opens the picker and the page
    records the result. The path is only stored client-side; /translate
    validates it again when the batch starts.
    """
    try:
        path = _native_folder_dialog()
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"folder picker failed: {exc}"}), 500
    p = Path(path).expanduser()
    if not p.is_dir():
        return jsonify({"error": f"Not a directory: {p}"}), 400
    return jsonify({"folder": str(p)})


def _native_file_dialog() -> str | None:
    """Open a native file picker and return the chosen path, or None.

    Same approach as _native_folder_dialog: macOS uses the native `choose
    file` panel via osascript, other platforms fall back to tkinter.
    Raises RuntimeError when no picker is available or the user cancels.
    """
    if sys.platform == "darwin":
        script = ('POSIX path of (choose file with prompt '
                  '"Choose a video file to translate")')
        try:
            result = subprocess.run(["osascript", "-e", script],
                                    capture_output=True, text=True, timeout=300)
        except FileNotFoundError as exc:
            raise RuntimeError("osascript is not available") from exc
        if result.returncode != 0:
            raise RuntimeError("file selection cancelled"
                               if "-128" in result.stderr else result.stderr.strip()
                               or "file picker failed")
        path = result.stdout.strip()
        if not path:
            raise RuntimeError("file selection cancelled")
        return path
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as exc:
        raise RuntimeError("no native file picker available on this platform") from exc
    root = tk.Tk()
    root.withdraw()
    try:
        path = filedialog.askopenfilename(
            title="Choose a video file to translate",
            filetypes=[("Video or audio", "*.mkv *.mp4 *.mov *.avi *.webm *.ts "
                                     "*.wav *.mp3 *.flac *.ogg *.opus *.m4a"),
                       ("All files", "*.*")])
    finally:
        root.destroy()
    if not path:
        raise RuntimeError("file selection cancelled")
    return path


@app.route("/pick-file", methods=["POST"])
def pick_file():
    """Open a native file dialog server-side and return the chosen path.

    Like /pick-folder: the browser cannot hand a page an absolute path, but
    this UI is served on the same machine. The path is only stored
    client-side; /translate validates it again when the job starts.
    """
    try:
        path = _native_file_dialog()
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"file picker failed: {exc}"}), 500
    p = Path(path).expanduser()
    if not p.is_file():
        return jsonify({"error": f"Not a file: {p}"}), 400
    if p.suffix.lower() not in ALLOWED_UPLOAD_EXTENSIONS:
        return jsonify({"error": f"Unsupported file type '{p.suffix}'."}), 400
    if p.name.endswith(".translated.mkv"):
        return jsonify({"error": "Pick the original file, not a translated result."}), 400
    return jsonify({"file": str(p)})


# folder -> (cached_at, (folder mtime, checkpoint signature), payload).
_FOLDER_INFO_CACHE: dict[str, tuple[float, tuple, dict]] = {}


@app.route("/folder-info")
def folder_info():
    """Summarize a folder for the UI: media count, translated count, checkpoint.

    Mirrors the /translate media scan (same extensions, batch outputs
    excluded) so the counts match what a batch run will process. A file
    counts as done when its <stem>.translated.mkv exists next to it or it is
    listed in the batch checkpoint's completed list. The checkpoint read is
    best-effort: an unreadable or mismatched one is reported as invalid
    instead of failing the call.
    """
    raw = (request.args.get("path") or "").strip()
    if not raw:
        return jsonify({"error": "No folder path given."}), 400
    folder = Path(raw).expanduser()
    if not folder.is_dir():
        return jsonify({"error": f"Folder not found: {folder}"}), 400

    # Short cache: the checklist polls every ~2.4s and the scan stats every
    # output; a 2s window keeps the cost down without hiding a just-finished
    # file for long. The key includes the checkpoint/state file mtime/size as
    # well - overwriting an existing file does not change the directory mtime.
    def _stat_sig(p: Path) -> tuple[float, int]:
        try:
            st = p.stat()
            return (st.st_mtime, st.st_size)
        except OSError:
            return (0.0, 0)

    try:
        folder_mtime = folder.stat().st_mtime
    except OSError:
        folder_mtime = 0.0
    # Checkpoint/state live in <folder>/.translate/ (legacy root files are
    # still read as a fallback); the cache key watches both locations.
    _ws_dir = folder / ".translate"
    ckpt_sig = _stat_sig(_ws_dir / "checkpoint.json") + _stat_sig(folder / ".translate_checkpoint.json")
    state_sig = _stat_sig(_ws_dir / "state.json") + _stat_sig(folder / ".translate_state.json")
    cached = _FOLDER_INFO_CACHE.get(str(folder))
    if cached and time.time() - cached[0] < 2.0 \
            and cached[1] == (folder_mtime, ckpt_sig, state_sig):
        return jsonify(cached[2])

    media = [p for p in sorted(folder.iterdir())
             if p.is_file() and p.suffix.lower() in ALLOWED_UPLOAD_EXTENSIONS
             and not p.name.endswith(".translated.mkv")]

    # pipeline.CHECKPOINT_NAME / STATE_NAME, hardcoded because pipeline.py
    # pulls in the whole ML stack and cannot be imported from the web app.
    # New location first (.translate/), legacy root file as fallback.
    def _read_folder_record(new_path: Path, legacy_path: Path):
        # Prefer the new location only when it parses as a JSON object:
        # a corrupt new record must not shadow a valid legacy one
        # (mirrors vtlib.workspace.read_json fall-through).
        for p in (new_path, legacy_path):
            if p.exists():
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    data = None
                if isinstance(data, dict):
                    return data, True
        return None, any(p.exists() for p in (new_path, legacy_path))

    ckpt_data, ckpt_exists = _read_folder_record(_ws_dir / "checkpoint.json",
                                                  folder / ".translate_checkpoint.json")
    ckpt = {"exists": False, "valid": False, "completed": 0, "options": None}
    if ckpt_exists:
        ckpt["exists"] = True
        if (isinstance(ckpt_data, dict) and ckpt_data.get("version") in (1, 2)
                and ckpt_data.get("folder") == str(folder)):
            ckpt["valid"] = True
            ckpt["completed"] = len({str(n) for n in ckpt_data.get("completed", [])})
            ckpt["options"] = ckpt_data.get("options")

    # Reconcile on every pick: done means the <stem>.translated.mkv actually
    # sits next to the source. The checkpoint/state files record what a
    # previous run believed; an output deleted since then is not done.
    files = []
    done = 0
    for p in media:
        is_done = p.with_name(p.stem + ".translated.mkv").exists()
        if is_done:
            done += 1
        files.append({"name": p.name, "done": is_done})

    # Persistent in-folder state (kept even after a clean batch, unlike the
    # checkpoint): done/failed lists, options, and the intermediate
    # (dubcache / work) directories the batch left inside .translate/.
    state_data, state_exists = _read_folder_record(_ws_dir / "state.json",
                                                    folder / ".translate_state.json")
    state = {"exists": False, "valid": False, "done": 0, "failed": [],
             "total": None, "updated_at": None, "temp_files": [], "stale": False}
    if state_exists:
        state["exists"] = True
        data = state_data
        if (isinstance(data, dict) and data.get("version") in (1, 2)
                and data.get("folder") == str(folder)):
            state["valid"] = True
            state_done = {str(n) for n in data.get("done", [])}
            state["done"] = len(state_done)
            state["failed"] = [str(f) for f in data.get("failed", [])]
            state["total"] = data.get("total")
            state["updated_at"] = data.get("updated_at")
            state["temp_files"] = [str(t) for t in data.get("temp_files", [])]
            # Stale when the state claims a file is done but its output is gone.
            state["stale"] = any(
                not (folder / (Path(name).stem + ".translated.mkv")).exists()
                for name in state_done)

    payload = {
        "folder": str(folder),
        "total": len(media),
        "done": done,
        "remaining": len(media) - done,
        "files": files,
        "checkpoint": ckpt,
        "state": state,
    }
    _FOLDER_INFO_CACHE[str(folder)] = (time.time(), (folder_mtime, ckpt_sig, state_sig), payload)
    return jsonify(payload)


@app.route("/cleanup", methods=["POST"])
def cleanup():
    """Remove all temporary files/folders created by the UI and the pipeline.

    Only temp directories whose name matches the known prefixes are removed;
    no other files in the system temp directory are touched. Directories
    belonging to queued/running jobs are skipped - deleting one would pull
    the rug from under a live run.
    """
    with _JOB_LOCK:
        active_dirs = {job.get("job_dir") for job in JOBS.values()
                       if job.get("status") in ("queued", "running")
                       and job.get("job_dir")}
    temp_root = Path(tempfile.gettempdir())
    removed = 0
    failed = []
    for pattern in ("qwen3_ui_*", "qwen3_asr_tss_*", "qwen3_asr_upd_*"):
        for d in temp_root.glob(pattern):
            if str(d) in active_dirs:
                continue
            if d.is_dir():
                try:
                    shutil.rmtree(d)
                    removed += 1
                except Exception as exc:  # noqa: BLE001
                    failed.append(f"{d.name}: {exc}")
    return jsonify({
        "removed": removed,
        "failed": failed,
        "total": removed + len(failed),
    })


@app.route("/health")
def health():
    return jsonify({"ok": True})


if __name__ == "__main__":
    # Reclaim disk from previous runs (the in-memory registries are empty after
    # a restart, so orphaned temp dirs would otherwise never be cleaned up),
    # then keep pruning stale jobs every 10 minutes.
    orphans = _remove_orphan_temp_dirs()
    pruned = _sweep_old_jobs()
    if orphans or pruned:
        print(f"Startup cleanup: removed {orphans} orphan temp dir(s), "
              f"pruned {pruned} stale job(s).")
    _start_job_sweeper()
    # Only bind locally by default.
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)

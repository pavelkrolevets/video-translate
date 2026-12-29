#!/usr/bin/env python3
"""Model-free tests for partial-download detection (resume offer).

No models, no GPU, no network. Covers:

  - _model_dir_partial: missing/empty dir is not partial; a config-only dir
    or a dir holding only snapshot_download's .incomplete partials is partial;
    a complete dir (single-file or sharded) is not.
  - _model_dir_bytes(include_incomplete=True) counts .incomplete bytes, the
    default excludes them.
  - get_available_translation_models: a partial model reports status
    "partial", partial=True and a static percent (incl. .incomplete bytes);
    a complete model reports "downloaded"; a missing one "available".
  - /models-status: the partial list splits missing models into partial vs
    never-started.

Run: .venv/bin/python tests/test_model_partial.py
Exit code is 0 only if every check passed.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app  # noqa: E402  (flask + stdlib only; no model is loaded)

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok  ' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def _write(path: Path, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)


def test_partial_detection() -> None:
    print("_model_dir_partial:")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        check("missing dir is not partial", not app._model_dir_partial(root / "nope"))
        empty = root / "empty"
        empty.mkdir()
        check("empty dir is not partial", not app._model_dir_partial(empty))

        cfg_only = root / "cfg_only"
        _write(cfg_only / "config.json", 10)
        check("config-only dir is partial", app._model_dir_partial(cfg_only))

        inc_only = root / "inc_only"
        _write(inc_only / "model.safetensors.abc123.incomplete", 1000)
        check(".incomplete-only dir is partial", app._model_dir_partial(inc_only))

        single = root / "single"
        _write(single / "config.json", 10)
        _write(single / "model.safetensors", 5000)
        _write(single / "tokenizer_config.json", 10)
        _write(single / "tokenizer.json", 10)
        check("complete single-file dir is not partial", not app._model_dir_partial(single))

        # Regression (Hy-MT3-7B crash): weights complete but tokenizer.json
        # still downloading must NOT report as complete.
        no_tok = root / "no_tokenizer"
        _write(no_tok / "config.json", 10)
        _write(no_tok / "model.safetensors", 5000)
        _write(no_tok / "tokenizer_config.json", 10)
        check("weights-complete but tokenizer-missing dir is not complete",
              not app._model_dir_complete(no_tok))
        check("weights-complete but tokenizer-missing dir is partial",
              app._model_dir_partial(no_tok))

        sharded = root / "sharded"
        _write(sharded / "config.json", 10)
        _write(sharded / "model.safetensors.index.json", 10)
        _write(sharded / "tokenizer_config.json", 10)
        _write(sharded / "tokenizer.json", 10)
        _write(sharded / "model-00001-of-00002.safetensors", 10)
        check("sharded dir missing a shard is partial", app._model_dir_partial(sharded))
        _write(sharded / "model-00002-of-00002.safetensors", 10)
        # Index references both shards only if the index says so; rewrite it.
        (sharded / "model.safetensors.index.json").write_text(json.dumps(
            {"weight_map": {"a": "model-00001-of-00002.safetensors",
                            "b": "model-00002-of-00002.safetensors"}}), encoding="utf-8")
        check("complete sharded dir is not partial", not app._model_dir_partial(sharded))


def test_bytes_include_incomplete() -> None:
    print("_model_dir_bytes include_incomplete:")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        _write(d / "config.json", 100)
        _write(d / "model.safetensors.abc.incomplete", 400)
        check("default excludes .incomplete bytes",
              app._model_dir_bytes(d) == 100, str(app._model_dir_bytes(d)))
        check("include_incomplete counts partial bytes",
              app._model_dir_bytes(d, include_incomplete=True) == 500,
              str(app._model_dir_bytes(d, include_incomplete=True)))


def test_available_translation_models() -> None:
    print("get_available_translation_models (partial reporting):")
    orig_root, orig_models, orig_size = app.PROJECT_ROOT, app.AVAILABLE_TRANSLATION_MODELS, app._remote_repo_size
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        app.PROJECT_ROOT = root
        app.AVAILABLE_TRANSLATION_MODELS = {
            "Fake-Partial": ("fake/Fake-Partial", "model.safetensors", "Fake-Partial"),
            "Fake-Complete": ("fake/Fake-Complete", "model.safetensors", "Fake-Complete"),
            "Fake-Missing": ("fake/Fake-Missing", "model.safetensors", "Fake-Missing"),
        }
        app._remote_repo_size = lambda repo_id: 1000
        try:
            _write(root / "models" / "Fake-Partial" / "config.json", 100)
            _write(root / "models" / "Fake-Partial" / "model.safetensors.abc.incomplete", 300)
            _write(root / "models" / "Fake-Complete" / "config.json", 10)
            _write(root / "models" / "Fake-Complete" / "model.safetensors", 900)
            _write(root / "models" / "Fake-Complete" / "tokenizer_config.json", 10)
            _write(root / "models" / "Fake-Complete" / "tokenizer.json", 10)
            by_name = {m["name"]: m for m in app.get_available_translation_models()}
            p = by_name["Fake-Partial"]
            check("partial model reports status partial", p["status"] == "partial", str(p))
            check("partial model flagged partial", p["partial"] is True, str(p))
            check("partial percent counts .incomplete bytes (40%)",
                  p["percent"] == 40, str(p))
            check("partial model is not downloaded", p["downloaded"] is False, str(p))
            c = by_name["Fake-Complete"]
            check("complete model reports downloaded",
                  c["status"] == "downloaded" and c["partial"] is False, str(c))
            m = by_name["Fake-Missing"]
            check("missing model reports available",
                  m["status"] == "available" and m["partial"] is False and m["percent"] == 0,
                  str(m))
        finally:
            app.PROJECT_ROOT, app.AVAILABLE_TRANSLATION_MODELS, app._remote_repo_size = (
                orig_root, orig_models, orig_size)


def test_models_status_partial() -> None:
    print("/models-status partial split:")
    orig_root, orig_models = app.PROJECT_ROOT, app.MODELS
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        app.PROJECT_ROOT = root
        app.MODELS = {
            "Done": ("fake/Done", "model.safetensors"),
            "Partial": ("fake/Partial", "model.safetensors"),
            "Never": ("fake/Never", "model.safetensors"),
        }
        try:
            _write(root / "models" / "Done" / "config.json", 10)
            _write(root / "models" / "Done" / "model.safetensors", 100)
            _write(root / "models" / "Done" / "tokenizer_config.json", 10)
            _write(root / "models" / "Done" / "tokenizer.json", 10)
            _write(root / "models" / "Partial" / "model.safetensors.abc.incomplete", 50)
            data = app.app.test_client().get("/models-status").get_json()
            check("present is false when models are missing", data["present"] is False, str(data))
            check("missing lists partial + never-started",
                  data["missing"] == ["Partial", "Never"], str(data))
            check("partial lists only the interrupted download",
                  data["partial"] == ["Partial"], str(data))
        finally:
            app.PROJECT_ROOT, app.MODELS = orig_root, orig_models


def main() -> int:
    test_partial_detection()
    test_bytes_include_incomplete()
    test_available_translation_models()
    test_models_status_partial()
    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {', '.join(FAILURES)}")
        return 1
    print("All model-partial checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Model-free regression tests for translation-model preflight validation.

The Hy-MT3-7B crash: weights fully downloaded but tokenizer.json missing
made AutoTokenizer fall back to a slow tokenizer with vocab_file=None and
raise AttributeError deep inside transformers - after ASR and TTS
calibration had already run. _resolve_translate_model must reject such a
snapshot up front (None + a missing-files error), and model_dir_missing_files
must report exactly what is absent.

Run: .venv/bin/python tests/test_translate_model_resolve.py
Exit code is 0 only if every check passed.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pipeline  # noqa: E402  (imports torch/transformers once; no model is loaded)
from vtlib.util import model_dir_missing_files  # noqa: E402

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok  ' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def _write(path: Path, size: int = 10) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)


def _complete_dir(root: Path, name: str = "Good") -> Path:
    d = root / name
    _write(d / "config.json")
    _write(d / "tokenizer_config.json")
    _write(d / "tokenizer.json")
    _write(d / "model.safetensors")
    return d


def test_missing_files() -> None:
    print("model_dir_missing_files:")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        check("missing dir reported", model_dir_missing_files(root / "nope") == ["<directory>"])
        check("complete single-file dir", model_dir_missing_files(_complete_dir(root)) == [])

        vocab = root / "vocab_layout"
        _write(vocab / "config.json")
        _write(vocab / "tokenizer_config.json")
        _write(vocab / "vocab.json")
        _write(vocab / "merges.txt")
        _write(vocab / "model.safetensors")
        check("vocab.json + merges.txt layout is complete",
              model_dir_missing_files(vocab) == [])

        sharded = root / "sharded"
        _write(sharded / "config.json")
        _write(sharded / "tokenizer_config.json")
        _write(sharded / "tokenizer.json")
        _write(sharded / "model-00001-of-00002.safetensors")
        (sharded / "model.safetensors.index.json").write_text(json.dumps(
            {"weight_map": {"a": "model-00001-of-00002.safetensors",
                            "b": "model-00002-of-00002.safetensors"}}), encoding="utf-8")
        check("missing shard reported by name",
              model_dir_missing_files(sharded) == ["model-00002-of-00002.safetensors"],
              repr(model_dir_missing_files(sharded)))


def test_resolve() -> None:
    print("_resolve_translate_model:")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        good = _complete_dir(root, "Good")
        bad = root / "Bad"
        _write(bad / "config.json")
        _write(bad / "tokenizer_config.json")  # present, as on the crashed run
        _write(bad / "model.safetensors")      # weights complete, tokenizer.json absent

        orig_models = pipeline.MODELS_DIR
        pipeline.MODELS_DIR = root
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                check("complete model resolves", pipeline._resolve_translate_model(
                    SimpleNamespace(translate_model="Good")) == good.resolve())
                check("tokenizer-missing model is rejected up front",
                      pipeline._resolve_translate_model(
                          SimpleNamespace(translate_model="Bad")) is None)
                check("unknown model is rejected",
                      pipeline._resolve_translate_model(
                          SimpleNamespace(translate_model="Nope")) is None)
        finally:
            pipeline.MODELS_DIR = orig_models


def test_default_model() -> None:
    print("default translation model:")
    from vtlib.config import TRANSLATE_MODEL_PATH  # noqa: E402
    check("config default is Hy-MT3-7B", TRANSLATE_MODEL_PATH.name == "Hy-MT3-7B",
          TRANSLATE_MODEL_PATH.name)
    # _resolve_translate_model with no --translate-model falls back to the
    # configured default (patched to a fixture dir, as in test_resolve).
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        good = _complete_dir(root, "Hy-MT3-7B")
        orig_models, orig_default = pipeline.MODELS_DIR, pipeline.TRANSLATE_MODEL_PATH
        pipeline.MODELS_DIR = root
        pipeline.TRANSLATE_MODEL_PATH = root / "Hy-MT3-7B"
        try:
            check("no --translate-model resolves to Hy-MT3-7B",
                  pipeline._resolve_translate_model(SimpleNamespace(translate_model=None))
                  == good)
        finally:
            pipeline.MODELS_DIR, pipeline.TRANSLATE_MODEL_PATH = orig_models, orig_default


def main() -> int:
    test_missing_files()
    test_resolve()
    test_default_model()
    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {', '.join(FAILURES)}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

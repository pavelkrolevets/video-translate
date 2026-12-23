#!/usr/bin/env python3
"""Model-free tests that the QA embedding model uses the run's GPU device and
falls back to CPU only when it cannot load there.

No models are downloaded or loaded: the transformers from_pretrained entry points
are mocked, so the device-preference and CPU-fallback logic in
vtlib.translate._load_embedding_model is exercised directly.

Run: .venv/bin/python tests/test_gpu_embedding.py
Exit code is 0 only if every check passed.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import vtlib.translate as T  # noqa: E402  (imports torch/transformers; no model is loaded)

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok  ' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


class FakeModel:
    def eval(self):
        return self


def reset_state() -> None:
    T._embed_state.update(model=None, tokenizer=None, device=None, failed=False)


def patch(fail_devices: set):
    """Replace AutoModel/AutoTokenizer with fakes; from_pretrained raises for the
    device_map values in fail_devices (simulating a GPU OOM) and records every
    requested device. Returns (calls, originals) to restore afterwards."""
    calls: list = []

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(repo, dtype=None, device_map=None, **kw):
            calls.append(device_map)
            if device_map in fail_devices:
                raise RuntimeError(f"simulated OOM on {device_map}")
            return FakeModel()

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(*a, **k):
            return object()

    orig = (T.AutoModel, T.AutoTokenizer)
    T.AutoModel = FakeAutoModel
    T.AutoTokenizer = FakeAutoTokenizer
    return calls, orig


def restore(orig) -> None:
    T.AutoModel, T.AutoTokenizer = orig


def test_gpu_preferred() -> None:
    print("GPU preferred:")
    reset_state()
    calls, orig = patch(fail_devices=set())
    try:
        ok = T._load_embedding_model("mps")
    finally:
        restore(orig)
    check("loads on the requested GPU device", ok and calls == ["mps"], f"ok={ok} calls={calls}")
    check("state records the GPU device", T._embed_state["device"] == "mps")
    reset_state()


def test_cpu_fallback() -> None:
    print("CPU fallback when the GPU load fails:")
    reset_state()
    calls, orig = patch(fail_devices={"mps"})
    try:
        ok = T._load_embedding_model("mps")
    finally:
        restore(orig)
    check("tries GPU then CPU", calls == ["mps", "cpu"], f"calls={calls}")
    check("falls back to CPU and succeeds", ok and T._embed_state["device"] == "cpu")
    reset_state()


def test_both_fail() -> None:
    print("both devices fail:")
    reset_state()
    calls, orig = patch(fail_devices={"mps", "cpu"})
    try:
        ok = T._load_embedding_model("mps")
    finally:
        restore(orig)
    check("returns False and marks failed", ok is False and T._embed_state["failed"] is True)
    reset_state()


def test_cpu_requested_once() -> None:
    print("cpu requested:")
    reset_state()
    calls, orig = patch(fail_devices=set())
    try:
        ok = T._load_embedding_model("cpu")
    finally:
        restore(orig)
    check("cpu device tried exactly once", ok and calls == ["cpu"], f"calls={calls}")
    reset_state()


def test_cached_model_reused() -> None:
    print("cached model is reused:")
    reset_state()
    calls, orig = patch(fail_devices=set())
    try:
        T._load_embedding_model("mps")
        T._load_embedding_model("mps")  # second call: already loaded
    finally:
        restore(orig)
    check("second load does not call from_pretrained again", calls == ["mps"], f"calls={calls}")
    reset_state()


def test_similarity_threads_device() -> None:
    print("_embedding_similarity threads the device:")
    seen: list = []
    orig_load = T._load_embedding_model

    def spy(device):
        seen.append(device)
        return False  # bail out before any encoding

    T._load_embedding_model = spy
    try:
        reset_state()
        res = T._embedding_similarity("hello", "hola", "mps")
    finally:
        T._load_embedding_model = orig_load
        reset_state()
    check("device passed to the loader", seen == ["mps"], f"seen={seen}")
    check("returns None when the model is unavailable", res is None)


def main() -> int:
    test_gpu_preferred()
    test_cpu_fallback()
    test_both_fail()
    test_cpu_requested_once()
    test_cached_model_reused()
    test_similarity_threads_device()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED: {FAILURES}")
        return 1
    print("All GPU-embedding checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
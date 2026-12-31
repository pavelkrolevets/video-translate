#!/usr/bin/env python3
"""Model-free regression tests for ASR batching on long files.

The qwen_asr library pads a batch of audio into one forward pass, so a
vocab x (batch * positions) logits matrix grows with the batch: the
default max_inference_batch_size=32 makes a 77-minute file materialize
151936 x ~62842 positions, which MPS rejects ("destination is too large
for kernel"). Guards under test:

  - vtlib.config.ASR_ALIGN_BATCH_SIZE is 1 (main timestamped load in
    pipeline.py passes it as max_inference_batch_size)
  - vtlib.asr._transcribe_audio pre-splits long wavs into
    _LONG_AUDIO_CHUNK_SECONDS pieces, so the QA full-track gate never
    lets the library batch its internal 1200 s chunks
  - vtlib.asr._load_asr_model still loads an aligner-free model with the
    shared max_new_tokens cap

Run: .venv/bin/python tests/test_asr_batch.py
Exit code is 0 only if every check passed.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import vtlib.asr as asr_mod
from vtlib.asr import _load_asr_model, _transcribe_audio
from vtlib.config import ASR_ALIGN_BATCH_SIZE, ASR_MAX_NEW_TOKENS

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {'ok' if cond else 'FAIL'}: {name}" + (f" ({detail})" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


class _StubASR:
    """Records every transcribe() call's audio length, echoes it as text."""

    def __init__(self):
        self.lengths: list[int] = []

    def transcribe(self, audio, language=None):  # noqa: ARG002
        wav, _sr = audio
        self.lengths.append(len(wav))
        return [SimpleNamespace(text=f"len{len(wav)}")]


def test_align_batch_size() -> None:
    print("ASR_ALIGN_BATCH_SIZE:")
    check("aligner batch size is 1", ASR_ALIGN_BATCH_SIZE == 1,
          f"ASR_ALIGN_BATCH_SIZE={ASR_ALIGN_BATCH_SIZE}")


def test_transcribe_audio_chunks() -> None:
    print("_transcribe_audio:")
    sr = 1000
    step = int(asr_mod._LONG_AUDIO_CHUNK_SECONDS * sr)
    stub = _StubASR()
    out = _transcribe_audio(stub, np.zeros(step * 2 + 50_000, dtype=np.float32),
                            sr, "Russian", False)
    check("650 s wav -> one call per 300 s piece",
          stub.lengths == [step, step, 50_000], repr(stub.lengths))
    check("piece texts joined in order",
          out == f"len{step} len{step} len50000", repr(out))

    stub = _StubASR()
    out = _transcribe_audio(stub, np.zeros(10_000, dtype=np.float32), sr, "Russian", False)
    check("short wav -> single call, unchanged",
          stub.lengths == [10_000] and out == "len10000", repr((stub.lengths, out)))

    stub = _StubASR()
    out = _transcribe_audio(stub, np.zeros(0, dtype=np.float32), sr, "Russian", False)
    check("empty wav -> no call, empty text", stub.lengths == [] and out == "",
          repr((stub.lengths, out)))


def test_load_asr_model_kwargs() -> None:
    print("_load_asr_model:")
    calls: list[dict] = []

    class _FakeQwen3ASRModel:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            calls.append({"args": args, "kwargs": kwargs})
            return SimpleNamespace(device="mps")

    real = asr_mod.Qwen3ASRModel
    asr_mod.Qwen3ASRModel = _FakeQwen3ASRModel
    try:
        model = _load_asr_model(Path("models/Qwen3-ASR-1.7B"), "mps", np.dtype("float32"),
                                verbose=False)
    finally:
        asr_mod.Qwen3ASRModel = real
    check("returns the loaded model", model is not None and getattr(model, "device", None) == "mps")
    check("loads once, no forced aligner", len(calls) == 1 and "forced_aligner" not in calls[0]["kwargs"],
          repr(calls))
    if calls:
        kw = calls[0]["kwargs"]
        check("device/dtype/max_new_tokens forwarded",
              kw.get("device_map") == "mps" and kw.get("dtype") == np.dtype("float32")
              and kw.get("max_new_tokens") == ASR_MAX_NEW_TOKENS, repr(kw))


def main() -> int:
    test_align_batch_size()
    test_transcribe_audio_chunks()
    test_load_asr_model_kwargs()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {', '.join(FAILURES)}")
        return 1
    print("All ASR batch checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

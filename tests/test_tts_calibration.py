#!/usr/bin/env python3
"""Model-free tests for TTS rate calibration sanity bounds.

No models and no GPU: _tts_generate is stubbed to return fixed-duration
clips, so calibrate_chars_per_second can be checked for its two-probe
max and its clamp to 0.8x-1.25x the static per-language estimate (a
single slow probe once measured 7.3 chars/sec for a speaker that
actually speaks at ~16.8, making every slot capacity too tight).

Run: .venv/bin/python tests/test_tts_calibration.py
Exit code is 0 only if every check passed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import vtlib.tts as tts_mod
from vtlib.config import TTS_RATE_PROBE_TEXT

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok  ' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def _calibrate(durations_s: list[float]):
    """Stub _tts_generate to return clips of the given durations, in order."""
    queue = list(durations_s)
    real = tts_mod._tts_generate

    def fake(model, text, speaker, language, ref_audio, use_clone, instruct=None, ref_text=None):  # noqa: ARG001
        dur = queue.pop(0) if queue else durations_s[-1]
        return np.ones(int(24000 * dur), dtype=np.float32), 24000

    tts_mod._tts_generate = fake
    try:
        return tts_mod.calibrate_chars_per_second(None, "Uncle_Fu", "Russian", verbose=False)
    finally:
        tts_mod._tts_generate = real


def test_calibration() -> None:
    print("calibrate_chars_per_second:")
    n_chars = len(TTS_RATE_PROBE_TEXT)  # 143
    # Two probes at 16.8 and 7.3 chars/sec: the faster (real) rate wins.
    check("takes the faster of two probes",
          abs(_calibrate([n_chars / 7.3, n_chars / 16.0]) - 16.0) < 0.01,
          str(_calibrate([n_chars / 7.3, n_chars / 16.0])))
    # Russian static estimate is 13 -> clamp range [10.4, 16.25].
    check("rate above the clamp ceiling is clamped",
          abs(_calibrate([n_chars / 30.0, n_chars / 30.0]) - 16.25) < 0.01,
          str(_calibrate([n_chars / 30.0, n_chars / 30.0])))
    check("rate below the clamp floor is clamped",
          abs(_calibrate([n_chars / 5.0, n_chars / 5.0]) - 10.4) < 0.01,
          str(_calibrate([n_chars / 5.0, n_chars / 5.0])))
    check("rate inside the clamp range passes through",
          abs(_calibrate([n_chars / 13.0, n_chars / 13.0]) - 13.0) < 0.01,
          str(_calibrate([n_chars / 13.0, n_chars / 13.0])))


def main() -> int:
    test_calibration()
    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {', '.join(FAILURES)}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

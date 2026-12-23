#!/usr/bin/env python3
"""Model-free regression tests for the very-high-WPM tempo support.

No models and no GPU. Two layers:

  1. The --max-tempo-shift CLI guards in pipeline.py's parse_args: the ceiling
     moved from 1.0 (x2.0) to 4.0 (x5.0) so the dub can match very fast source
     speech (~500 wpm); negative values are still rejected and the default is
     unchanged (TEMPO_MAX_SHIFT = 0.30).
  2. The placement behavior the guard unlocks: place_dub_units really stretches
     a unit past the old x1.30 ceiling when --max-tempo-shift allows it (and
     still caps at 1 + max_tempo_shift when it does not), and
     classify_unit_fit widens the "stretch" band with the shift, so fewer
     units are flagged "suspect" (re-translated) on fast sources.

Run: .venv/bin/python tests/test_tempo_shift.py
Exit code is 0 only if every check passed.
"""

from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pipeline  # noqa: E402  (imports torch/transformers once; no model is loaded)

from vtlib.config import TEMPO_MAX_SHIFT, PLACEMENT_GAP
from vtlib.translate import classify_unit_fit
from vtlib.track import place_dub_units

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok  ' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def parse(argv: list[str]):
    """Run pipeline.parse_args() with a patched sys.argv.

    Returns (args, exit_code, stderr_text). `args` is None and `exit_code` is the
    SystemExit code when argparse rejects the arguments.
    """
    old_argv = sys.argv
    sys.argv = ["pipeline.py"] + argv
    buf = io.StringIO()
    args = None
    code = 0
    try:
        with contextlib.redirect_stderr(buf):
            args = pipeline.parse_args()
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 0
    finally:
        sys.argv = old_argv
    return args, code, buf.getvalue()


def _sine(seconds: float, sr: int = 24000) -> tuple[np.ndarray, int]:
    t = np.arange(int(seconds * sr)) / sr
    return (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr


def test_cli_guard() -> None:
    print("--max-tempo-shift CLI guard:")
    args, code, err = parse(["input.mkv"])
    check("default parses", code == 0 and args is not None, err.strip()[:120])
    check("default is TEMPO_MAX_SHIFT",
          args is not None and abs(args.max_tempo_shift - TEMPO_MAX_SHIFT) < 1e-9,
          f"default={getattr(args, 'max_tempo_shift', None)}")

    for value in ("0.3", "1.0", "3.0", "3.5", "4.0"):
        args, code, err = parse(["input.mkv", "--max-tempo-shift", value])
        check(f"--max-tempo-shift {value} accepted",
              code == 0 and args is not None and abs(args.max_tempo_shift - float(value)) < 1e-9,
              f"exit={code} {err.strip()[:120]}")

    args, code, err = parse(["input.mkv", "--max-tempo-shift", "4.5"])
    check("--max-tempo-shift 4.5 rejected", code == 2, f"exit={code}")
    check("rejection names the 4.0 ceiling", "<= 4.0" in err, err.strip()[:120])

    args, code, err = parse(["input.mkv", "--max-tempo-shift", "-0.1"])
    check("negative --max-tempo-shift rejected", code == 2, f"exit={code}")
    check("negative rejection names >= 0", ">= 0" in err, err.strip()[:120])


def test_placement_high_shift() -> None:
    print("place_dub_units with a high shift:")
    # A 6 s unit whose slot is ~1.92 s needs x3.125 - far past the old x1.30 cap.
    unit = _sine(6.0)
    starts, ends, next_starts = [0.0], [6.0], [2.0]
    total = 10.0
    avail = max(0.25, next_starts[0] - PLACEMENT_GAP - starts[0])
    need = 6.0 / avail

    _, _, pl = place_dub_units([unit], starts=starts, ends=ends, next_starts=next_starts,
                               total_duration=total, verbose=False, tempo_match=True,
                               max_tempo_shift=3.0)
    check("unit stretches past the old x1.30 ceiling",
          abs(pl[0]["speed"] - need) < 1e-6, f"speed={pl[0]['speed']}, want={need:.4f}")
    check("stretched unit fills its slot",
          abs((pl[0]["end"] - pl[0]["start"]) - avail) < 0.06,
          f"placed={pl[0]['end'] - pl[0]['start']:.3f}s, slot={avail:.3f}s")

    # Same unit, default shift: capped at 1 + TEMPO_MAX_SHIFT, overflows the slot.
    _, _, pl = place_dub_units([unit], starts=starts, ends=ends, next_starts=next_starts,
                               total_duration=total, verbose=False, tempo_match=True)
    cap = 1.0 + TEMPO_MAX_SHIFT
    check("default shift still caps at 1 + TEMPO_MAX_SHIFT",
          abs(pl[0]["speed"] - cap) < 1e-6, f"speed={pl[0]['speed']}, want={cap:.4f}")
    check("capped unit overflows its slot",
          (pl[0]["end"] - pl[0]["start"]) > avail + 0.5,
          f"placed={pl[0]['end'] - pl[0]['start']:.3f}s, slot={avail:.3f}s")


def test_classify_widens_with_shift() -> None:
    print("classify_unit_fit with a high shift:")
    cap = 100.0
    n = 250
    check("default shift: beyond the ceiling -> suspect",
          classify_unit_fit(n, cap, TEMPO_MAX_SHIFT) == "suspect",
          classify_unit_fit(n, cap, TEMPO_MAX_SHIFT))
    check("high shift: same unit -> stretch (no re-translation)",
          classify_unit_fit(n, cap, 3.0) == "stretch",
          classify_unit_fit(n, cap, 3.0))
    check("high shift: still suspect far beyond the ceiling",
          classify_unit_fit(1000, cap, 3.0) == "suspect",
          classify_unit_fit(1000, cap, 3.0))


def main() -> int:
    test_cli_guard()
    test_placement_high_shift()
    test_classify_widens_with_shift()
    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {', '.join(FAILURES)}")
        return 1
    print("All tempo-shift checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
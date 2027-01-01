#!/usr/bin/env python3
"""Model-free regression tests for the very-high-WPM tempo support.

No models and no GPU. Two layers:

  1. The --max-tempo-shift CLI guards in pipeline.py's parse_args: the ceiling
     moved from 1.0 (x2.0) to 4.0 (x5.0) so the dub can match very fast source
     speech (~500 wpm); negative values are still rejected and the default is
     unchanged (TEMPO_MAX_SHIFT = 0.30).
  2. The placement behavior the guard unlocks: place_dub_units really stretches
     a unit past the old x1.30 ceiling when --max-tempo-shift allows it (and
     still caps at 1 + max_tempo_shift when it does not), the catch-up cap
     applies once a pushed unit exceeds the drift budget, the no-drop ratchet
     keeps every unit inside the media on very fast sources (the benchmark's
     500 wpm tier), and classify_unit_fit widens the "stretch" band with the
     shift, so fewer units are flagged "suspect" (re-translated) on fast sources.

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

from vtlib.config import (TEMPO_MAX_SHIFT, PLACEMENT_GAP, PLACEMENT_MAX_DRIFT,
                          PLACEMENT_HARD_MAX_SPEEDUP, PLACEMENT_TAIL_MAX_SPEEDUP)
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


def test_no_drop_ratchet() -> None:
    print("place_dub_units keeps every unit inside the media (no-drop ratchet):")
    # Geometry of the speech-rate benchmark's 500 wpm tier (units 13-17 of
    # tests/test_speech_rate.mkv): five units whose natural dub audio needs
    # ~x1.9-3.6 to fit the source window, at the default x1.30 cap. The old
    # placement pushed the last three past the 72.02 s media end and dropped
    # them (24% of the dub silent, drift up to 9.2 s, final-track coverage 64%).
    nat = [10.62, 8.03, 7.31, 4.83, 4.18]
    starts = [59.68, 62.72, 64.97, 68.16, 69.76]
    ends = [62.64, 64.92, 68.08, 69.60, 71.44]
    next_starts = [62.72, 64.97, 68.16, 69.76, 72.02]
    total = 72.02
    units = [_sine(d) for d in nat]
    _, _, pl = place_dub_units(units, starts=starts, ends=ends, next_starts=next_starts,
                               total_duration=total, verbose=False, tempo_match=True,
                               allow_extreme_tempo=True)
    dropped = [i for i, p in enumerate(pl) if p["end"] <= p["start"]]
    check("no unit is dropped", not dropped, f"dropped={dropped}")
    check("speeds stay within the tail ceiling",
          all(p["speed"] <= PLACEMENT_TAIL_MAX_SPEEDUP + 1e-6 for p in pl),
          f"max speed={max(p['speed'] for p in pl):.2f}")
    check("drift stays bounded (< 2 s; was up to 9.2 s)",
          max(p["drift"] for p in pl) < 2.0, f"max drift={max(p['drift'] for p in pl):.2f}s")
    check("almost nothing is truncated at the end",
          sum(p["cut"] for p in pl) < 0.5, f"cut={sum(p['cut'] for p in pl):.2f}s")
    check("every unit plays inside the media",
          all(p["end"] - p["cut"] <= total + 0.05 for p in pl),
          f"last end={pl[-1]['end']:.2f}s, media={total}s")

    # By default (no --allow-extreme-tempo) the dropped-unit ratchet still runs:
    # the same geometry must keep every unit inside the media, bounded by the
    # tail ceiling (but the catch-up cap stays clamped to the plain cap).
    _, _, pl_default = place_dub_units(units, starts=starts, ends=ends, next_starts=next_starts,
                                      total_duration=total, verbose=False, tempo_match=True)
    dropped_default = [i for i, p in enumerate(pl_default) if p["end"] <= p["start"]]
    check("default: no unit is dropped", not dropped_default, f"dropped={dropped_default}")
    check("default: speeds stay within the tail ceiling",
          all(p["speed"] <= PLACEMENT_TAIL_MAX_SPEEDUP + 1e-6 for p in pl_default),
          f"max speed={max(p['speed'] for p in pl_default):.2f}")
    check("default: drift stays bounded (< 2 s)",
          max(p["drift"] for p in pl_default) < 2.0, f"max drift={max(p['drift'] for p in pl_default):.2f}s")
    check("default: almost nothing is truncated at the end",
          sum(p["cut"] for p in pl_default) < 0.5, f"cut={sum(p['cut'] for p in pl_default):.2f}s")

    # The same geometry with tempo matching off must not crash and must place
    # every unit that starts inside the media (natural speed, truncation allowed).
    _, _, pl_nat = place_dub_units(units, starts=starts, ends=ends, next_starts=next_starts,
                                   total_duration=total, verbose=False, tempo_match=False)
    check("tempo match off: units at natural speed",
          all(abs(p["speed"] - 1.0) < 1e-9 for p in pl_nat),
          f"speeds={[p['speed'] for p in pl_nat]}")


def test_truncation_ratchet_default() -> None:
    print("place_dub_units truncation ratchet runs by default:")
    # A 10 s unit starting inside a 6 s media: at the plain x1.30 cap it is
    # truncated (placed 7.69 s) but not dropped. By default the cap is
    # ratcheted up until the unit fits inside the media, bounded by the tail
    # ceiling (the full-pipeline tail: no drops, only truncation, still
    # drifted +6.39 s and cut 3.63 s at the plain cap).
    unit = [_sine(10.0)]
    _, _, pl = place_dub_units(unit, starts=[0.0], ends=[6.0], next_starts=[6.0],
                              total_duration=6.0, verbose=False, tempo_match=True)
    check("default: ratcheted inside the media", pl[0]["cut"] < 1e-6,
          f"cut={pl[0]['cut']:.2f}s")
    check("default: speed within the tail ceiling",
          pl[0]["speed"] <= PLACEMENT_TAIL_MAX_SPEEDUP + 1e-6,
          f"speed={pl[0]['speed']:.3f}")
    _, _, pl_extreme = place_dub_units(unit, starts=[0.0], ends=[6.0], next_starts=[6.0],
                                      total_duration=6.0, verbose=False, tempo_match=True,
                                      allow_extreme_tempo=True)
    check("extreme: also ratcheted inside the media", pl_extreme[0]["cut"] < 1e-6,
          f"cut={pl_extreme[0]['cut']:.2f}s")
    # Exact ratchet step: need x1.689, so 1.30 -> 1.55 still truncates and
    # the 1.80 cap fits, with the applied speed equal to the exact need.
    check("default: ratchet stops at the first fitting 0.25 step",
          abs(pl[0]["speed"] - 10.0 / (6.0 - PLACEMENT_GAP)) < 1e-9,
          f"speed={pl[0]['speed']:.4f}")
    # A ceiling below the need exhausts the ratchet: speed caps at the ceiling
    # and the tail is truncated rather than crushed past it.
    _, _, pl_low = place_dub_units(unit, starts=[0.0], ends=[6.0], next_starts=[6.0],
                                  total_duration=6.0, verbose=False, tempo_match=True,
                                  tail_max_speedup=1.55)
    check("low ceiling: ratchet stops at the ceiling",
          abs(pl_low[0]["speed"] - 1.55) < 1e-9, f"speed={pl_low[0]['speed']:.3f}")
    check("low ceiling: tail still truncated", pl_low[0]["cut"] > 0.3,
          f"cut={pl_low[0]['cut']:.2f}s")
    # A ceiling just above the need fits at the exact need.
    _, _, pl_180 = place_dub_units(unit, starts=[0.0], ends=[6.0], next_starts=[6.0],
                                  total_duration=6.0, verbose=False, tempo_match=True,
                                  tail_max_speedup=1.80)
    check("1.80 ceiling fits at the exact need",
          abs(pl_180[0]["speed"] - 10.0 / (6.0 - PLACEMENT_GAP)) < 1e-9
          and pl_180[0]["cut"] < 1e-6, f"speed={pl_180[0]['speed']:.4f}")
    # Without tempo matching there is no ratchet at all.
    _, _, pl_nat = place_dub_units(unit, starts=[0.0], ends=[6.0], next_starts=[6.0],
                                   total_duration=6.0, verbose=False, tempo_match=False)
    check("tempo match off: no ratchet", abs(pl_nat[0]["speed"] - 1.0) < 1e-9
          and pl_nat[0]["cut"] > 0.5, f"speed={pl_nat[0]['speed']:.3f} cut={pl_nat[0]['cut']:.2f}s")
    # Nothing lost at the plain cap: no ratchet, natural speed, no ratchet log.
    import contextlib, io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        _, _, pl_ok = place_dub_units([_sine(2.0)], starts=[0.0], ends=[10.0],
                                      next_starts=[10.0], total_duration=10.0,
                                      verbose=True, tempo_match=True)
    check("nothing lost: no ratchet, natural speed",
          abs(pl_ok[0]["speed"] - 1.0) < 1e-9 and pl_ok[0]["cut"] < 1e-9
          and "ratcheted" not in buf.getvalue(),
          f"speed={pl_ok[0]['speed']:.3f} cut={pl_ok[0]['cut']:.2f}s out={buf.getvalue()!r}")
    # Exhausted ceiling: the still-truncated warning is emitted.
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        _, _, _ = place_dub_units(unit, starts=[0.0], ends=[6.0], next_starts=[6.0],
                                  total_duration=6.0, verbose=True, tempo_match=True,
                                  tail_max_speedup=1.55)
    check("exhausted ceiling warns about truncation",
          "still runs past the end of the media" in buf.getvalue(),
          f"out={buf.getvalue()!r}")


def test_placements_json_serializable() -> None:
    print("place_dub_units placements stay JSON-serializable (np.float64 inputs):")
    import json
    units = [_sine(3.0), _sine(2.0)]
    _, _, pl = place_dub_units(
        units, starts=[np.float64(0.0), np.float64(2.0)],
        ends=[np.float64(3.0), np.float64(4.0)],
        next_starts=[np.float64(2.0), np.float64(10.0)],
        total_duration=10.0, verbose=False, tempo_match=True)
    try:
        json.dumps(pl)
        ok = True
    except TypeError:
        ok = False
    check("placements dump to JSON", ok)
    check("placement values are native Python scalars",
          all(type(p[k]) in (int, float) for p in pl
              for k in ("start", "end", "speed", "natural", "drift", "cut")),
          f"{[(type(p[k]).__name__ for k in ('start', 'end', 'speed')) for p in pl]}")


def test_strict_qa_gate() -> None:
    print("_strict_qa_failed:")
    args, code, err = parse(["input.mkv", "--strict-qa"])
    check("strict parses", code == 0 and args is not None and args.strict_qa, err.strip()[:120])
    check("strict + no verification gate -> failed", pipeline._strict_qa_failed(args, None))
    check("strict + passed gate -> ok", not pipeline._strict_qa_failed(args, {"passed": True}))
    check("strict + failed gate -> failed", pipeline._strict_qa_failed(args, {"passed": False}))
    args, code, _ = parse(["input.mkv"])
    check("non-strict + no verification gate -> ok",
          code == 0 and args is not None and not pipeline._strict_qa_failed(args, None))


def test_catchup_after_push() -> None:
    print("place_dub_units catch-up cap when a pushed unit exceeds the drift budget:")
    # Unit 1 overflows its slot and pushes unit 2 past PLACEMENT_MAX_DRIFT; unit 2
    # then needs more than the plain cap, so the catch-up cap (above the plain cap)
    # applies. The old code capped catch-up at max(hard, plain) with hard < plain,
    # making the mechanism dead: unit 2 stayed at the plain x1.30.
    nat = [4.0, 4.5]
    starts = [0.0, 2.0]
    ends = [3.0, 5.0]
    next_starts = [2.0, 6.0]
    total = 10.0
    units = [_sine(d) for d in nat]
    _, _, pl = place_dub_units(units, starts=starts, ends=ends, next_starts=next_starts,
                               total_duration=total, verbose=False, tempo_match=True,
                               allow_extreme_tempo=True)
    check("overflowing first unit capped at the plain speed",
          abs(pl[0]["speed"] - (1.0 + TEMPO_MAX_SHIFT)) < 1e-6, f"speed={pl[0]['speed']:.3f}")
    check("pushed second unit's drift exceeds the budget",
          pl[1]["drift"] > PLACEMENT_MAX_DRIFT, f"drift={pl[1]['drift']:.2f}s")
    check("pushed second unit speeds up to the catch-up cap",
          abs(pl[1]["speed"] - PLACEMENT_HARD_MAX_SPEEDUP) < 1e-6,
          f"speed={pl[1]['speed']:.3f}, want={PLACEMENT_HARD_MAX_SPEEDUP:.3f}")
    # Without --allow-extreme-tempo the catch-up cap is clamped to the plain cap.
    _, _, pl_default = place_dub_units(units, starts=starts, ends=ends, next_starts=next_starts,
                                      total_duration=total, verbose=False, tempo_match=True)
    check("default: catch-up clamped to the plain cap",
          abs(pl_default[1]["speed"] - (1.0 + TEMPO_MAX_SHIFT)) < 1e-6,
          f"speed={pl_default[1]['speed']:.3f}, want={1.0 + TEMPO_MAX_SHIFT:.3f}")


def test_crushed_warning() -> None:
    print("place_dub_units crushed warning past the hard cap:")
    unit = [_sine(10.0)]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        _, _, pl = place_dub_units(unit, starts=[0.0], ends=[6.0], next_starts=[6.0],
                                   total_duration=6.0, verbose=True, tempo_match=True)
    out = buf.getvalue()
    check("ratcheted past hard cap warns crushed",
          pl[0]["speed"] > PLACEMENT_HARD_MAX_SPEEDUP and "crushed" in out.lower()
          and f"x{PLACEMENT_HARD_MAX_SPEEDUP:.2f}" in out,
          f"speed={pl[0]['speed']:.3f} out={out!r}")
    # Exhausted ceiling (no successful ratchet): truncation warning only.
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        place_dub_units(unit, starts=[0.0], ends=[6.0], next_starts=[6.0],
                        total_duration=6.0, verbose=True, tempo_match=True,
                        tail_max_speedup=1.55)
    check("exhausted ceiling does not claim crushed",
          "crushed" not in buf.getvalue().lower(), f"out={buf.getvalue()!r}")


def main() -> int:
    test_cli_guard()
    test_placement_high_shift()
    test_no_drop_ratchet()
    test_truncation_ratchet_default()
    test_crushed_warning()
    test_placements_json_serializable()
    test_strict_qa_gate()
    test_catchup_after_push()
    test_classify_widens_with_shift()
    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {', '.join(FAILURES)}")
        return 1
    print("All tempo-shift checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
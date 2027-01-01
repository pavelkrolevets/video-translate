#!/usr/bin/env python3
"""Model-free tests for steady delivery: pitch-level normalization at
placement and the single neutral delivery instruct.

Run: .venv/bin/python tests/test_steady_delivery.py
Exit code is 0 only if every check passed.
"""

from __future__ import annotations

import contextlib
import io
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

import pipeline  # noqa: E402
from vtlib import qa  # noqa: E402
from vtlib.config import QUESTION_INSTRUCT  # noqa: E402
from vtlib.track import _median_f0, normalize_unit_pitch, place_dub_units  # noqa: E402

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok  ' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def _tone(freq: float, dur: float = 1.0, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(dur * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _semitone_diff(a: float, b: float) -> float:
    return abs(12.0 * math.log2(a / b))


def test_pitch_normalization() -> None:
    print("pitch normalization toward the track median:")
    sr = 16000
    low, mid, high = _tone(130), _tone(144), _tone(160)
    m_low, m_mid, m_high = _median_f0(low, sr), _median_f0(mid, sr), _median_f0(high, sr)
    check("median F0 estimated for tones",
          all(m and abs(m - f) < 2.0 for m, f in ((m_low, 130), (m_mid, 144), (m_high, 160))),
          f"{m_low} {m_mid} {m_high}")
    out, shifts = normalize_unit_pitch([low, mid, high], sr, verbose=False)
    check("durations preserved by pitch shift",
          all(len(o) == len(w) for o, w in zip(out, (low, mid, high))))
    check("median unit left alone", shifts[1] == 0.0, str(shifts))
    check("deviant units shifted toward the median",
          shifts[0] > 1.0 and shifts[2] < -1.0, str(shifts))
    after = [_median_f0(o, sr) for o in out]
    check("post-shift medians within 0.75 semitones of each other",
          all(a and b and _semitone_diff(a, b) < 0.75
              for a, b in ((after[0], after[1]), (after[1], after[2]), (after[0], after[2]))),
          str(after))
    # A single unit (or all-silent input) must be a no-op, not a crash.
    out1, shifts1 = normalize_unit_pitch([low], sr, verbose=False)
    check("single unit is a no-op", shifts1 == [0.0] and out1[0] is low)
    out2, shifts2 = normalize_unit_pitch([np.zeros(16000, dtype=np.float32)], sr,
                                         verbose=False)
    check("silent unit is a no-op", shifts2 == [0.0] and len(out2) == 1)


def test_place_dub_units_normalize_pitch() -> None:
    print("place_dub_units(normalize_pitch=True):")
    sr = 16000
    audios = [(_tone(130), sr), (_tone(144), sr), (_tone(160), sr)]
    track, out_sr, placements = place_dub_units(
        audios, [0.0, 1.2, 2.4], [1.0, 2.2, 3.4], [1.2, 2.4, 3.6], 3.6,
        verbose=False, normalize_pitch=True)
    check("track length is the total duration", out_sr == sr and len(track) == int(3.6 * sr))
    check("placements record pitch shifts",
          placements[0]["pitch_shift"] > 1.0 and placements[1]["pitch_shift"] == 0.0
          and placements[2]["pitch_shift"] < -1.0, repr(placements))
    # Same call without normalization records zero shifts.
    _, _, plain = place_dub_units(audios, [0.0, 1.2, 2.4], [1.0, 2.2, 3.4],
                                  [1.2, 2.4, 3.6], 3.6, verbose=False)
    check("normalize_pitch=False records zero shifts",
          all(p["pitch_shift"] == 0.0 for p in plain), repr(plain))


def test_steady_instructs() -> None:
    print("steady delivery: one neutral instruct for questions too:")
    SR = 100
    texts = ["Hello there.", "Is this right?"]
    sources = ["Hello there.", "Is this right?"]
    for steady, want in ((True, ["", ""]), (False, ["", QUESTION_INSTRUCT])):
        calls: list[list[str]] = []

        def fake_synthesize(model, texts_, speaker_, language, ref_audio=None, **k):
            calls.append(list(k.get("instructs") or []))
            if k.get("phrase_timings") is not None:
                k["phrase_timings"][:] = [None] * len(texts_)
            return [(np.zeros(10, dtype=np.float32), SR) for _ in texts_]

        real = (qa._load_tts_model, qa.synthesize_units)
        qa._load_tts_model = lambda *a, **k: object()  # noqa: ARG005
        qa.synthesize_units = fake_synthesize
        try:
            qa.step_speech_qa(list(texts), list(sources), ("English", "Russian"),
                              "Ryan", None, Path("unused"), Path("unused"),
                              (Path("a"), Path("b")), "cpu", None, False,
                              slots=[10.0, 10.0], verify=False,
                              steady_delivery=steady)
        finally:
            qa._load_tts_model, qa.synthesize_units = real
        check(f"steady_delivery={steady}: instructs are {want}",
              calls and calls[0] == want, repr(calls))


def test_cli_flag() -> None:
    print("CLI flag:")
    for argv, want in ((["in.mkv"], False), (["in.mkv", "--no-steady-delivery"], True)):
        old = sys.argv
        sys.argv = ["pipeline.py"] + argv
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                args = pipeline.parse_args()
        finally:
            sys.argv = old
        check(f"{argv}: no_steady_delivery == {want}",
              args.no_steady_delivery is want)


def main() -> int:
    test_pitch_normalization()
    test_place_dub_units_normalize_pitch()
    test_steady_instructs()
    test_cli_flag()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED: {FAILURES}")
        return 1
    print("All steady-delivery checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

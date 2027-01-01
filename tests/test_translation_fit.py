#!/usr/bin/env python3
"""Model-free unit tests for the full-context translation and fit machinery.

No models load and no GPU is touched; everything here is pure logic or signal
math, so the suite can run even when the device memory is tight.

Covers:
  - _parse_numbered_translation: clean output, bold markers, wrapped
    continuations, missing / duplicated / out-of-range indices, empty
    segments, preamble
  - _scan_numbered_translation: the salvage parser behind it
  - translate_full_context: the parse-failure recovery (salvage what parsed,
    re-ask only for the missing segments, per-chunk fallback only for what
    remains) against a scripted stub generator
  - _split_full_context_windows: window packing and oversize single chunks
  - classify_unit_fit: fits / stretch / suspect boundaries
  - place_dub_units: a short unit is never slowed down (the silence in the
    slot is the pause), a long unit is stretched up to the cap, overflow
    pushes the next unit instead of overwriting it

Run: .venv/bin/python tests/test_translation_fit.py
Exit code is 0 only if every check passed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import vtlib.translate as tr
from vtlib.translate import (_parse_numbered_translation, _retry_translation_messages,
                             _scan_numbered_translation,
                             _split_full_context_windows, _suspect_reroll_acceptable,
                             _translation_messages, classify_unit_fit)
from vtlib.track import place_dub_units
from vtlib.config import (FULL_CONTEXT_WINDOW_CHARS, ALIGN_OVER_MARGIN, TEMPO_MAX_SHIFT,
                          PLACEMENT_GAP, SUSPECT_LENGTH_FACTOR)

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok  ' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def test_parser() -> None:
    print("_parse_numbered_translation:")
    check("clean two-segment output",
          _parse_numbered_translation("1: Privet\n2: Mir", 2) == {1: "Privet", 2: "Mir"},
          repr(_parse_numbered_translation("1: Privet\n2: Mir", 2)))
    check("bold markers + wrapped continuation",
          _parse_numbered_translation("**1:** Privet\ncontinued here", 1) == {1: "Privet continued here"},
          repr(_parse_numbered_translation("**1:** Privet\ncontinued here", 1)))
    check("dot and paren separators",
          _parse_numbered_translation("1. A\n2) B", 2) == {1: "A", 2: "B"})
    check("bracketed index",
          _parse_numbered_translation("[1]: A\n[2]: B", 2) == {1: "A", 2: "B"})
    check("bare bracketed index (mirrors input numbering)",
          _parse_numbered_translation("[1] A\n[2] B", 2) == {1: "A", 2: "B"})
    check("bare bracketed one-line output",
          _parse_numbered_translation("[1] A [2] B", 2) == {1: "A", 2: "B"})
    check("missing index -> None", _parse_numbered_translation("1: a\n3: b", 2) is None)
    check("duplicated index -> None", _parse_numbered_translation("1: a\n1: b\n2: c", 2) is None)
    check("out-of-range index -> None", _parse_numbered_translation("1: a\n2: b\n7: c", 2) is None)
    check("empty segment -> None", _parse_numbered_translation("1: a\n2:", 2) is None)
    check("preamble before the first number is ignored",
          _parse_numbered_translation("Here you go:\n1: a", 1) == {1: "a"})
    check("empty output -> None", _parse_numbered_translation("", 1) is None)
    check("all segments on one line",
          _parse_numbered_translation("1: Privet 2: Mir 3: Spasibo", 3)
          == {1: "Privet", 2: "Mir", 3: "Spasibo"},
          repr(_parse_numbered_translation("1: Privet 2: Mir 3: Spasibo", 3)))
    check("one-line output with wrapped continuation",
          _parse_numbered_translation("1: Privet 2: Mir\ncontinued here", 2)
          == {1: "Privet", 2: "Mir continued here"})


def test_scan_parser() -> None:
    print("_scan_numbered_translation (salvage):")
    check("clean output -> everything parsed, nothing missing",
          _scan_numbered_translation("1: Privet\n2: Mir", 2) == ({1: "Privet", 2: "Mir"}, []))
    parsed, missing = _scan_numbered_translation("1: Privet\n3: Mir", 2)
    check("missing index -> salvaged + missing list", parsed == {1: "Privet"} and missing == [2],
          f"{parsed!r} {missing!r}")
    parsed, missing = _scan_numbered_translation("1: a\n1: b\n2: c", 2)
    check("duplicated index -> first kept, chain continues after garbage",
          parsed == {1: "a", 2: "c"} and missing == [], f"{parsed!r} {missing!r}")
    parsed, missing = _scan_numbered_translation("1: a\n7: c\norphan line", 1)
    check("out-of-range index dropped, following continuation orphaned",
          parsed == {1: "a"} and missing == [], f"{parsed!r} {missing!r}")
    parsed, missing = _scan_numbered_translation("1: a\n2:", 2)
    check("empty segment -> missing", parsed == {1: "a"} and missing == [2],
          f"{parsed!r} {missing!r}")
    parsed, missing = _scan_numbered_translation("1: Privet\ncontinued here", 1)
    check("wrapped continuation attaches to the last good segment",
          parsed == {1: "Privet continued here"} and missing == [], f"{parsed!r} {missing!r}")
    parsed, missing = _scan_numbered_translation("1:\nmore text", 1)
    check("empty segment filled by its continuation",
          parsed == {1: "more text"} and missing == [], f"{parsed!r} {missing!r}")
    check("empty output -> nothing parsed, all missing",
          _scan_numbered_translation("", 2) == ({}, [1, 2]))
    check("one-line output salvaged whole",
          _scan_numbered_translation("1: Privet 2: Mir", 2) == ({1: "Privet", 2: "Mir"}, []))
    # The salvager must never disagree with the strict parser on what is complete.
    for raw, n in [("1: a\n2: b", 2), ("**1:** a\nb", 1), ("1. a\n2) b", 2),
                   ("[1]: a\n[2]: b", 2), ("Here you go:\n1: a", 1)]:
        parsed, missing = _scan_numbered_translation(raw, n)
        strict = _parse_numbered_translation(raw, n)
        check(f"agrees with strict parser on {raw!r}",
              (not missing and strict == parsed) or (strict is None and missing),
              f"strict={strict!r} scan={parsed!r}/{missing!r}")


class _StubTokenizer:
    """translate_full_context only reaches the tokenizer through _generate,
    which the salvage tests stub; this is just a safe placeholder."""
    def apply_chat_template(self, messages, **kwargs):  # noqa: ARG002
        return " ".join(m["content"] for m in messages)


def _run_window(script: list[str]) -> tuple[list[str], int]:
    """Run translate_full_context on 3 chunks with _generate returning `script`
    in call order; returns (translations, number of generate calls)."""
    import vtlib.translate as tmod
    real_generate = tmod._generate
    calls = {"n": 0}

    def fake_generate(model, tok, messages, device, max_new_tokens,
                      temperature=None, top_p=None):  # noqa: ARG001
        out = script[calls["n"]]
        calls["n"] += 1
        return out

    tmod._generate = fake_generate
    try:
        out = tmod.translate_full_context(None, _StubTokenizer(),
                                          ["aaa", "bbb", "ccc"], "cpu", False,
                                          "English", "Russian")
    finally:
        tmod._generate = real_generate
    return out, calls["n"]


def test_window_salvage() -> None:
    print("translate_full_context recovery:")
    out, n = _run_window(["1: alpha\n2: beta\n3: gamma"])
    check("clean window -> one call, all segments",
          out == ["alpha", "beta", "gamma"] and n == 1, f"{out!r} calls={n}")

    # Both attempts broken but complementary: salvage covers everything, so the
    # old code's per-chunk fallback (3 extra calls) never runs. The format-
    # repair attempt (3rd call) also fails here, so salvage does the work.
    out, n = _run_window(["1: alpha\n3: gamma", "2: beta", "2: beta"])
    check("complementary broken attempts -> salvaged in 3 calls",
          out == ["alpha", "beta", "gamma"] and n == 3, f"{out!r} calls={n}")

    # One segment stays missing: one targeted window re-ask fills it
    # (the format-repair attempt, 3rd call, also fails here).
    out, n = _run_window(["1: alpha\n3: gamma", "1: ALPHA", "1: ALPHA", "1: beta"])
    check("targeted re-ask fills the gap in 4 calls",
          out == ["alpha", "beta", "gamma"] and n == 4, f"{out!r} calls={n}")

    # The re-ask fails too: per-chunk fallback runs for the one missing segment
    # only (the salvaged segments are kept, not re-translated).
    out, n = _run_window(["1: alpha\n3: gamma", "1: ALPHA", "1: ALPHA", "1:", "BETA-per-chunk"])
    check("still-missing segment translated individually, others salvaged",
          out == ["alpha", "BETA-per-chunk", "gamma"] and n == 5, f"{out!r} calls={n}")

    # Both generations return good prose without numbering: the format-repair
    # pass re-emits it numbered and no per-chunk fallback runs.
    out, n = _run_window(["alpha beta gamma", "alpha beta gamma",
                          "1: alpha\n2: beta\n3: gamma"])
    check("unnumbered prose recovered by the format-repair pass in 3 calls",
          out == ["alpha", "beta", "gamma"] and n == 3, f"{out!r} calls={n}")


def test_windows() -> None:
    print("_split_full_context_windows:")
    chunks = ["a" * 100, "b" * 100, "c" * (FULL_CONTEXT_WINDOW_CHARS - 10),
              "d" * 50, "e" * (FULL_CONTEXT_WINDOW_CHARS + 500)]
    wins = _split_full_context_windows(chunks)
    check("contiguous coverage",
          [i for a, b in wins for i in range(a, b)] == list(range(len(chunks))), repr(wins))
    ok = all(sum(len(chunks[i]) for i in range(a, b)) + (b - a - 1) <= FULL_CONTEXT_WINDOW_CHARS
             for a, b in wins if b - a > 1)
    check("multi-chunk windows respect the char limit", ok, repr(wins))
    check("oversize chunk gets its own window", (4, 5) in wins, repr(wins))
    check("single small chunk -> one window",
          _split_full_context_windows(["abc"]) == [(0, 1)])


def test_classify() -> None:
    print("classify_unit_fit:")
    cap = 100.0
    ceiling = cap * (1.0 + TEMPO_MAX_SHIFT) * ALIGN_OVER_MARGIN
    check("under capacity -> fits", classify_unit_fit(int(cap), cap, TEMPO_MAX_SHIFT) == "fits")
    check("over capacity, within ceiling -> stretch",
          classify_unit_fit(int(cap) + 1, cap, TEMPO_MAX_SHIFT) == "stretch")
    check("beyond ceiling -> suspect",
          classify_unit_fit(int(ceiling) + 1, cap, TEMPO_MAX_SHIFT) == "suspect",
          f"ceiling={ceiling:.1f}")
    check("no tempo match: slight overflow -> stretch (push covers it)",
          classify_unit_fit(int(cap) + 1, cap, 0.0) == "stretch")
    check("no tempo match: past the margin -> suspect",
          classify_unit_fit(int(cap * ALIGN_OVER_MARGIN) + 1, cap, 0.0) == "suspect")
    check("zero capacity (no slot info) -> fits",
          classify_unit_fit(500, 0.0, TEMPO_MAX_SHIFT) == "fits")


def _sine(seconds: float, sr: int = 24000) -> tuple[np.ndarray, int]:
    t = np.arange(int(seconds * sr)) / sr
    return (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr


def test_length_target_prompt() -> None:
    print("_translation_messages length target (suspect re-rolls):")
    plain = _translation_messages("Hello world", [], {}, "English", "Russian")
    check("no length rule without a target",
          "at most" not in plain[0]["content"] and "at most" not in plain[1]["content"])
    targeted = _translation_messages("Hello world", [], {}, "English", "Russian",
                                     length_target=42)
    check("system prompt carries the character budget",
          "at most 42 characters" in targeted[0]["content"])
    check("user prompt carries the character budget",
          "Aim for at most 42 characters." in targeted[1]["content"])
    check("suspect target factor is 1.3x capacity", SUSPECT_LENGTH_FACTOR == 1.3)

    print("_retry_translation_messages length target (track-QA retries):")
    plain = _retry_translation_messages("Hello world", "English", "Russian", "heard wrong")
    check("retry: no length rule without a target",
          "at most" not in plain[0]["content"] and "at most" not in plain[1]["content"])
    targeted = _retry_translation_messages("Hello world", "English", "Russian", "heard wrong",
                                           length_target=37)
    check("retry: system prompt carries the fitted-line budget",
          "at most 37 characters" in targeted[0]["content"])
    check("retry: user prompt carries the fitted-line budget",
          "Aim for at most 37 characters." in targeted[1]["content"])


def test_suspect_reroll_acceptance() -> None:
    print("_suspect_reroll_acceptable:")
    real_sim = tr._embedding_similarity
    # Scripted embedder: similarity by candidate text, so the gate's
    # non-inferiority branch can be exercised without a model.
    sims = {"short": 0.90, "original long line": 0.85, "longer still": 0.99,
            "worse short": 0.50, "shorter fixed": 0.10}
    try:
        tr._embedding_similarity = lambda a, b, device="cpu": sims.get(b)  # noqa: ARG001
        src = "Hello there, friend"  # no numbers / pinned terms: violations are []
        check("shorter + non-inferior accepted",
              _suspect_reroll_acceptable(src, "original long line", "short", {}, "cpu"))
        check("longer rejected even with better embedding",
              not _suspect_reroll_acceptable(src, "short", "longer still", {}, "cpu"))
        check("equal length rejected even with equal violations",
              not _suspect_reroll_acceptable(src, "short", "short", {}, "cpu"))
        check("shorter + inferior embedding rejected",
              not _suspect_reroll_acceptable(src, "original long line", "worse short", {}, "cpu"))
        sims["nearly as good"] = 0.84
        check("shorter + embedding within tolerance accepted",
              _suspect_reroll_acceptable(src, "original long line", "nearly as good", {}, "cpu"))
        check("empty candidate rejected",
              not _suspect_reroll_acceptable(src, "original long line", "   ", {}, "cpu"))
        # Number fix: fewer violations wins even with a much worse embedding.
        tr._embedding_similarity = lambda a, b, device="cpu": 0.10  # noqa: ARG001
        check("shorter + fewer violations accepted despite embedding",
              _suspect_reroll_acceptable("It costs 42", "It costs 24 dollars", "42", {}, "cpu"))
        check("shorter + more violations rejected",
              not _suspect_reroll_acceptable("It costs 42", "42 dollars", "24", {}, "cpu"))
    finally:
        tr._embedding_similarity = real_sim


def test_slot_budgets() -> None:
    print("_slot_length_target / _full_context_messages budgets:")
    check("capacity below source length gets a budget (floored at 20)",
          tr._slot_length_target("Hello there, friend", 10.0) == 20
          and tr._slot_length_target("Hello there, friend", 18.0) == int(18.0 * 1.3))
    check("capacity above source length gets no budget",
          tr._slot_length_target("Hi", 35.0) is None)
    check("zero capacity gets no budget", tr._slot_length_target("Hello", 0.0) is None)
    msgs = tr._full_context_messages(
        ["A long source segment here", "Hi"], [], {}, "English", "Russian",
        budgets=[45, None])
    user = msgs[1]["content"]
    check("tight segment is marked with its budget",
          "[1] (max 45 chars) A long source segment here" in user)
    check("unmarked segment carries no budget", "[2] Hi" in user)
    check("budget rule is stated in the system prompt",
          "Segments marked (max N chars)" in msgs[0]["content"])
    plain = tr._full_context_messages(["Hi"], [], {}, "English", "Russian")
    check("no budget rule without budgets",
          "Segments marked" not in plain[0]["content"])


def test_placement() -> None:
    print("place_dub_units:")
    short = _sine(2.0)
    long5 = _sine(5.0)
    long8 = _sine(8.0)

    # 1) Short unit with a 6 s window: never slowed down - the silence is the pause.
    _, _, pl = place_dub_units([short], starts=[0.0], ends=[6.0], next_starts=[6.0],
                               total_duration=10.0, verbose=False, tempo_match=True)
    check("short unit keeps natural speed", abs(pl[0]["speed"] - 1.0) < 1e-6, f"speed={pl[0]['speed']}")
    check("short unit is not stretched to fill", abs((pl[0]["end"] - pl[0]["start"]) - 2.0) < 0.05,
          f"placed={pl[0]['end'] - pl[0]['start']:.3f}s")

    # 2) Long unit within the cap: stretched to fit its slot exactly.
    avail = 4.0 - PLACEMENT_GAP
    _, _, pl = place_dub_units([long5], starts=[0.0], ends=[5.0], next_starts=[4.0],
                               total_duration=10.0, verbose=False, tempo_match=True)
    want = 5.0 / avail
    check("long unit speed-up target", abs(pl[0]["speed"] - min(want, 1.0 + TEMPO_MAX_SHIFT)) < 1e-6,
          f"speed={pl[0]['speed']}, want={min(want, 1.0 + TEMPO_MAX_SHIFT):.4f}")
    check("long unit placed inside its slot",
          abs((pl[0]["end"] - pl[0]["start"]) - 5.0 / pl[0]["speed"]) < 0.06,
          f"placed={pl[0]['end'] - pl[0]['start']:.3f}s")

    # 3) Overflow beyond the cap: the speed-up is capped, the unit keeps the rest.
    _, _, pl = place_dub_units([long8], starts=[0.0], ends=[8.0], next_starts=[4.0],
                               total_duration=12.0, verbose=False, tempo_match=True)
    check("speed-up capped at 1 + max_tempo_shift",
          abs(pl[0]["speed"] - (1.0 + TEMPO_MAX_SHIFT)) < 1e-6, f"speed={pl[0]['speed']}")

    # 4) Without tempo matching an overlapping unit pushes instead of overwriting.
    u0 = _sine(3.0)
    u1 = _sine(1.0)
    track, out_sr, pl = place_dub_units([u0, u1], starts=[0.0, 2.0], ends=[3.0, 3.0],
                                        next_starts=[9.0, 9.0], total_duration=10.0,
                                        verbose=False, tempo_match=False)
    check("overlapping unit is pushed", abs(pl[1]["start"] - (3.0 + PLACEMENT_GAP)) < 0.01,
          f"start={pl[1]['start']:.3f}")
    check("push recorded as drift", abs(pl[1]["drift"] - (1.0 + PLACEMENT_GAP)) < 0.01,
          f"drift={pl[1]['drift']:.3f}")
    check("track spans the media", len(track) == int(round(10.0 * out_sr)), f"len={len(track)}")


def main() -> int:
    test_parser()
    test_scan_parser()
    test_window_salvage()
    test_windows()
    test_classify()
    test_length_target_prompt()
    test_suspect_reroll_acceptance()
    test_slot_budgets()
    test_placement()
    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {', '.join(FAILURES)}")
        return 1
    print("All unit tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
#!/usr/bin/env python3
"""Model-free tests for the final-track repair loop.

No models load and no GPU is touched: ASR, translation and TTS are replaced by
stubs that record how they were called. Covers:

  - vtlib.qa.step_repair_final_track: a passing gate is left alone; a failing
    gate with localized failures triggers exactly one track-QA pass over only
    those windows (retry_only), then re-mix + re-verify; a repair that changes
    nothing keeps the previous audio and still reports passed: False
  - vtlib.qa.step_track_qa with retry_only: only the restricted units are
    re-translated and re-synthesized, passing units are untouched, and the
    1.1x length cap still rejects a longer re-translation

Run: .venv/bin/python tests/test_verify_repair.py
Exit code is 0 only if every check passed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import vtlib.qa as qa
from vtlib.qa import step_repair_final_track, step_track_qa

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok  ' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


SR = 100


def _audio(seconds: float) -> tuple[np.ndarray, int]:
    return (np.zeros(int(seconds * SR), dtype=np.float32), SR)


def _placements(n: int) -> list[dict]:
    return [{"start": float(i), "end": float(i) + 0.5, "speed": 1.0,
             "drift": 0.0, "cut": 0.0} for i in range(n)]


def _repair_base(full, sr, audios, texts, placements):
    return (full, sr, audios, list(texts), ["src0", "src1", "src2"],
            placements, ("English", "Russian"), "Riley", None,
            lambda a: (np.zeros(10, dtype=np.float32), sr, placements))


def _call_repair(base, mix):
    return step_repair_final_track(
        *base, mix, Path("unused"), Path("unused"), (Path("a"), Path("b")),
        "cpu", None, False)


def test_repair_orchestration() -> None:
    print("step_repair_final_track orchestration:")
    full = np.zeros(300, dtype=np.float32)
    texts = ["one", "two", "three"]
    audios = [_audio(0.5), _audio(0.5), _audio(0.5)]
    placements = _placements(3)

    # Passing gate: no repair pass, one mix, no flags set.
    real_verify, real_tqa = qa.step_verify_final_track, qa.step_track_qa
    tqa_calls: list[dict] = []
    mix_calls = [0]

    def fake_verify(*a, **k):  # noqa: ARG001
        return {"passed": True, "failed_units": [], "coverage": 1.0}

    def fake_tqa(*a, **k):  # noqa: ARG001
        tqa_calls.append(k)
        raise AssertionError("track QA must not run on a passing gate")

    def fake_mix(w, s):  # noqa: ARG001
        mix_calls[0] += 1
        return (w, w, w)

    qa.step_verify_final_track, qa.step_track_qa = fake_verify, fake_tqa
    try:
        out = _call_repair(_repair_base(full, SR, audios, texts, placements), fake_mix)
        check("passing gate: no track-QA call", not tqa_calls)
        check("passing gate: mixed once", mix_calls[0] == 1)
        check("passing gate: repaired=False, attempts=0",
              out[-1]["repaired"] is False and out[-1]["repair_attempts"] == 0
              and out[-1]["repaired_units"] == [], repr(out[-1]))
    finally:
        qa.step_verify_final_track, qa.step_track_qa = real_verify, real_tqa

    # Failing gate, failed window [2] (1-based): exactly one restricted pass,
    # re-mix, re-verify; repaired unit reported.
    scripted = [{"passed": False, "failed_units": [2], "coverage": 0.5},
                {"passed": True, "failed_units": [], "coverage": 1.0}]
    tqa_calls.clear()
    mix_calls[0] = 0
    def fake_verify2(*a, **k):  # noqa: ARG001
        return scripted.pop(0)

    def fake_tqa2(*a, **k):  # noqa: ARG001
        tqa_calls.append(k)
        new_texts = ["one", "TWO repaired", "three"]
        return (np.zeros(300, dtype=np.float32), SR, new_texts, placements, True, {})

    qa.step_verify_final_track, qa.step_track_qa = fake_verify2, fake_tqa2
    try:
        out = _call_repair(_repair_base(full, SR, audios, texts, placements), fake_mix)
        check("failed gate: exactly one track-QA pass", len(tqa_calls) == 1, repr(tqa_calls))
        check("failed gate: retry_only is only the failed window",
              tqa_calls and tqa_calls[0].get("retry_only") == {1}, repr(tqa_calls))
        check("failed gate: single retry round (max_attempts=2)",
              tqa_calls and tqa_calls[0].get("max_attempts") == 2, repr(tqa_calls))
        check("failed gate: re-mixed after repair", mix_calls[0] == 2)
        check("repaired: flag + attempts + unit",
              out[-1]["repaired"] is True and out[-1]["repair_attempts"] == 1
              and out[-1]["repaired_units"] == [2]
              and out[-1]["pre_repair_failed_units"] == [2], repr(out[-1]))
        check("repaired: new text returned", out[5][1] == "TWO repaired", repr(out[5]))
    finally:
        qa.step_verify_final_track, qa.step_track_qa = real_verify, real_tqa

    # Repair changes nothing: previous audio kept, still passed: False.
    scripted = [{"passed": False, "failed_units": [3], "coverage": 0.5},
                {"passed": False, "failed_units": [3], "coverage": 0.5}]

    def fake_tqa3(*a, **k):  # noqa: ARG001
        return (full, SR, list(texts), placements, False, {})

    qa.step_verify_final_track, qa.step_track_qa = fake_verify2, fake_tqa3
    try:
        out = _call_repair(_repair_base(full, SR, audios, texts, placements), fake_mix)
        check("no-op repair: original audio objects kept",
              out[4][2] is audios[2] and out[5] == texts, repr(out[5]))
        check("no-op repair: repaired=False, attempts=1, passed stays False",
              out[-1]["repaired"] is False and out[-1]["repair_attempts"] == 1
              and out[-1]["passed"] is False, repr(out[-1]))
    finally:
        qa.step_verify_final_track, qa.step_track_qa = real_verify, real_tqa

    # Whole-track coverage far below the gate with per-unit evidence: repair
    # expands beyond the single flagged window to the worst windows.
    scripted = [{"passed": False, "failed_units": [2], "coverage": 0.5,
                 "whole_track_ok": False,
                 "units": [
                     {"unit": 1, "wer": 0.05, "cer": 0.05, "coverage": 1.0},
                     {"unit": 2, "wer": 0.60, "cer": 0.40, "coverage": 0.5},
                     {"unit": 3, "wer": 0.30, "cer": 0.20, "coverage": 0.8},
                     {"unit": 4, "wer": 0.0, "cer": 0.0, "coverage": 1.0},
                     {"unit": 5, "wer": 0.0, "cer": 0.0, "coverage": 1.0},
                     {"unit": 6, "wer": 0.0, "cer": 0.0, "coverage": 1.0}]},
                {"passed": True, "failed_units": [], "coverage": 1.0}]
    tqa_calls.clear()
    mix_calls[0] = 0

    def fake_tqa_expand(*a, **k):  # noqa: ARG001
        tqa_calls.append(k)
        return (full, SR, list(texts), placements, True, {})

    qa.step_verify_final_track, qa.step_track_qa = fake_verify2, fake_tqa_expand
    try:
        _call_repair(_repair_base(full, SR, audios, texts, placements), fake_mix)
        check("low coverage expands repair to the degraded windows only",
              tqa_calls and tqa_calls[0].get("retry_only") == {1, 2}, repr(tqa_calls))
    finally:
        qa.step_verify_final_track, qa.step_track_qa = real_verify, real_tqa

    # Whole-track failure with no localized windows: nothing to repair.
    scripted = [{"passed": False, "failed_units": [], "coverage": 0.4}]
    qa.step_verify_final_track = fake_verify2
    qa.step_track_qa = fake_tqa  # raises if called
    mix_calls[0] = 0
    try:
        out = _call_repair(_repair_base(full, SR, audios, texts, placements), fake_mix)
        check("no localized failures: no repair pass, one mix",
              mix_calls[0] == 1 and out[-1]["repair_attempts"] == 0, repr(out[-1]))
    finally:
        qa.step_verify_final_track, qa.step_track_qa = real_verify, real_tqa


def test_track_qa_retry_only() -> None:
    print("step_track_qa retry_only:")
    texts = ["hello world", "second line", "third"]
    sources = ["Hello world.", "Second line.", "Third."]
    audios = [_audio(0.5), _audio(0.5), _audio(0.5)]
    orig_audio_1 = audios[1]
    placements = _placements(3)
    full = np.zeros(300, dtype=np.float32)

    heard_rounds = [["hello world", "zzz zzz", "zzz zzz"],
                    ["hello world", "zzz zzz", "third"]]
    generate_calls: list[list[list[dict]]] = []
    synth_calls: list[list[str]] = []

    def fake_transcribe(asr, clips, lang, verbose):  # noqa: ARG001
        return heard_rounds.pop(0)

    def fake_generate(model, tok, messages, device, max_new_tokens, **k):  # noqa: ARG001
        generate_calls.append(messages)
        return ["a much longer re-translation than before", "fix"]

    def fake_synthesize(model, texts_, speaker, language, ref_audio=None, **k):  # noqa: ARG001
        synth_calls.append(list(texts_))
        if k.get("phrase_timings") is not None:
            k["phrase_timings"][:] = [None] * len(texts_)
        return [_audio(0.4) for _ in texts_]

    real = (qa._load_asr_model, qa._transcribe_batch, qa._load_translation_model,
            qa._generate_batch, qa._load_tts_model, qa.synthesize_units)
    qa._load_asr_model = lambda *a, **k: object()  # noqa: ARG005
    qa._transcribe_batch = fake_transcribe
    qa._load_translation_model = lambda *a, **k: (object(), object())  # noqa: ARG005
    qa._generate_batch = fake_generate
    qa._load_tts_model = lambda *a, **k: object()  # noqa: ARG005
    qa.synthesize_units = fake_synthesize
    try:
        _full, _sr, out_texts, _pl, _passed, report = step_track_qa(
            full, SR, audios, list(texts), sources, placements,
            ("English", "Russian"), "Riley", None,
            lambda a: (full, SR, placements),
            Path("unused"), Path("unused"), (Path("a"), Path("b")),
            "cpu", None, False, slots=[1.0] * 3, max_attempts=2,
            retry_only={1, 2})
    finally:
        (qa._load_asr_model, qa._transcribe_batch, qa._load_translation_model,
         qa._generate_batch, qa._load_tts_model, qa.synthesize_units) = real

    check("one re-translate call, only restricted units",
          len(generate_calls) == 1 and len(generate_calls[0]) == 2, repr(generate_calls))
    check("passing unit not re-synthesized",
          synth_calls == [["fix"]], repr(synth_calls))
    check("length-capped retry keeps previous audio",
          audios[1] is orig_audio_1 and out_texts[1] == "second line", repr(out_texts))
    check("accepted retry commits text and audio",
          out_texts[2] == "fix" and audios[2] is not orig_audio_1, repr(out_texts))
    check("report records two attempts", report["attempts"] == 2, repr(report))


def test_worst_units_and_coverage() -> None:
    print("_worst_unit_indices / _word_coverage:")
    good = {"units": [{"unit": 1, "wer": 0.0, "cer": 0.0, "coverage": 1.0, "passed": True},
                      {"unit": 2, "wer": 0.05, "cer": 0.05, "coverage": 1.0, "passed": True}]}
    check("all-passing units never expand", qa._worst_unit_indices(good, 2) == set())
    mixed = {"units": [{"unit": 1, "wer": 0.05, "cer": 0.05, "coverage": 1.0, "passed": True},
                       {"unit": 2, "wer": 0.6, "cer": 0.4, "coverage": 0.5, "passed": False},
                       {"unit": 3, "wer": 0.3, "cer": 0.2, "coverage": 0.8, "passed": True}]}
    check("degraded units expand, clean ones do not",
          qa._worst_unit_indices(mixed, 3) == {1, 2})
    check("coverage ignores punctuation", qa._word_coverage("hello, world!", "hello world") == 1.0)
    check("coverage counts missing words", qa._word_coverage("hello brave world", "hello world") < 0.8)


def test_verify_empty_window_fails() -> None:
    print("step_verify_final_track empty (dropped) window:")
    real_audio, real_batch = qa._transcribe_audio, qa._transcribe_batch
    qa._transcribe_audio = lambda *a, **k: "one two"  # noqa: ARG005
    qa._transcribe_batch = lambda *a, **k: ["one"]  # only the live window
    try:
        report = qa.step_verify_final_track(
            np.zeros(200, dtype=np.float32), SR, ["one", "two"],
            [{"start": 0.0, "end": 0.5}, {"start": 2.5, "end": 2.5}],  # past the 2.0s audio
            ("English", "Russian"), Path("unused"), "cpu", None, False,
            asr_model=object())
    finally:
        qa._transcribe_audio, qa._transcribe_batch = real_audio, real_batch
    check("dropped unit is a failed unit window",
          report["failed_units"] == [2] and report["passed"] is False, repr(report))
    check("dropped unit records zero coverage",
          report["units"][1]["coverage"] == 0.0 and report["units"][1]["passed"] is False,
          repr(report["units"]))


def main() -> int:
    test_repair_orchestration()
    test_track_qa_retry_only()
    test_worst_units_and_coverage()
    test_verify_empty_window_fails()
    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {', '.join(FAILURES)}")
        return 1
    print("All verify-repair tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

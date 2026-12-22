#!/usr/bin/env python3
"""Model-free tests for the update-mode classifier (vtlib/update.py).

No models and no GPU: `classify_update` is pure logic over an edited sidecar and a
dubcache manifest. Covers the reuse / resynth / delete decisions and the hash diff
that drives them, including the edge cases update mode must not get wrong.

Run: .venv/bin/python tests/test_update_plan.py
Exit code is 0 only if every check passed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vtlib.cache import build_manifest
from vtlib.update import (classify_update, assemble_update_audios, UpdateError,
                          RESYNTH, REUSE)

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok  ' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


class FakeUnit:
    """Stand-in for units.DubbingUnit with just the fields build_manifest reads."""

    def __init__(self, text, start, end, next_start, first, last):
        self.text = text
        self.start = start
        self.end = end
        self.next_start = next_start
        self.first = first
        self.last = last


def make_manifest(n=3):
    units = [FakeUnit(f"source {i}", i * 2.0, i * 2.0 + 1.5, (i + 1) * 2.0, i, i + 4)
             for i in range(n)]
    translated = [f"translated {i}" for i in range(n)]
    chunk_audios = [(np.zeros(1600, dtype=np.float32), 16000) for _ in range(n)]
    placements = [{"start": i * 2.0, "end": i * 2.0 + 1.4, "speed": 1.0,
                   "natural": 1.5, "drift": 0.0} for i in range(n)]
    unit_meta = [{"fast": False, "natural": 1.5, "condensed": 0, "similarity": 0.9,
                  "phrases": None} for i in range(n)]
    slots = [1.7] * n
    chunk_ranges = [(u.start, u.end) for u in units]
    unit_speakers = [f"spk{i % 2}" for i in range(n)]
    return build_manifest(vocals_path=Path("v.wav"), background_path=None,
                          source_language="en", target_language="ru",
                          total_duration=n * 2.0, speaker="Default", units=units,
                          translated=translated, chunk_audios=chunk_audios,
                          placements=placements, unit_meta=unit_meta, slots=slots,
                          chunk_ranges=chunk_ranges, unit_speakers=unit_speakers)


def sidecar_from(manifest):
    """Build sidecar items that mirror a manifest exactly (an unedited run)."""
    return [{"id": rec["id"], "text": rec["text"], "speaker": rec["speaker"],
             "start_time": rec["slot"]["start"], "end_time": rec["slot"]["end"]}
            for rec in manifest["units"]]


def actions_by_id(plan):
    return {u["id"]: u["action"] for u in plan["units"]}


def test_unchanged() -> None:
    print("classify_update (unedited):")
    m = make_manifest(3)
    plan = classify_update(sidecar_from(m), m)
    check("every unit reuses", all(u["action"] == REUSE for u in plan["units"]),
          str(actions_by_id(plan)))
    check("nothing to resynthesize", plan["resynth"] == [])
    check("nothing deleted", plan["deleted"] == [])
    check("plans keep sidecar order", [u["id"] for u in plan["units"]] == [0, 1, 2])
    check("reuse keeps the manifest record", plan["units"][0]["record"] is not None)


def test_text_edit() -> None:
    print("classify_update (text edit):")
    m = make_manifest(3)
    items = sidecar_from(m)
    items[1]["text"] = "a completely different line"
    plan = classify_update(items, m)
    acts = actions_by_id(plan)
    check("edited unit resynthesizes", acts[1] == RESYNTH, str(acts))
    check("untouched units reuse", acts[0] == REUSE and acts[2] == REUSE)
    check("resynth list names the edited id", plan["resynth"] == [1])
    check("reason mentions text", "text" in plan["units"][1]["reason"],
          plan["units"][1]["reason"])


def test_voice_edit() -> None:
    print("classify_update (voice edit):")
    m = make_manifest(3)
    items = sidecar_from(m)
    items[0]["speaker"] = "AnotherVoice"
    plan = classify_update(items, m)
    acts = actions_by_id(plan)
    check("voice-edited unit resynthesizes", acts[0] == RESYNTH, str(acts))
    check("resynth list names id 0", plan["resynth"] == [0])
    check("reason mentions voice", "voice" in plan["units"][0]["reason"],
          plan["units"][0]["reason"])


def test_slot_edit() -> None:
    print("classify_update (slot edit):")
    m = make_manifest(3)
    items = sidecar_from(m)
    items[2]["start_time"] = items[2]["start_time"] + 0.5
    plan = classify_update(items, m)
    acts = actions_by_id(plan)
    check("slot-edited unit still reuses its audio", acts[2] == REUSE, str(acts))
    check("nothing resynthesizes", plan["resynth"] == [])
    check("reason mentions the slot", "slot" in plan["units"][2]["reason"],
          plan["units"][2]["reason"])


def test_delete() -> None:
    print("classify_update (delete):")
    m = make_manifest(3)
    items = sidecar_from(m)
    del items[1]                       # the user removed unit 1 from the sidecar
    plan = classify_update(items, m)
    check("removed id is reported deleted", plan["deleted"] == [1], str(plan["deleted"]))
    check("survivors are 0 and 2", [u["id"] for u in plan["units"]] == [0, 2])


def test_new_unit() -> None:
    print("classify_update (new unit):")
    m = make_manifest(2)
    items = sidecar_from(m)
    items.append({"id": 99, "text": "brand new line", "speaker": "spk0",
                  "start_time": 10.0, "end_time": 11.0})
    plan = classify_update(items, m)
    new = next(u for u in plan["units"] if u["id"] == 99)
    check("unknown id resynthesizes", new["action"] == RESYNTH)
    check("new unit has no cached record", new["record"] is None)
    check("resynth list includes the new id", 99 in plan["resynth"])


def test_revert_to_original() -> None:
    print("classify_update (edit then revert):")
    m = make_manifest(2)
    items = sidecar_from(m)
    original = items[0]["text"]
    items[0]["text"] = "temporary edit"
    items[0]["text"] = original        # put it back
    plan = classify_update(items, m)
    check("reverted text classifies as reuse", actions_by_id(plan)[0] == REUSE,
          str(actions_by_id(plan)))


def test_missing_id() -> None:
    print("classify_update (missing id):")
    m = make_manifest(2)
    items = sidecar_from(m)
    del items[0]["id"]
    try:
        classify_update(items, m)
        check("missing id raises UpdateError", False, "no exception raised")
    except UpdateError:
        check("missing id raises UpdateError", True)


def test_empty_manifest() -> None:
    print("classify_update (empty manifest):")
    try:
        classify_update([], {})
        check("empty manifest raises UpdateError", False, "no exception raised")
    except UpdateError:
        check("empty manifest raises UpdateError", True)


def test_assemble_update_audios() -> None:
    print("assemble_update_audios:")
    import tempfile
    import soundfile as sf
    m = make_manifest(3)
    with tempfile.TemporaryDirectory() as td:
        cache = Path(td) / "out.dubcache"
        cache.mkdir()
        # Write a distinct cached WAV (known content) per unit. subtype="FLOAT"
        # matches what write_dub_cache produces (PCM_16 would quantize and break
        # the exact-content checks below).
        for rec in m["units"]:
            sf.write(str(cache / rec["wav"]),
                     np.full(1000, 0.1 * (rec["id"] + 1), dtype=np.float32), 16000,
                     subtype="FLOAT")
        items = sidecar_from(m)
        items[1]["text"] = "edited line"   # unit 1 -> RESYNTH
        plan = classify_update(items, m)

        calls = []
        def fake_synth(unit_list):
            calls.append([u["text"] for u in unit_list])
            return [(np.full(1000, 0.9, dtype=np.float32), 16000) for _ in unit_list]

        chunk_audios, translated, us, ue, un = assemble_update_audios(
            plan, cache, fake_synth, total_duration=6.0)

        check("synthesize called once, only on edited units",
              calls == [["edited line"]], str(calls))
        check("translated follows plan order",
              translated == ["translated 0", "edited line", "translated 2"], str(translated))
        check("reuse loads cached wav (unit 0)",
              chunk_audios[0] is not None and abs(float(chunk_audios[0][0].mean()) - 0.1) < 1e-5
              and chunk_audios[0][1] == 16000)
        check("reuse loads cached wav (unit 2)",
              chunk_audios[2] is not None and abs(float(chunk_audios[2][0].mean()) - 0.3) < 1e-5)
        check("resynth uses synthesized audio (unit 1)",
              chunk_audios[1] is not None and abs(float(chunk_audios[1][0].mean()) - 0.9) < 1e-5)
        check("placement inputs come from slots",
              us == [0.0, 2.0, 4.0] and ue == [1.5, 3.5, 5.5] and un == [2.0, 4.0, 6.0],
              f"{us} {ue} {un}")


def test_assemble_empty() -> None:
    print("assemble_update_audios (all deleted):")
    m = make_manifest(2)
    plan = classify_update([], m)   # empty sidecar -> everything deleted
    chunk_audios, translated, us, ue, un = assemble_update_audios(
        plan, Path("."), lambda units: [], total_duration=4.0)
    check("empty plan -> empty outputs",
          chunk_audios == [] and translated == [] and us == [] and ue == [] and un == [])


def test_assemble_missing_cache() -> None:
    print("assemble_update_audios (missing cached audio):")
    import tempfile
    m = make_manifest(2)
    with tempfile.TemporaryDirectory() as td:
        cache = Path(td) / "out.dubcache"
        cache.mkdir()
        # Deliberately write no cached WAVs.
        items = sidecar_from(m)   # no edits -> everything REUSE
        plan = classify_update(items, m)
        try:
            assemble_update_audios(plan, cache, lambda units: [], total_duration=4.0)
            check("missing cached audio raises UpdateError", False, "no exception raised")
        except UpdateError:
            check("missing cached audio raises UpdateError", True)


def main() -> int:
    test_unchanged()
    test_text_edit()
    test_voice_edit()
    test_slot_edit()
    test_delete()
    test_new_unit()
    test_revert_to_original()
    test_missing_id()
    test_empty_manifest()
    test_assemble_update_audios()
    test_assemble_empty()
    test_assemble_missing_cache()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED: {FAILURES}")
        return 1
    print("All update-plan checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
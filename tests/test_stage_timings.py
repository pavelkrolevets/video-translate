#!/usr/bin/env python3
"""Model-free tests for per-model stage timing.

No models and no GPU: _StageTimer (pipeline.py) records sequential
foreground stages plus the overlapping background diarization's elapsed
time, and tests/test_translation_models.py reads the .stage-timings.json
sidecar back into each model's metrics.json.

Run: .venv/bin/python tests/test_stage_timings.py
Exit code is 0 only if every check passed.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pipeline  # noqa: E402  (imports torch/transformers once; no model is loaded)

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok  ' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def _load_translation_models_module():
    spec = importlib.util.spec_from_file_location(
        "test_translation_models", Path(__file__).parent / "test_translation_models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_stage_timer() -> None:
    print("_StageTimer:")
    timer = pipeline._StageTimer()
    timer.begin("extract")
    time.sleep(0.05)
    timer.begin("translate")
    time.sleep(0.02)
    timer.mark("diarize_elapsed", 640.5)  # overlapping background work
    timer.begin("mux")
    time.sleep(0.01)
    stages = timer.finish()
    check("sequential stages recorded", set(stages) >= {"extract", "translate", "mux", "total"},
          repr(stages))
    check("durations are positive and roughly ordered",
          stages["extract"] >= stages["translate"] >= stages["mux"] > 0, repr(stages))
    check("overlapping work marked without closing the current stage",
          stages["diarize_elapsed"] == 640.5 and stages["mux"] > 0, repr(stages))
    check("total covers all stages", stages["total"] >= stages["extract"] + stages["translate"],
          repr(stages))
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "translated.stage-timings.json"
        timer2 = pipeline._StageTimer()
        timer2.begin("asr")
        timer2.write(path)
        data = json.load(open(path, encoding="utf-8"))
        check("write() produces {stages: {..., total}} JSON",
              "asr" in data["stages"] and "total" in data["stages"], repr(data))


def test_read_stage_timings() -> None:
    print("_read_stage_timings:")
    mod = _load_translation_models_module()
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "translated.mkv"
        check("missing sidecar -> {}", mod._read_stage_timings(out) == {})
        (Path(td) / "translated.stage-timings.json").write_text(
            json.dumps({"stages": {"translate": 213.889, "speech_qa": 169.3,
                                   "diarize_elapsed": 640.5, "total": 676.1}}),
            encoding="utf-8")
        got = mod._read_stage_timings(out)
        check("sidecar parsed into stage durations",
              got == {"translate": 213.889, "speech_qa": 169.3,
                      "diarize_elapsed": 640.5, "total": 676.1}, repr(got))
        (Path(td) / "translated.stage-timings.json").write_text("{corrupt",
                                                                encoding="utf-8")
        check("corrupt sidecar -> {}", mod._read_stage_timings(out) == {})


def main() -> int:
    test_stage_timer()
    test_read_stage_timings()
    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {', '.join(FAILURES)}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

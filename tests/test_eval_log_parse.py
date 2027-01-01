#!/usr/bin/env python3
"""Model-free tests for tests/eval_speech_rate.py's parse_log.

The parser used to expect timestamped "[HH:MM:SS]" lines and per-chunk
"translating (N chars, budget M)" lines that the current pipeline no longer
emits, so every eval run reported stage_s={}, total 0 and all qa_outcome
None. These checks lock in parsing of the current "[pipeline]" format.

Run: .venv/bin/python tests/test_eval_log_parse.py
Exit code is 0 only if every check passed.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok  ' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def _load_eval():
    spec = importlib.util.spec_from_file_location(
        "eval_speech_rate", Path(__file__).resolve().parent / "eval_speech_rate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SAMPLE = """\
[pipeline] Translating 53 chunk(s) from English to Russian (full context, with QA) ...
[pipeline]   [9/53] 65 chars vs capacity 65: stretch
[pipeline]   [10/53] 65 chars vs capacity 43: suspect (window bleed) - re-translating individually
[pipeline]   [1/53] passes QA (embedding 0.99): skipping review
[pipeline]   [10/53] reviewing translation ...
[pipeline]     QA fail (lexical: 0.35, embedding: 0.62), retrying ...
[pipeline]     QA: kept best candidate (score 0.62)
[pipeline]   [26/53] 135 chars vs capacity 78: extreme overflow - condensing to <= 97 chars
[pipeline]     condensed 135 -> 70 chars (meaning 0.71): keeping the compressed line
[pipeline] Speech QA round 1/3: synthesizing + verifying + fitting 53 unit(s) ...
[pipeline]   [chunk 1/53] round-trip WER=0.00% CER=0.00% similarity=0.96
[pipeline] Track QA round 1/2: transcribing assembled track (53 unit window(s)) ...
[pipeline]   [chunk 34/53] round-trip WER=0.00% CER=0.00% similarity=1.00
"""


def main() -> int:
    print("parse_log on current [pipeline] format:")
    mod = _load_eval()
    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as tmp:
        tmp.write(SAMPLE)
        path = Path(tmp.name)
    try:
        log = mod.parse_log(path)
    finally:
        path.unlink(missing_ok=True)

    check("untimestamped log yields no stage wall-clock (sidecar is preferred)",
          log["stage_s"] == {} and log["total_s"] == 0.0)
    check("fast-path chunk records qa_outcome=pass",
          log["translation"].get(1, {}).get("qa_outcome") == "pass", repr(log["translation"].get(1)))
    check("reviewed chunk records fails + best-of",
          log["translation"].get(10, {}).get("qa_outcome") == "best-of", repr(log["translation"].get(10)))
    check("suspect chunk records budget and still_over",
          log["translation"].get(10, {}).get("budget") == 43
          and log["translation"].get(10, {}).get("still_over") is True,
          repr(log["translation"].get(10)))
    check("stretch chunk records capacity as budget",
          log["translation"].get(9, {}).get("budget") == 65, repr(log["translation"].get(9)))
    check("condensing chunk records a rephrase",
          log["translation"].get(26, {}).get("rephrases") == 1, repr(log["translation"].get(26)))
    check("speech-QA round-trip similarity parsed",
          log["speech_qa"].get(1) == [0.96], repr(log["speech_qa"]))
    check("track-QA round-trip similarity parsed",
          log["track_qa"].get(34) == [1.0], repr(log["track_qa"]))

    print("_dry_dub_stem:")
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp)
        check("missing sidecar -> None", mod._dry_dub_stem(run, "clip") is None)
        stem = run / "clip.dub.wav"
        stem.write_bytes(b"")
        check("empty sidecar -> None", mod._dry_dub_stem(run, "clip") is None)
        stem.write_bytes(b"RIFF")
        check("non-empty sidecar returned", mod._dry_dub_stem(run, "clip") == stem)
        check("other stem not matched", mod._dry_dub_stem(run, "other") is None)
    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {', '.join(FAILURES)}")
        return 1
    print("All eval-log-parse checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

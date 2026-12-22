#!/usr/bin/env python3
"""Model-free CLI regression tests for the --update flag family (pipeline.py).

No models and no GPU: the update-mode-only guards in `parse_args` are pure
argument validation. `pipeline` is imported once and `parse_args` is driven with
a patched `sys.argv`, so the checks are fast and independent of any fixture,
ffmpeg or device. Covers that --update-qa / --allow-reseparate are rejected
outside --update mode and accepted inside it.

Run: .venv/bin/python tests/test_update_cli.py
Exit code is 0 only if every check passed.
"""

from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pipeline  # noqa: E402  (imports torch/transformers once; no model is loaded)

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


def test_update_qa_requires_update() -> None:
    print("update-qa guard:")
    args, code, err = parse(["input.mkv", "--update-qa"])
    check("--update-qa without --update exits 2", code == 2, f"exit={code}")
    check("error names --update-qa",
          "--update-qa applies to --update mode only" in err, err.strip()[:120])


def test_allow_reseparate_requires_update() -> None:
    print("allow-reseparate guard:")
    args, code, err = parse(["input.mkv", "--allow-reseparate"])
    check("--allow-reseparate without --update exits 2", code == 2, f"exit={code}")
    check("error names --allow-reseparate",
          "--allow-reseparate applies to --update mode only" in err, err.strip()[:120])


def test_update_flags_accepted_with_update() -> None:
    print("update flags accepted in --update mode:")
    args, code, err = parse(["input.mkv", "--update", "--update-qa"])
    check("--update --update-qa parses", code == 0 and args is not None, err.strip()[:120])
    check("both flags land on the namespace",
          args is not None and args.update and args.update_qa)

    args, code, err = parse(["input.mkv", "--update", "--allow-reseparate"])
    check("--update --allow-reseparate parses", code == 0 and args is not None, err.strip()[:120])
    check("allow_reseparate lands on the namespace",
          args is not None and args.update and args.allow_reseparate)


def test_update_sidecar_default_and_override() -> None:
    print("--update-sidecar plumbing:")
    args, code, err = parse(["input.mkv", "--update"])
    check("--update alone parses with no sidecar override",
          code == 0 and args is not None and args.update_sidecar is None, err.strip()[:120])
    args, code, err = parse(["input.mkv", "--update", "--update-sidecar", "custom.json"])
    check("--update-sidecar FILE is captured",
          code == 0 and args is not None and str(args.update_sidecar) == "custom.json",
          err.strip()[:120])


def main() -> int:
    test_update_qa_requires_update()
    test_allow_reseparate_requires_update()
    test_update_flags_accepted_with_update()
    test_update_sidecar_default_and_override()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED: {FAILURES}")
        return 1
    print("All update-CLI checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
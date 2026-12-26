#!/usr/bin/env python3
"""Model-free tests for the --source-language flag and the UI source picker.

No models and no GPU: the flag is pure argument validation + normalization
against the language list Qwen3-ASR supports (SUPPORTED_LANGUAGES), and the UI
check only renders the page through Flask's test client.

Run: .venv/bin/python tests/test_source_language.py
Exit code is 0 only if every check passed.
"""

from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pipeline  # noqa: E402  (imports torch/transformers once; no model is loaded)
from vtlib.asr import SUPPORTED_LANGUAGES, normalize_source_language  # noqa: E402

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


def test_normalization() -> None:
    print("normalization:")
    check("canonical name passes through", normalize_source_language("English") == "English")
    check("lowercase is canonicalized", normalize_source_language("english") == "English")
    check("mixed case + padding is canonicalized",
          normalize_source_language("  PORTUGUESE ") == "Portuguese")
    try:
        normalize_source_language("Klingon")
        raised = ""
    except ValueError as e:
        raised = str(e)
    check("unsupported language raises with the supported list",
          "Klingon" in raised and "English" in raised and "Macedonian" in raised, raised[:120])


def test_cli_source_language() -> None:
    print("--source-language in parse_args:")
    args, code, err = parse(["input.mkv", "--source-language", "english"])
    check("valid name parses", code == 0 and args is not None, err.strip()[:120])
    check("value is normalized on the namespace",
          args is not None and args.source_language == "English")
    args, code, err = parse(["input.mkv"])
    check("omitted -> None (auto-detect)",
          code == 0 and args is not None and args.source_language is None, err.strip()[:120])
    args, code, err = parse(["input.mkv", "--source-language", "Klingon"])
    check("invalid name exits 2", code == 2, f"exit={code}")
    check("error lists the supported languages",
          "Unsupported source language" in err and "Macedonian" in err, err.strip()[:160])


def test_ui_source_dropdown() -> None:
    print("UI source-language dropdown:")
    import app
    html = app.app.test_client().get("/").get_data(as_text=True)
    check("source_language select exists", 'id="source_language"' in html)
    check("Auto-detect is the default option",
          '<option value="" selected>Auto-detect</option>' in html)
    missing = [lang for lang in SUPPORTED_LANGUAGES if f'value="{lang}"' not in html]
    check("every ASR-supported language is offered", not missing, str(missing))


def test_ui_argv_plumbing() -> None:
    print("UI -> pipeline argv plumbing:")
    import inspect
    from pathlib import Path as _Path
    import app

    params = list(inspect.signature(app._run_translation).parameters)
    check("_run_translation takes source_language before folder/resume",
          params.index("source_language") < params.index("folder")
          < params.index("resume"), str(params))

    captured: list[list[str]] = []

    class _FakePopen:
        def __init__(self, argv, **kwargs):
            captured.append(argv)
            self.stdout = None  # makes _run_translation bail out right after recording argv

    old_popen = app.subprocess.Popen
    app.subprocess.Popen = _FakePopen
    try:
        for source_language in ("English", None):
            with app._JOB_LOCK:
                app.JOBS["smoke"] = {"status": "queued", "log": [], "last_line": "",
                                     "progress": {}, "created_at": 0.0,
                                     "input_path": "/tmp/in.mkv", "output_path": "/tmp/out.mkv",
                                     "job_dir": "/tmp", "error": None, "argv": []}
            app._run_translation("smoke", _Path("/tmp/in.mkv"), _Path("/tmp/out.mkv"),
                                 "Uncle_Fu", "Russian", None, True, 30.0, False, False,
                                 None, False, source_language)
            argv = captured[-1]
            if source_language:
                ok = ("--source-language" in argv
                      and argv[argv.index("--source-language") + 1] == source_language)
                check(f"source_language={source_language!r} lands in argv", ok, " ".join(argv))
            else:
                check("Auto-detect (None) adds no --source-language",
                      "--source-language" not in argv, " ".join(argv))
            with app._JOB_LOCK:
                app.JOBS.pop("smoke", None)
    finally:
        app.subprocess.Popen = old_popen


def main() -> int:
    test_normalization()
    test_cli_source_language()
    test_ui_source_dropdown()
    test_ui_argv_plumbing()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED: {FAILURES}")
        return 1
    print("All source-language checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
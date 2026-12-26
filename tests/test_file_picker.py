#!/usr/bin/env python3
"""Model-free tests for the native single-file picker (/pick-file).

The macOS dialog is exercised with a stubbed subprocess.run, the /pick-file
route through Flask's test client with _native_file_dialog stubbed, and the
/translate local_file path with _run_translation stubbed to capture the job.

Run: .venv/bin/python tests/test_file_picker.py
Exit code is 0 only if every check passed.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app  # noqa: E402  (flask + stdlib only; no model is loaded)

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok  ' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def test_native_dialog_macos() -> None:
    print("native file dialog (macOS osascript path):")
    old_run, old_platform = app.subprocess.run, sys.platform
    calls: list[list[str]] = []

    class _Result:
        def __init__(self, returncode: int, stdout: str = "", stderr: str = ""):
            self.returncode, self.stdout, self.stderr = returncode, stdout, stderr

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return _Result(0, "/Users/x/clip.mkv\n")

    try:
        sys.platform = "darwin"
        app.subprocess.run = fake_run
        got = app._native_file_dialog()
        check("osascript invoked with a choose-file script",
              got == "/Users/x/clip.mkv" and calls
              and "choose file" in " ".join(calls[0]), str(calls))

        def cancelled(argv, **kwargs):
            return _Result(1, "", "osascript: -128: User canceled.")

        app.subprocess.run = cancelled
        try:
            app._native_file_dialog()
            check("cancel raises RuntimeError", False)
        except RuntimeError as exc:
            check("cancel raises RuntimeError", "cancelled" in str(exc), str(exc))
    finally:
        app.subprocess.run, sys.platform = old_run, old_platform


def test_pick_file_route() -> None:
    print("/pick-file route:")
    client = app.app.test_client()
    old_dialog = app._native_file_dialog

    with tempfile.TemporaryDirectory() as td:
        clip = Path(td) / "clip.mkv"
        clip.write_bytes(b"x")
        app._native_file_dialog = lambda: str(clip)
        resp = client.post("/pick-file")
        check("chosen file returned as JSON",
              resp.status_code == 200 and resp.get_json().get("file") == str(clip),
              f"{resp.status_code} {resp.get_json()}")

        app._native_file_dialog = lambda: str(Path(td) / "missing.mkv")
        resp = client.post("/pick-file")
        check("missing file rejected with 400",
              resp.status_code == 400 and "Not a file" in resp.get_json().get("error", ""),
              f"{resp.status_code} {resp.get_json()}")

        txt = Path(td) / "notes.txt"
        txt.write_bytes(b"x")
        app._native_file_dialog = lambda: str(txt)
        resp = client.post("/pick-file")
        check("unsupported extension rejected with 400",
              resp.status_code == 400 and "Unsupported" in resp.get_json().get("error", ""),
              f"{resp.status_code} {resp.get_json()}")

        done = Path(td) / "clip.translated.mkv"
        done.write_bytes(b"x")
        app._native_file_dialog = lambda: str(done)
        resp = client.post("/pick-file")
        check("translated result rejected with 400",
              resp.status_code == 400 and "original" in resp.get_json().get("error", ""),
              f"{resp.status_code} {resp.get_json()}")

    def _raise_cancel():
        raise RuntimeError("file selection cancelled")

    app._native_file_dialog = _raise_cancel
    resp = client.post("/pick-file")
    check("cancelled dialog returns 400",
          resp.status_code == 400 and "cancelled" in resp.get_json().get("error", ""),
          f"{resp.status_code} {resp.get_json()}")

    app._native_file_dialog = old_dialog
    resp = client.get("/pick-file")
    check("GET is not allowed", resp.status_code == 405, str(resp.status_code))


def test_translate_local_file() -> None:
    print("/translate with local_file:")
    client = app.app.test_client()
    old_runner = app._run_translation
    captured: dict = {}
    done = threading.Event()

    def stub_runner(job_id, input_path, output_path, *rest):
        captured["job_id"] = job_id
        captured["input_path"] = str(input_path) if input_path else None
        captured["output_path"] = str(output_path) if output_path else None
        captured["rest"] = rest  # last flag is local_file
        done.set()

    app._run_translation = stub_runner
    try:
        with tempfile.TemporaryDirectory() as td:
            clip = Path(td) / "clip.mkv"
            clip.write_bytes(b"x")
            resp = client.post("/translate", data={"local_file": str(clip),
                                                   "speaker": "Uncle_Fu",
                                                   "language": "Russian"})
            check("local_file job accepted", resp.status_code == 200, str(resp.get_json()))
            check("runner started with local_file=True",
                  done.wait(timeout=5) and captured.get("rest", (None,))[-1] is True,
                  str(captured))
            check("input is the picked file, output next to it",
                  captured.get("input_path") == str(clip)
                  and captured.get("output_path") == str(Path(td) / "clip.translated.mkv"),
                  str(captured))
            with app._JOB_LOCK:
                job = app.JOBS.get(captured.get("job_id"), {})
                check("job records local_file, no job_dir",
                      job.get("local_file") == str(clip) and not job.get("job_dir"),
                      str(job))
            status = client.get(f"/status/{captured['job_id']}").get_json()
            check("/status reports local_file",
                  status.get("local_file") == str(clip), str(status))
            with app._JOB_LOCK:
                app.JOBS.pop(captured.get("job_id"), None)

            resp = client.post("/translate", data={"local_file": str(clip),
                                                   "folder": td})
            check("local_file + folder rejected",
                  resp.status_code == 400, str(resp.get_json()))

            resp = client.post("/translate",
                               data={"local_file": str(Path(td) / "gone.mkv")})
            check("missing local_file rejected",
                  resp.status_code == 400, str(resp.get_json()))
    finally:
        app._run_translation = old_runner


def main() -> int:
    test_native_dialog_macos()
    test_pick_file_route()
    test_translate_local_file()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED: {FAILURES}")
        return 1
    print("All file-picker checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

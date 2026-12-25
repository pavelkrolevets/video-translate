#!/usr/bin/env python3
"""Model-free tests for the UI polish round (docs/UI_POLISH.md).

No models, no GPU. Two halves:

  1. markup - the status page must carry the polish-round wiring: the
     per-file checklist, the results-folder / copy-log buttons, the log
     follow pill, the stage chips, the ARIA landmarks and the reduced-motion
     and favicon tags, plus the localStorage keys for job re-attach and
     settings persistence.
  2. route - /open-folder/<job_id> must open the job's folder through the
     platform file manager (stubbed here), reject file jobs and unknown
     jobs, and never take a path from the request.

Run: .venv/bin/python tests/test_ui_polish.py
Exit code is 0 only if every check passed.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app  # noqa: E402  (flask + stdlib only; no model is loaded)

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok  ' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def page_html() -> str:
    return app.app.test_client().get("/").get_data(as_text=True)


def test_markup_markers() -> None:
    print("status page markup:")
    html = page_html()
    for marker in ('id="job-files"', 'id="job-files-toggle"', 'id="job-files-list"',
                   'id="job-files-count"',
                   'id="open-folder-btn"', 'id="copy-log-btn"', 'id="log-latest"',
                   'id="job-stages"', 'class="stage-chip"',
                   'role="status"', 'aria-live="polite"',
                   'aria-expanded', 'aria-modal="true"', 'role="dialog"',
                   'prefers-reduced-motion', 'rel="icon"',
                   'vdub.activeJob', 'vdub.settings.v1',
                   'restoreActiveJob', 'renderFileChecklist', 'renderStages',
                   'refreshChecklist', 'Sure? Click again', '<main'):
        check(f"page contains {marker}", marker in html)
    check("cleanup no longer uses window.confirm", "window.confirm" not in html)


def test_keyboard_and_a11y_wiring() -> None:
    print("keyboard + a11y wiring:")
    html = page_html()
    check("Esc closes the open modal", "'Escape'" in html
          and "closeDownloadModal()" in html and "closeVerifyModal()" in html)
    check("Cmd/Ctrl+Enter submits the run", "submitRun(false)" in html
          and "(e.metaKey || e.ctrlKey)" in html)
    check("advanced header is a labelled button",
          'id="advanced-header"' in html and 'aria-controls="advanced-content"' in html)
    check("modals are labelled dialogs", 'aria-labelledby="modal-title"' in html
          and 'aria-labelledby="verify-title"' in html)
    check("modal focus is tracked", "showModalFocus" in html and "hideModalFocus" in html)


def test_open_folder_route() -> None:
    print("/open-folder route:")
    client = app.app.test_client()

    captured: list[list[str]] = []

    class _FakePopen:
        def __init__(self, argv, **kwargs):
            captured.append(list(argv))

    expected_opener = "open" if sys.platform == "darwin" else (
        "xdg-open" if sys.platform.startswith("linux") else None)

    old_popen = app.subprocess.Popen
    app.subprocess.Popen = _FakePopen
    try:
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)

            with app._JOB_LOCK:
                app.JOBS["folderjob"] = {"status": "done", "folder": str(folder)}
                app.JOBS["filejob"] = {"status": "done", "folder": None}
                app.JOBS["gonejob"] = {"status": "done", "folder": str(folder / "gone")}

            resp = client.post("/open-folder/folderjob")
            if expected_opener is None:
                check("unsupported platform -> 501", resp.status_code == 501,
                      str(resp.status_code))
            else:
                check("folder job opens its results folder",
                      resp.status_code == 200
                      and resp.get_json().get("opened") == str(folder),
                      str(resp.get_json()))
                check("opener runs with the job's folder",
                      captured and captured[-1] == [expected_opener, str(folder)],
                      str(captured[-1:]))

            resp = client.post("/open-folder/filejob")
            check("file job -> 400", resp.status_code == 400
                  and "results folder" in resp.get_json().get("error", ""),
                  str(resp.get_json()))

            resp = client.post("/open-folder/gonejob")
            check("deleted folder -> 400", resp.status_code == 400,
                  str(resp.status_code))

            with app._JOB_LOCK:
                app.JOBS.pop("folderjob", None)
                app.JOBS.pop("filejob", None)
                app.JOBS.pop("gonejob", None)

        resp = client.post("/open-folder/doesnotexist")
        check("unknown job -> 404", resp.status_code == 404, str(resp.status_code))
    finally:
        app.subprocess.Popen = old_popen


def main() -> int:
    test_markup_markers()
    test_keyboard_and_a11y_wiring()
    test_open_folder_route()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED: {FAILURES}")
        return 1
    print("All UI-polish checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
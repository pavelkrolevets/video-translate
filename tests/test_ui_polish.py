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
                   'id="announce"', 'aria-live="polite"',
                   'role="progressbar"', 'aria-valuenow',
                   'aria-expanded', 'aria-modal="true"', 'role="dialog"',
                   'prefers-reduced-motion', 'rel="icon"',
                   'vdub.activeJob', 'vdub.settings.v1',
                   'restoreActiveJob', 'attachJob', 'renderFileChecklist', 'renderStages',
                   'refreshChecklist', 'Sure? Click again', '<main',
                   'function pollUntil', 'function renderLines', 'function openModal',
                   'function refreshModelsStatus', 'function renderRecentJobs',
                   'id="source-hint"', 'id="translate-warning"', 'id="recent-runs"',
                   'MAX_UPLOAD_BYTES', 'safe center', 'flex-wrap: wrap'):
        check(f"page contains {marker}", marker in html)
    check("cleanup no longer uses window.confirm", "window.confirm" not in html)


def test_keyboard_and_a11y_wiring() -> None:
    print("keyboard + a11y wiring:")
    html = page_html()
    check("Esc closes the open modal", "'Escape'" in html and "closeModal(openModalEl)" in html)
    check("Tab is trapped inside an open modal", "e.key === 'Tab'" in html)
    check("no inline event handlers remain", 'onclick=' not in html and 'oninput=' not in html)
    check("dead Demucs/diarization fields are gone",
          'id="demucs_model"' not in html and 'id="diarize_model"' not in html
          and 'form.append(\'demucs_model\'' not in html)
    check("model change re-enables via updateTranslateBtn",
          "updateTranslateBtn();\n        updateSelectedModelActions();" in html)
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


def test_cleanup_skips_active_jobs() -> None:
    print("/cleanup skips active job dirs:")
    client = app.app.test_client()
    with tempfile.TemporaryDirectory() as td:
        import shutil
        from pathlib import Path as _P
        import tempfile as _tf
        # Build a temp dir named like a UI job dir inside the system temp root.
        active = _P(_tf.mkdtemp(prefix="qwen3_ui_active_"))
        try:
            with app._JOB_LOCK:
                app.JOBS["activejob"] = {"status": "running", "job_dir": str(active)}
            resp = client.post("/cleanup")
            check("cleanup succeeds", resp.status_code == 200, str(resp.status_code))
            check("running job's dir survives cleanup", active.exists(), str(active))
            with app._JOB_LOCK:
                app.JOBS["activejob"]["status"] = "done"
            resp = client.post("/cleanup")
            check("finished job's dir is cleaned", not active.exists())
            with app._JOB_LOCK:
                app.JOBS.pop("activejob", None)
        finally:
            shutil.rmtree(active, ignore_errors=True)


def main() -> int:
    test_markup_markers()
    test_keyboard_and_a11y_wiring()
    test_open_folder_route()
    test_cleanup_skips_active_jobs()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED: {FAILURES}")
        return 1
    print("All UI-polish checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
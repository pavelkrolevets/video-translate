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


def _make_upload_job(job_id: str, job_dir: Path, *, output_exists: bool = True,
                     input_path: Path | None = None) -> dict:
    """Register a fake upload job and build its on-disk layout."""
    input_path = input_path if input_path is not None else job_dir / "input_movie.mkv"
    input_path.write_bytes(b"src")
    output_path = job_dir / "movie.translated.mkv"
    if output_exists:
        output_path.write_bytes(b"dub")
    cache_dir = job_dir / "movie.translated.dubcache"
    cache_dir.mkdir(exist_ok=True)
    (cache_dir / "unit_000000.wav").write_bytes(b"unit")
    (job_dir / "movie.translated.timestamps.json").write_text("{}")
    job = {"status": "done", "input_path": str(input_path),
           "output_path": str(output_path), "job_dir": str(job_dir)}
    with app._JOB_LOCK:
        app.JOBS[job_id] = job
    return job


def test_cleanup_successful_job_temps() -> None:
    print("successful-job temp cleanup:")
    with tempfile.TemporaryDirectory() as td:
        job_dir = Path(td) / "qwen3_ui_fake"
        job_dir.mkdir()
        job = _make_upload_job("cleanup-ok", job_dir)
        app._cleanup_successful_job_temps("cleanup-ok")
        check("uploaded input removed on success", not Path(job["input_path"]).exists())
        check("dubcache removed on success",
              not (job_dir / "movie.translated.dubcache").exists())
        check("translated output kept for download",
              Path(job["output_path"]).is_file())
        check("downloadable sidecar kept",
              (job_dir / "movie.translated.timestamps.json").is_file())
        with app._JOB_LOCK:
            app.JOBS.pop("cleanup-ok", None)

        # Missing output -> nothing is trusted as successful, nothing deleted.
        job_dir2 = Path(td) / "qwen3_ui_missing"
        job_dir2.mkdir()
        job = _make_upload_job("cleanup-missing", job_dir2, output_exists=False)
        app._cleanup_successful_job_temps("cleanup-missing")
        check("missing output: input kept", Path(job["input_path"]).is_file())
        check("missing output: dubcache kept",
              (job_dir2 / "movie.translated.dubcache").is_dir())
        with app._JOB_LOCK:
            app.JOBS.pop("cleanup-missing", None)

        # Local-file job: the input lives outside the job dir and must survive.
        outside = Path(td) / "original.mkv"
        outside.write_bytes(b"src")
        job_dir3 = Path(td) / "qwen3_ui_local"
        job_dir3.mkdir()
        job = _make_upload_job("cleanup-local", job_dir3, input_path=outside)
        app._cleanup_successful_job_temps("cleanup-local")
        check("local-file input outside job dir is never deleted", outside.is_file())
        check("job-dir dubcache still cleaned", not (job_dir3 / "movie.translated.dubcache").exists())
        with app._JOB_LOCK:
            app.JOBS.pop("cleanup-local", None)

        # Input and output are the same path: the result must survive.
        job_dir4 = Path(td) / "qwen3_ui_same"
        job_dir4.mkdir()
        same = job_dir4 / "movie.translated.mkv"
        same.write_bytes(b"dub")
        with app._JOB_LOCK:
            app.JOBS["cleanup-same"] = {"status": "done", "input_path": str(same),
                                        "output_path": str(same), "job_dir": str(job_dir4)}
        app._cleanup_successful_job_temps("cleanup-same")
        check("output is never deleted, even when input == output", same.is_file())
        with app._JOB_LOCK:
            app.JOBS.pop("cleanup-same", None)

    app._cleanup_successful_job_temps("no-such-job")  # unknown job: no-op, no raise
    check("unknown job is a no-op", "no-such-job" not in app.JOBS)


def test_run_translation_success_cleans_temps() -> None:
    print("_run_translation cleans temp files only on success:")
    old_popen = app.subprocess.Popen

    def run_with_rc(job_id: str, job_dir: Path, rc: int) -> None:
        input_path = job_dir / "input_movie.mkv"
        input_path.write_bytes(b"src")
        output_path = job_dir / "movie.translated.mkv"
        output_path.write_bytes(b"dub")
        cache_dir = job_dir / "movie.translated.dubcache"
        cache_dir.mkdir(exist_ok=True)
        (cache_dir / "unit_000000.wav").write_bytes(b"unit")
        with app._JOB_LOCK:
            app.JOBS[job_id] = {"status": "queued", "log": [], "last_line": "",
                                "progress": {}, "created_at": 0.0,
                                "input_path": str(input_path),
                                "output_path": str(output_path),
                                "job_dir": str(job_dir), "stop_requested": False,
                                "proc": None, "error": None, "argv": []}

        class _FakePopen:
            def __init__(self, argv, **kwargs):
                self.stdout = ["[pipeline] Done."]
                self.returncode = None

            def wait(self, timeout=None):
                self.returncode = rc
                return rc

        app.subprocess.Popen = _FakePopen
        try:
            app._run_translation(job_id, input_path, output_path, "Uncle_Fu",
                                 "Russian", None, True, 30.0, False, False, None,
                                 False, None)
        finally:
            app.subprocess.Popen = old_popen

    with tempfile.TemporaryDirectory() as td:
        ok_dir = Path(td) / "ok"
        ok_dir.mkdir()
        run_with_rc("rt-ok", ok_dir, 0)
        with app._JOB_LOCK:
            check("rc 0 -> status done", app.JOBS["rt-ok"]["status"] == "done",
                  str(app.JOBS["rt-ok"].get("status")))
            app.JOBS.pop("rt-ok", None)
        check("rc 0: uploaded input removed", not (ok_dir / "input_movie.mkv").exists())
        check("rc 0: dubcache removed", not (ok_dir / "movie.translated.dubcache").exists())
        check("rc 0: output kept", (ok_dir / "movie.translated.mkv").is_file())

        fail_dir = Path(td) / "fail"
        fail_dir.mkdir()
        run_with_rc("rt-fail", fail_dir, 1)
        with app._JOB_LOCK:
            check("rc 1 -> status error", app.JOBS["rt-fail"]["status"] == "error",
                  str(app.JOBS["rt-fail"].get("status")))
            app.JOBS.pop("rt-fail", None)
        check("rc 1: input kept for retry/debugging",
              (fail_dir / "input_movie.mkv").is_file())
        check("rc 1: dubcache kept", (fail_dir / "movie.translated.dubcache").is_dir())


def main() -> int:
    test_markup_markers()
    test_keyboard_and_a11y_wiring()
    test_open_folder_route()
    test_cleanup_skips_active_jobs()
    test_cleanup_successful_job_temps()
    test_run_translation_success_cleans_temps()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED: {FAILURES}")
        return 1
    print("All UI-polish checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
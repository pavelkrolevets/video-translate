#!/usr/bin/env python3
"""Model-free tests for the stop/resume checkpoint flow.

No models, no GPU: the batch checkpoint lifecycle is driven with a stubbed
run_one (an interruption is simulated with KeyboardInterrupt, which the batch
loop deliberately does not catch), the /stop route is exercised against a real
`sleep` subprocess, and the UI checks only render the page and drive the routes
through Flask's test client with the pipeline subprocess stubbed out.

Run: .venv/bin/python tests/test_stop_resume.py
Exit code is 0 only if every check passed.
"""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pipeline  # noqa: E402  (imports torch/transformers once; no model is loaded)
import app  # noqa: E402  (flask + stdlib only; no model is loaded)

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok  ' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def parse(argv: list[str]):
    """Run pipeline.parse_args() with a patched sys.argv."""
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


def make_folder(td: str, names: list[str]) -> Path:
    folder = Path(td)
    for n in names:
        (folder / n).write_bytes(b"x")
    return folder


def ckpt_path(folder: Path) -> Path:
    return folder / pipeline.WORKSPACE_DIRNAME / pipeline.CHECKPOINT_NAME


def read_ckpt(folder: Path):
    p = ckpt_path(folder)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _make_output(folder: Path, name: str) -> None:
    """Simulate run_one's result: the dubbed output next to the source.

    Done-ness is reconciled against these outputs, not the checkpoint, so
    success stubs must create them or a resume would re-process the file.
    """
    (folder / (Path(name).stem + ".translated.mkv")).write_bytes(b"done")


def test_cli_resume_guard() -> None:
    print("--resume argument guard:")
    args, code, err = parse(["--resume"])
    check("--resume without --folder exits 2", code == 2, f"exit={code}")
    check("error names --folder", "--folder" in err, err.strip()[:120])

    args, code, err = parse(["--folder", "dir", "--resume"])
    check("--folder --resume parses", code == 0 and args is not None and args.resume,
          err.strip()[:120])


def test_checkpoint_lifecycle() -> None:
    print("checkpoint lifecycle (run_one stubbed):")
    with tempfile.TemporaryDirectory() as td:
        folder = make_folder(td, ["a.mkv", "b.mkv", "c.mkv"])
        args, code, err = parse(["--folder", str(folder)])
        assert code == 0, err

        seen: list[str] = []
        snapshots: list[list[str]] = []

        def stub(a) -> int:
            seen.append(str(a.input.name))
            _make_output(folder, str(a.input.name))
            # Snapshot the checkpoint as it looks after each completed file.
            data = read_ckpt(folder)
            snapshots.append(list(data["completed"]) if data else None)
            return 0

        old = pipeline.run_one
        pipeline.run_one = stub
        try:
            out, err_buf = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err_buf):
                rc = pipeline.run_batch(args)
        finally:
            pipeline.run_one = old

        check("all files processed", seen == ["a.mkv", "b.mkv", "c.mkv"], str(seen))
        check("batch succeeds", rc == 0, f"rc={rc}")
        check("checkpoint exists during the run", snapshots[0] == []
              and snapshots[1] == ["a.mkv"] and snapshots[2] == ["a.mkv", "b.mkv"],
              str(snapshots))
        check("checkpoint removed after a clean batch", not ckpt_path(folder).exists())


def test_already_translated_skipped() -> None:
    print("already-translated files skipped (output next to source):")
    with tempfile.TemporaryDirectory() as td:
        folder = make_folder(td, ["a.mkv", "b.mkv", "c.mkv"])
        # a.mkv was dubbed by an earlier clean batch (its checkpoint is gone).
        (folder / "a.translated.mkv").write_bytes(b"done")

        args, code, err = parse(["--folder", str(folder)])
        assert code == 0, err
        seen: list[str] = []
        out_lines: list[str] = []

        def stub(a) -> int:
            seen.append(str(a.input.name))
            return 0

        old = pipeline.run_one
        pipeline.run_one = stub
        try:
            out, err_buf = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err_buf):
                rc = pipeline.run_batch(args)
            out_lines = out.getvalue().splitlines()
        finally:
            pipeline.run_one = old

        check("file with an existing output is not re-processed",
              seen == ["b.mkv", "c.mkv"], str(seen))
        check("batch succeeds", rc == 0, f"rc={rc}")
        check("progress uses global positions (2/3, 3/3)",
              "[batch 2/3] b.mkv" in out_lines and "[batch 3/3] c.mkv" in out_lines,
              str(out_lines))
        check("per-file done lines printed",
              "[batch done 2/3] b.mkv" in out_lines
              and "[batch done 3/3] c.mkv" in out_lines, str(out_lines))
        check("final line counts the pre-done file",
              "Batch finished: 3/3 file(s) translated" in out_lines, str(out_lines))
        check("checkpoint removed after a clean batch", not ckpt_path(folder).exists())

    with tempfile.TemporaryDirectory() as td:
        folder = make_folder(td, ["a.mkv", "b.mkv"])
        (folder / "a.translated.mkv").write_bytes(b"done")
        (folder / "b.translated.mkv").write_bytes(b"done")
        args, code, err = parse(["--folder", str(folder)])
        assert code == 0, err
        seen2: list[str] = []
        pipeline.run_one = lambda a: seen2.append(str(a.input.name)) or 0
        try:
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                rc = pipeline.run_batch(args)
        finally:
            pipeline.run_one = old
        check("all already translated -> 0, nothing processed",
              rc == 0 and seen2 == [], f"rc={rc} seen={seen2}")


def test_batch_failed_line() -> None:
    print("batch failure marker (rc != 0):")
    with tempfile.TemporaryDirectory() as td:
        folder = make_folder(td, ["a.mkv", "b.mkv"])

        def stub_fail_one(a) -> int:
            return 1 if a.input.name == "b.mkv" else 0

        args, code, err = parse(["--folder", str(folder)])
        assert code == 0, err
        old = pipeline.run_one
        pipeline.run_one = stub_fail_one
        try:
            out, err_buf = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err_buf):
                rc = pipeline.run_batch(args)
        finally:
            pipeline.run_one = old
        lines = out.getvalue().splitlines()
        check("batch with one failure returns 1", rc == 1, f"rc={rc}")
        check("[batch failed 2/2] printed",
              "[batch failed 2/2] b.mkv" in lines, str(lines))
        check("final line counts only the success",
              "Batch finished: 1/2 file(s) translated" in lines, str(lines))
        check("checkpoint kept for the failed file",
              read_ckpt(folder) is not None
              and read_ckpt(folder)["completed"] == ["a.mkv"], str(read_ckpt(folder)))


def test_status_started_fields() -> None:
    print("/status started/embed_subtitles fields:")
    client = app.app.test_client()
    with app._JOB_LOCK:
        app.JOBS["startedjob"] = {
            "status": "running", "log": [], "last_line": "", "progress": {},
            "created_at": time.time() - 10, "started_at": time.time() - 4,
            "input_path": "/videos/clip.mkv", "output_path": None,
            "job_dir": None, "folder": None, "local_file": "/videos/clip.mkv",
            "stop_requested": False, "proc": None, "error": None, "argv": [],
            "embed_subtitles": False,
        }
        app.JOBS["queuedjob"] = dict(app.JOBS["startedjob"], status="queued",
                                     started_at=None, embed_subtitles=True,
                                     input_path=None, local_file=None)
    try:
        data = client.get("/status/startedjob").get_json()
        check("started job reports started + started_elapsed",
              data.get("started") is True and data.get("started_elapsed", 0) >= 3.0
              and data.get("elapsed", 0) >= data["started_elapsed"], str(data))
        check("embed_subtitles reported", data.get("embed_subtitles") is False, str(data))
        check("input_name from input_path", data.get("input_name") == "clip.mkv", str(data))
        data = client.get("/status/queuedjob").get_json()
        check("queued job reports not started",
              data.get("started") is False and data.get("started_elapsed") == 0.0, str(data))
    finally:
        with app._JOB_LOCK:
            app.JOBS.pop("startedjob", None)
            app.JOBS.pop("queuedjob", None)


def test_stop_then_resume() -> None:
    print("stop (interrupt) then resume:")
    with tempfile.TemporaryDirectory() as td:
        folder = make_folder(td, ["a.mkv", "b.mkv", "c.mkv", "d.mkv"])
        args, code, err = parse(["--folder", str(folder)])
        assert code == 0, err

        # First run: a.mkv and b.mkv complete, then the process is "killed"
        # while working on c.mkv (KeyboardInterrupt is not caught by the loop).
        seen1: list[str] = []

        def stub_interrupt(a) -> int:
            name = str(a.input.name)
            seen1.append(name)
            if name == "c.mkv":
                raise KeyboardInterrupt
            _make_output(folder, name)
            return 0

        old = pipeline.run_one
        pipeline.run_one = stub_interrupt
        try:
            out, err_buf = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err_buf):
                try:
                    pipeline.run_batch(args)
                except KeyboardInterrupt:
                    pass
        finally:
            pipeline.run_one = old

        check("first run reached the interrupted file", seen1 == ["a.mkv", "b.mkv", "c.mkv"],
              str(seen1))
        data = read_ckpt(folder)
        check("checkpoint kept after the stop", data is not None)
        check("checkpoint lists exactly the completed files",
              data is not None and data["completed"] == ["a.mkv", "b.mkv"],
              str(data and data.get("completed")))
        check("checkpoint records the folder",
              data is not None and data["folder"] == str(folder.resolve()))

        # Resume: only the remaining files are attempted, then the checkpoint
        # is cleaned up.
        rargs, code, err = parse(["--folder", str(folder), "--resume"])
        assert code == 0, err
        seen2: list[str] = []

        def stub_resume(a) -> int:
            seen2.append(str(a.input.name))
            _make_output(folder, str(a.input.name))
            return 0

        pipeline.run_one = stub_resume
        try:
            out, err_buf = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err_buf):
                rc = pipeline.run_batch(rargs)
        finally:
            pipeline.run_one = old

        check("resume skips completed files", seen2 == ["c.mkv", "d.mkv"], str(seen2))
        check("resume succeeds", rc == 0, f"rc={rc}")
        check("checkpoint cleaned up after a complete resume",
              not ckpt_path(folder).exists())


def test_resume_edge_cases() -> None:
    print("resume edge cases:")
    with tempfile.TemporaryDirectory() as td:
        folder = make_folder(td, ["a.mkv"])
        args, code, err = parse(["--folder", str(folder), "--resume"])
        assert code == 0, err
        out, err_buf = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err_buf):
            rc = pipeline.run_batch(args)
        check("--resume without a checkpoint exits 2", rc == 2, f"rc={rc}")
        check("error explains how to start fresh", "run without --resume" in err_buf.getvalue(),
              err_buf.getvalue()[-200:])

    with tempfile.TemporaryDirectory() as td:
        folder = make_folder(td, ["a.mkv", "b.mkv"])
        # Leave a checkpoint behind as if a previous run was stopped.
        args, code, err = parse(["--folder", str(folder)])
        assert code == 0, err
        pipeline._write_checkpoint(ckpt_path(folder), folder.resolve(), args, ["a.mkv"])

        seen: list[str] = []

        def stub(a) -> int:
            seen.append(str(a.input.name))
            return 0

        old = pipeline.run_one
        pipeline.run_one = stub
        try:
            # Different options (speaker) must be refused.
            oargs, code, err = parse(["--folder", str(folder), "--resume",
                                      "--speaker", "Vivian"])
            assert code == 0, err
            out, err_buf = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err_buf):
                rc = pipeline.run_batch(oargs)
            check("--resume with different options exits 2", rc == 2, f"rc={rc}")
            check("error mentions different options",
                  "different options" in err_buf.getvalue(), err_buf.getvalue()[-200:])
            check("nothing was processed on the refused resume", seen == [], str(seen))

            # Everything already completed -> nothing to do, checkpoint removed.
            _make_output(folder, "a.mkv")
            _make_output(folder, "b.mkv")
            pipeline._write_checkpoint(ckpt_path(folder), folder.resolve(), args,
                                       ["a.mkv", "b.mkv"])
            rargs, code, err = parse(["--folder", str(folder), "--resume"])
            assert code == 0, err
            out, err_buf = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err_buf):
                rc = pipeline.run_batch(rargs)
            check("resume with everything done returns 0", rc == 0, f"rc={rc}")
            check("checkpoint removed when there is nothing to resume",
                  not ckpt_path(folder).exists())
            check("no file processed when there is nothing to resume", seen == [], str(seen))

            # A failing file keeps the checkpoint so resume can retry it.
            # (Remove the outputs from the previous sub-case, else the batch
            # would correctly see nothing to do.)
            for n in ("a.mkv", "b.mkv"):
                (folder / (Path(n).stem + ".translated.mkv")).unlink(missing_ok=True)
            pipeline._write_checkpoint(ckpt_path(folder), folder.resolve(), args, [])

            def stub_fail(a) -> int:
                return 1

            pipeline.run_one = stub_fail
            out, err_buf = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err_buf):
                rc = pipeline.run_batch(args)
            check("batch with a failure returns 1", rc == 1, f"rc={rc}")
            data = read_ckpt(folder)
            check("checkpoint kept when a file failed", data is not None
                  and data["completed"] == [], str(data))
        finally:
            pipeline.run_one = old


def test_ui_stop_route() -> None:
    print("UI /stop route:")
    client = app.app.test_client()

    # Running job with a real subprocess: the route must kill the process group.
    proc = subprocess.Popen(["sleep", "30"], start_new_session=True)
    with app._JOB_LOCK:
        app.JOBS["stop-run"] = {"status": "running", "log": [], "last_line": "",
                                "progress": {}, "created_at": time.time(),
                                "input_path": None, "output_path": None,
                                "job_dir": None, "folder": None,
                                "stop_requested": False, "proc": proc,
                                "error": None, "argv": []}
    resp = client.post("/stop/stop-run")
    check("stop on a running job returns 200", resp.status_code == 200
          and resp.get_json().get("stopped") is True, str(resp.status_code))
    rc = proc.wait(timeout=10)
    check("pipeline process was terminated", rc == -15, f"rc={rc}")
    with app._JOB_LOCK:
        check("stop_requested recorded", app.JOBS["stop-run"].get("stop_requested") is True)
        app.JOBS.pop("stop-run", None)

    # Queued job (no process yet): stopped immediately, runner will not start.
    with app._JOB_LOCK:
        app.JOBS["stop-queued"] = {"status": "queued", "log": [], "last_line": "",
                                   "progress": {}, "created_at": time.time(),
                                   "input_path": None, "output_path": None,
                                   "job_dir": None, "folder": None,
                                   "stop_requested": False, "proc": None,
                                   "error": None, "argv": []}
    resp = client.post("/stop/stop-queued")
    check("stop on a queued job returns 200", resp.status_code == 200
          and resp.get_json().get("queued_cancelled") is True, str(resp.status_code))
    with app._JOB_LOCK:
        check("queued job status is stopped",
              app.JOBS["stop-queued"].get("status") == "stopped")
        app.JOBS.pop("stop-queued", None)

    # A finished job cannot be stopped.
    with app._JOB_LOCK:
        app.JOBS["stop-done"] = {"status": "done", "log": [], "last_line": "",
                                 "progress": {}, "created_at": time.time(),
                                 "input_path": None, "output_path": None,
                                 "job_dir": None, "folder": None,
                                 "stop_requested": False, "proc": None,
                                 "error": None, "argv": []}
    resp = client.post("/stop/stop-done")
    check("stop on a done job returns 409", resp.status_code == 409, str(resp.status_code))
    with app._JOB_LOCK:
        app.JOBS.pop("stop-done", None)

    resp = client.post("/stop/no-such-job")
    check("stop on an unknown job returns 404", resp.status_code == 404, str(resp.status_code))


def test_ui_resume_route() -> None:
    print("UI /resume route:")
    client = app.app.test_client()

    captured: list[tuple] = []
    done = threading.Event()
    old_runner = app._run_translation

    def stub_runner(job_id, input_path, output_path, *rest):
        captured.append(rest[-2])  # resume; the /resume route omits local_file
        done.set()

    app._run_translation = stub_runner
    try:
        with app._JOB_LOCK:
            app.JOBS["r-stop"] = {
                "status": "stopped", "log": [], "last_line": "", "progress": {},
                "created_at": time.time(), "input_path": None, "output_path": None,
                "job_dir": None, "folder": "/tmp/some-folder",
                "stop_requested": True, "proc": None, "error": None, "argv": [],
                "speaker": "Vivian", "language": "German", "source_language": "English",
                "translate_model": None, "embed_subtitles": True,
                "original_volume": 30.0, "no_qa": False, "no_phrase_level": False,
                "no_diarize": False, "demucs_model": None,
            }
            app.JOBS["r-running"] = dict(app.JOBS["r-stop"], status="running")
            app.JOBS["r-single"] = dict(app.JOBS["r-stop"], status="stopped",
                                        folder=None)

        resp = client.post("/resume/r-stop")
        check("resume on a stopped folder job returns 200", resp.status_code == 200,
              str(resp.status_code))
        new_id = resp.get_json().get("job_id")
        check("new job id returned", bool(new_id))
        check("runner called with resume=True", done.wait(timeout=5)
              and captured and captured[-1] is True, str(captured))
        with app._JOB_LOCK:
            new_job = app.JOBS.get(new_id, {})
            check("new job inherits the folder and options",
                  new_job.get("folder") == "/tmp/some-folder"
                  and new_job.get("speaker") == "Vivian"
                  and new_job.get("language") == "German"
                  and new_job.get("source_language") == "English"
                  and new_job.get("resume_of") == "r-stop")
            app.JOBS.pop(new_id, None)

        resp = client.post("/resume/r-running")
        check("resume on a running job returns 409", resp.status_code == 409,
              str(resp.status_code))
        resp = client.post("/resume/r-single")
        check("resume on a stopped single-file job returns 409", resp.status_code == 409,
              str(resp.status_code))
        resp = client.post("/resume/no-such-job")
        check("resume on an unknown job returns 404", resp.status_code == 404,
              str(resp.status_code))
        with app._JOB_LOCK:
            for k in ("r-stop", "r-running", "r-single"):
                app.JOBS.pop(k, None)
    finally:
        app._run_translation = old_runner


def test_ui_argv_and_markup() -> None:
    print("UI resume argv + markup:")
    captured: list[list[str]] = []

    class _FakePopen:
        def __init__(self, argv, **kwargs):
            captured.append(argv)
            self.stdout = None  # makes _run_translation bail out right after recording argv

    old_popen = app.subprocess.Popen
    app.subprocess.Popen = _FakePopen
    try:
        for resume in (True, False):
            with app._JOB_LOCK:
                app.JOBS["smoke"] = {"status": "queued", "log": [], "last_line": "",
                                     "progress": {}, "created_at": 0.0,
                                     "input_path": None, "output_path": None,
                                     "job_dir": None, "folder": "/tmp/folder",
                                     "stop_requested": False, "proc": None,
                                     "error": None, "argv": []}
            app._run_translation("smoke", None, None, "Uncle_Fu", "Russian", None,
                                 True, 30.0, False, False, None, False, None,
                                 "/tmp/folder", resume)
            argv = captured[-1]
            if resume:
                check("resume=True adds --resume", "--resume" in argv, " ".join(argv))
            else:
                check("resume=False adds no --resume", "--resume" not in argv,
                      " ".join(argv))
            with app._JOB_LOCK:
                app.JOBS.pop("smoke", None)
    finally:
        app.subprocess.Popen = old_popen

    html = app.app.test_client().get("/").get_data(as_text=True)
    check("page has the stop button", 'id="stop-btn"' in html)
    check("page has the resume button", 'id="resume-btn"' in html)
    check("page calls /stop", "'/stop/' + currentJobId" in html)
    check("page calls /resume", "'/resume/' + currentJobId" in html)
    check("page handles the stopped status", "data.status === 'stopped'" in html)
    check("stopped dot style exists", ".dot.stopped" in html)


def main() -> int:
    test_cli_resume_guard()
    test_checkpoint_lifecycle()
    test_already_translated_skipped()
    test_batch_failed_line()
    test_status_started_fields()
    test_stop_then_resume()
    test_resume_edge_cases()
    test_ui_stop_route()
    test_ui_resume_route()
    test_ui_argv_and_markup()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED: {FAILURES}")
        return 1
    print("All stop/resume checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
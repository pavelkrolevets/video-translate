#!/usr/bin/env python3
"""Model-free tests for the --folder batch mode (pipeline.py) and the UI folder field.

No models, no GPU and no real pipeline runs: the folder scan is pure file
system logic, the --folder argument guards are pure validation, the batch loop
is driven with a stubbed run_one, and the UI checks only render the page and
exercise the /translate route through Flask's test client with the pipeline
subprocess stubbed out.

Run: .venv/bin/python tests/test_folder_batch.py
Exit code is 0 only if every check passed.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import threading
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


def test_collect_media_files() -> None:
    print("folder scan:")
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        (folder / "b.mkv").write_bytes(b"x")
        (folder / "A.MP4").write_bytes(b"x")          # extension matching is case-insensitive
        (folder / "c.txt").write_bytes(b"x")           # not media
        (folder / "d.translated.mkv").write_bytes(b"x")  # previous batch output -> skipped
        (folder / "e.wav").write_bytes(b"x")           # audio files are accepted too
        (folder / "noext").write_bytes(b"x")           # no extension -> skipped
        sub = folder / "sub"
        sub.mkdir()
        (sub / "f.mkv").write_bytes(b"x")              # subdirectories are not scanned

        got = [p.name for p in pipeline.collect_media_files(folder)]
        check("sorted media files only, outputs excluded",
              got == ["A.MP4", "b.mkv", "e.wav"], str(got))


def test_cli_folder_guards() -> None:
    print("--folder argument guards:")
    args, code, err = parse(["--folder", "some/dir"])
    check("--folder alone parses", code == 0 and args is not None
          and str(args.folder) == "some/dir" and args.input is None, err.strip()[:120])

    args, code, err = parse([])
    check("no input and no --folder exits 2", code == 2, f"exit={code}")
    check("error mentions both options",
          "input file or --folder" in err, err.strip()[:120])

    args, code, err = parse(["input.mkv", "--folder", "dir"])
    check("input + --folder exits 2", code == 2, f"exit={code}")
    check("error says not both", "not both" in err, err.strip()[:120])

    for extra, label in ((["--output", "out.mkv"], "--output"),
                         (["--in-place"], "--in-place"),
                         (["--update"], "--update"),
                         (["--update-sidecar", "x.json"], "--update-sidecar")):
        args, code, err = parse(["--folder", "dir"] + extra)
        check(f"--folder + {label} exits 2", code == 2, f"exit={code}")
        check(f"error names {label}", label in err, err.strip()[:120])

    args, code, err = parse(["input.mkv"])
    check("plain single-file run still parses", code == 0 and args is not None
          and str(args.input) == "input.mkv" and args.folder is None, err.strip()[:120])


def test_batch_loop() -> None:
    print("batch loop (run_one stubbed):")
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        for name in ("z.mkv", "a.mkv", "m.mp4"):
            (folder / name).write_bytes(b"x")

        args, code, err = parse(["--folder", str(folder)])
        assert code == 0, err

        seen: list[str] = []
        results = {"a.mkv": 1}  # a.mkv fails with exit code 1; z.mkv can be made to raise

        def stub_run_one(a) -> int:
            seen.append(str(a.input.name))
            rc = results.get(str(a.input.name), 0)
            if rc == "raise":
                raise RuntimeError("boom")
            return rc

        old_run_one = pipeline.run_one
        pipeline.run_one = stub_run_one
        try:
            out, err_buf = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err_buf):
                rc = pipeline.run_batch(args)
        finally:
            pipeline.run_one = old_run_one

        check("every file attempted in sorted order", seen == ["a.mkv", "m.mp4", "z.mkv"], str(seen))
        check("one failed file still returns 1", rc == 1, f"rc={rc}")
        check("summary printed", "2/3 file(s) translated" in out.getvalue(), out.getvalue()[-200:])
        check("failure listed on stderr", "a.mkv" in err_buf.getvalue(), err_buf.getvalue()[-200:])

        # An exception inside one file must not stop the batch.
        results["z.mkv"] = "raise"
        seen.clear()
        old_run_one = pipeline.run_one
        pipeline.run_one = stub_run_one
        try:
            out, err_buf = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err_buf):
                rc = pipeline.run_batch(args)
        finally:
            pipeline.run_one = old_run_one
        check("exception in one file does not stop the batch",
              seen == ["a.mkv", "m.mp4", "z.mkv"] and rc == 1, str(seen))
        check("exception message reported", "boom" in err_buf.getvalue(), err_buf.getvalue()[-200:])

        # All-success run returns 0.
        results.clear()
        seen.clear()
        pipeline.run_one = stub_run_one
        try:
            out, err_buf = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err_buf):
                rc = pipeline.run_batch(args)
        finally:
            pipeline.run_one = old_run_one
        check("all files ok returns 0", rc == 0 and "3/3 file(s) translated" in out.getvalue(),
              f"rc={rc}")

    with tempfile.TemporaryDirectory() as td:
        empty = Path(td) / "empty"
        empty.mkdir()
        args, code, err = parse(["--folder", str(empty)])
        assert code == 0, err
        out, err_buf = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err_buf):
            rc = pipeline.run_batch(args)
        check("empty folder returns 2", rc == 2, f"rc={rc}")
        check("empty folder error printed", "no media files" in err_buf.getvalue(),
              err_buf.getvalue()[-200:])

    args, code, err = parse(["--folder", "/nonexistent/folder/xyz"])
    assert code == 0, err
    out, err_buf = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err_buf):
        rc = pipeline.run_batch(args)
    check("missing folder returns 2", rc == 2, f"rc={rc}")
    check("missing folder error printed", "not a directory" in err_buf.getvalue(),
          err_buf.getvalue()[-200:])


def test_ui_folder_route() -> None:
    print("UI /translate folder route:")
    client = app.app.test_client()

    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        (folder / "movie.mkv").write_bytes(b"x")

        captured: list[tuple] = []
        done = threading.Event()
        old_runner = app._run_translation

        def stub_runner(job_id, input_path, output_path, *rest):
            # rest: speaker, language, translate_model, embed_subtitles,
            # original_volume, no_qa, no_phrase_level, demucs_model,
            # no_diarize, source_language, folder, resume, ...
            captured.append((str(job_id), input_path, output_path, rest[10], rest[11]))
            done.set()

        app._run_translation = stub_runner
        try:
            resp = client.post("/translate", data={"folder": str(folder)})
            check("folder POST accepted", resp.status_code == 200, str(resp.status_code))
            job_id = resp.get_json().get("job_id")
            check("job id returned", bool(job_id))
            check("runner called once", done.wait(timeout=5) and len(captured) == 1)
            jid, inp, out, folder_arg, resume_arg = captured[0]
            check("runner got folder, no input/output paths",
                  inp is None and out is None and folder_arg == str(folder),
                  f"{inp}, {out}, {folder_arg}")
            check("fresh run passes resume=False", resume_arg is False, str(resume_arg))

            done.clear()
            resp = client.post("/translate",
                               data={"folder": str(folder), "resume": "true"})
            check("resume POST accepted", resp.status_code == 200, str(resp.status_code))
            check("resume runner called", done.wait(timeout=5) and len(captured) == 2)
            jid2, _, _, folder_arg2, resume_arg2 = captured[-1]
            check("resume flag reaches the runner",
                  folder_arg2 == str(folder) and resume_arg2 is True,
                  f"{folder_arg2}, {resume_arg2}")
            with app._JOB_LOCK:
                app.JOBS.pop(jid2, None)
            with app._JOB_LOCK:
                job = dict(app.JOBS.get(jid, {}))
            check("job registered as folder job",
                  job.get("folder") == str(folder)
                  and job.get("input_path") is None
                  and job.get("output_path") is None
                  and job.get("job_dir") is None)
            resp = client.get(f"/status/{jid}")
            check("status exposes the folder flag",
                  resp.get_json().get("folder") == str(folder))
            with app._JOB_LOCK:
                app.JOBS[jid]["status"] = "done"
            resp = client.get(f"/download/{jid}")
            check("download 404s for folder job", resp.status_code == 404,
                  str(resp.status_code))
            resp = client.get(f"/download-timestamps/{jid}")
            check("timestamps 404 for folder job", resp.status_code == 404,
                  str(resp.status_code))
            resp = client.get(f"/download-subtitles/{jid}")
            check("subtitles 404 for folder job", resp.status_code == 404,
                  str(resp.status_code))
            with app._JOB_LOCK:
                app.JOBS.pop(jid, None)

            resp = client.post("/translate", data={"folder": "/nonexistent/folder/xyz"})
            check("missing folder rejected", resp.status_code == 400
                  and "Folder not found" in resp.get_json().get("error", ""),
                  str(resp.get_json()))

            with tempfile.TemporaryDirectory() as td2:
                empty = Path(td2)
                (empty / "readme.txt").write_bytes(b"x")
                resp = client.post("/translate", data={"folder": str(empty)})
                check("folder without media rejected", resp.status_code == 400
                      and "No media files" in resp.get_json().get("error", ""),
                      str(resp.get_json()))

            resp = client.post("/translate",
                               data={"folder": str(folder),
                                     "video": (io.BytesIO(b"x"), "a.mkv")},
                               content_type="multipart/form-data")
            check("file + folder rejected", resp.status_code == 400
                  and "not both" in resp.get_json().get("error", ""),
                  str(resp.get_json()))

            resp = client.post("/translate", data={})
            check("empty POST still rejected", resp.status_code == 400,
                  str(resp.status_code))
        finally:
            app._run_translation = old_runner


def test_folder_info_endpoint() -> None:
    print("UI /folder-info route:")
    client = app.app.test_client()

    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        (folder / "a.mkv").write_bytes(b"x")
        (folder / "b.mp4").write_bytes(b"x")
        (folder / "c.wav").write_bytes(b"x")
        (folder / "notes.txt").write_bytes(b"x")            # not media
        (folder / "a.translated.mkv").write_bytes(b"x")     # batch output -> excluded

        # a.mkv is done via an output file next to it. c.wav is listed in the
        # checkpoint but has NO output file: picking the folder re-checks the
        # actual translated files, so it counts as remaining again.
        ckpt = {"version": 1, "folder": str(folder),
                "completed": ["c.wav"], "options": {"language": "Russian"}}
        ws_ckpt = folder / ".translate" / "checkpoint.json"
        ws_ckpt.parent.mkdir(parents=True, exist_ok=True)
        ws_ckpt.write_text(json.dumps(ckpt), encoding="utf-8")

        resp = client.get("/folder-info", query_string={"path": str(folder)})
        check("GET /folder-info returns 200", resp.status_code == 200,
              str(resp.status_code))
        data = resp.get_json()
        check("total counts media only", data.get("total") == 3, str(data))
        check("done counts actual outputs only, not checkpoint claims",
              data.get("done") == 1, str(data))
        check("remaining is total - done", data.get("remaining") == 2, str(data))
        flags = {f["name"]: f["done"] for f in data.get("files", [])}
        check("per-file done flags",
              flags == {"a.mkv": True, "b.mp4": False, "c.wav": False}, str(flags))
        cp = data.get("checkpoint", {})
        check("checkpoint reported as valid",
              cp.get("exists") and cp.get("valid") and cp.get("completed") == 1,
              str(cp))

        # Corrupt checkpoint: reported as invalid, the call still succeeds.
        ws_ckpt.write_text("{not json", encoding="utf-8")
        resp = client.get("/folder-info", query_string={"path": str(folder)})
        data = resp.get_json()
        cp = data.get("checkpoint", {})
        check("corrupt checkpoint -> 200 with invalid flag",
              resp.status_code == 200 and cp.get("exists") and not cp.get("valid"),
              str(data))
        check("corrupt checkpoint contributes no done files",
              data.get("done") == 1, str(data))

        # A checkpoint written for another folder is invalid.
        ckpt["folder"] = "/some/other/folder"
        ws_ckpt.write_text(json.dumps(ckpt), encoding="utf-8")
        resp = client.get("/folder-info", query_string={"path": str(folder)})
        data = resp.get_json()
        check("mismatched checkpoint folder -> invalid",
              not data.get("checkpoint", {}).get("valid"), str(data))

        # Legacy root checkpoint (pre-.translate/ runs) is still reported.
        ws_ckpt.unlink()
        ckpt["folder"] = str(folder)
        ckpt["completed"] = ["c.wav"]
        (folder / ".translate_checkpoint.json").write_text(
            json.dumps(ckpt), encoding="utf-8")
        resp = client.get("/folder-info", query_string={"path": str(folder)})
        data = resp.get_json()
        check("legacy root checkpoint still valid",
              data.get("checkpoint", {}).get("valid")
              and data.get("checkpoint", {}).get("completed") == 1, str(data))
        # A corrupt new record must not shadow the valid legacy one.
        ws_ckpt.write_text("{torn write", encoding="utf-8")
        resp = client.get("/folder-info", query_string={"path": str(folder)})
        data = resp.get_json()
        check("corrupt new checkpoint falls through to legacy",
              data.get("checkpoint", {}).get("valid")
              and data.get("checkpoint", {}).get("completed") == 1, str(data))
        ws_ckpt.unlink()
        (folder / ".translate_checkpoint.json").unlink()

        resp = client.get("/folder-info",
                          query_string={"path": str(folder / "missing")})
        check("missing folder -> 400", resp.status_code == 400
              and "Folder not found" in resp.get_json().get("error", ""),
              str(resp.get_json()))

        resp = client.get("/folder-info")
        check("missing path -> 400", resp.status_code == 400
              and "No folder path" in resp.get_json().get("error", ""),
              str(resp.get_json()))


def test_ui_folder_plumbing() -> None:
    print("UI folder argv plumbing:")
    import inspect

    params = list(inspect.signature(app._run_translation).parameters)
    check("_run_translation takes folder before resume",
          params.index("folder") < params.index("resume"), str(params))

    captured: list[list[str]] = []

    class _FakePopen:
        def __init__(self, argv, **kwargs):
            captured.append(argv)
            self.stdout = None  # makes _run_translation bail out right after recording argv

    old_popen = app.subprocess.Popen
    app.subprocess.Popen = _FakePopen
    try:
        with app._JOB_LOCK:
            app.JOBS["smoke"] = {"status": "queued", "log": [], "last_line": "",
                                 "progress": {}, "created_at": 0.0,
                                 "input_path": None, "output_path": None,
                                 "job_dir": None, "folder": "/tmp/folder",
                                 "error": None, "argv": []}
        app._run_translation("smoke", None, None, "Uncle_Fu", "Russian", None,
                             True, 30.0, False, False, None, False, None, "/tmp/folder")
        argv = captured[-1]
        check("argv uses --folder", "--folder" in argv and argv[argv.index("--folder") + 1] == "/tmp/folder",
              " ".join(argv))
        check("folder argv has no --output", "--output" not in argv, " ".join(argv))
        check("folder argv has no positional input",
              len(argv) == 3 or not argv[2].endswith(".mkv"), " ".join(argv))
        check("fresh folder run has no --resume", "--resume" not in argv, " ".join(argv))

        app._run_translation("smoke", None, None, "Uncle_Fu", "Russian", None,
                             True, 30.0, False, False, None, False, None,
                             "/tmp/folder", True)
        argv = captured[-1]
        check("resume=True appends --resume", "--resume" in argv, " ".join(argv))
        with app._JOB_LOCK:
            app.JOBS.pop("smoke", None)
    finally:
        app.subprocess.Popen = old_popen

    html = app.app.test_client().get("/").get_data(as_text=True)
    check("page shows the picked folder", 'id="folder-name"' in html and "selectedFolder" in html)
    check("page submits the folder field", "form.append('folder', folder)" in html)
    check("page hides download links for folder jobs", "data.folder" in html)
    check("page has the folder info line",
          'id="folder-meta"' in html and 'id="folder-info"' in html
          and "refreshFolderInfo" in html)
    check("page has the resume-batch button (resume only with a valid checkpoint)",
          'id="resume-folder-btn"' in html and "lastFolderInfo" in html
          and "checkpoint.valid" in html)
    check("page submits the resume flag", "form.append('resume', 'true')" in html)


def test_batch_state_file() -> None:
    print("batch state file (.translate/state.json in the folder):")
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        for name in ("z.mkv", "a.mkv", "m.mp4"):
            (folder / name).write_bytes(b"x")

        args, code, err = parse(["--folder", str(folder)])
        assert code == 0, err
        results = {"a.mkv": 1}

        def stub_run_one(a) -> int:
            rc = results.get(str(a.input.name), 0)
            if rc == 0:  # simulate run_one's outputs: MKV next to source,
                # sidecars + dubcache in .translate/files/<stem>/
                (folder / (a.input.stem + ".translated.mkv")).write_bytes(b"dub")
                (folder / ".translate" / "files" / a.input.name
                 / (a.input.stem + ".translated.dubcache")).mkdir(parents=True)
            return rc

        old_run_one = pipeline.run_one
        pipeline.run_one = stub_run_one
        try:
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                rc = pipeline.run_batch(args)
        finally:
            pipeline.run_one = old_run_one

        check("batch with a failure returns 1", rc == 1, f"rc={rc}")
        state_path = folder / ".translate" / "state.json"
        check("state file written inside .translate/", state_path.is_file(), str(state_path))
        check("no legacy state file at the folder root",
              not (folder / ".translate_state.json").exists())
        state = json.loads(state_path.read_text(encoding="utf-8"))
        check("state records done files", state.get("done") == ["m.mp4", "z.mkv"], str(state))
        check("state records the failure", len(state.get("failed", [])) == 1
              and state["failed"][0].startswith("a.mkv"), str(state))
        check("state lists workspace temp files (dubcaches)",
              state.get("temp_files") == ["files/m.mp4/m.translated.dubcache",
                                          "files/z.mkv/z.translated.dubcache"],
              str(state))
        check("checkpoint kept after a failure",
              (folder / ".translate" / "checkpoint.json").exists())

        # Finish the batch without --resume: a.mkv is retried (no output yet),
        # the state file persists and the checkpoint is removed on success.
        results.clear()
        pipeline.run_one = stub_run_one
        try:
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                rc = pipeline.run_batch(args)
        finally:
            pipeline.run_one = old_run_one
        check("second run completes", rc == 0, f"rc={rc}")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        check("state persists after a clean batch with all done",
              sorted(state.get("done", [])) == ["a.mkv", "m.mp4", "z.mkv"]
              and state.get("failed") == [], str(state))
        check("checkpoint removed on success",
              not (folder / ".translate" / "checkpoint.json").exists())

        # A stale checkpoint claiming a.mkv done (output deleted) must not
        # skip re-translating it: done-ness is reconciled against outputs.
        (folder / "a.translated.mkv").unlink()
        ckpt = {"version": 1, "folder": str(folder.resolve()),
                "completed": ["a.mkv", "m.mp4", "z.mkv"], "options": None}
        # Options must match a real run's fingerprint or --resume refuses.
        args2, code, err = parse(["--folder", str(folder), "--resume"])
        assert code == 0, err
        ckpt["options"] = pipeline._batch_options_fingerprint(args2)
        ws_ckpt = folder / ".translate" / "checkpoint.json"
        ws_ckpt.write_text(json.dumps(ckpt), encoding="utf-8")
        seen = []
        def stub2(a) -> int:
            seen.append(str(a.input.name))
            (folder / (a.input.stem + ".translated.mkv")).write_bytes(b"dub")
            return 0
        pipeline.run_one = stub2
        try:
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                rc = pipeline.run_batch(args2)
        finally:
            pipeline.run_one = old_run_one
        check("stale checkpoint entry is re-translated, others skipped",
              rc == 0 and seen == ["a.mkv"], f"rc={rc} seen={seen}")


def test_folder_info_state() -> None:
    print("UI /folder-info state reconciliation:")
    client = app.app.test_client()
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        (folder / "a.mkv").write_bytes(b"x")
        (folder / "b.mp4").write_bytes(b"x")
        # State claims both done, but only b.mp4 has an output: a.mkv must
        # show as remaining and the state as stale.
        state = {"version": 1, "folder": str(folder), "updated_at": 123.0,
                 "total": 2, "done": ["a.mkv", "b.mp4"], "failed": ["a.mkv: boom"],
                 "options": None, "temp_files": ["b.translated.dubcache"]}
        state_path = folder / ".translate" / "state.json"
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(state), encoding="utf-8")
        (folder / "b.translated.mkv").write_bytes(b"dub")
        resp = client.get("/folder-info", query_string={"path": str(folder)})
        data = resp.get_json()
        check("done reconciled against outputs", data.get("done") == 1, str(data))
        flags = {f["name"]: f["done"] for f in data.get("files", [])}
        check("per-file flags reconcile", flags == {"a.mkv": False, "b.mp4": True}, str(flags))
        st = data.get("state", {})
        check("state reported valid", st.get("exists") and st.get("valid"), str(st))
        check("state done/failed/temp_files echoed",
              st.get("done") == 2 and st.get("failed") == ["a.mkv: boom"]
              and st.get("temp_files") == ["b.translated.dubcache"], str(st))
        check("state flagged stale when an output is missing", st.get("stale") is True, str(st))

        # Create the missing output: state is no longer stale.
        (folder / "a.translated.mkv").write_bytes(b"dub")
        resp = client.get("/folder-info", query_string={"path": str(folder)})
        data = resp.get_json()
        check("state not stale once outputs exist",
              data.get("state", {}).get("stale") is False and data.get("done") == 2, str(data))


def main() -> int:
    test_collect_media_files()
    test_cli_folder_guards()
    test_batch_loop()
    test_ui_folder_route()
    test_folder_info_endpoint()
    test_batch_state_file()
    test_folder_info_state()
    test_ui_folder_plumbing()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED: {FAILURES}")
        return 1
    print("All folder-batch checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
#!/usr/bin/env python3
"""Model-free tests for the automatic incremental update (repeat runs reuse the
previous sidecar + dub cache).

No models and no GPU: `auto_update_decision` is pure file-system logic over a
hand-built cache, the --full guards are pure argument validation, and the
pipeline wiring is checked against the source of run_one / run_update.

Run: .venv/bin/python tests/test_auto_update.py
Exit code is 0 only if every check passed.
"""

from __future__ import annotations

import contextlib
import inspect
import io
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pipeline  # noqa: E402  (imports torch/transformers once; no model is loaded)
from vtlib.cache import CACHE_VERSION, build_manifest, input_fingerprint  # noqa: E402
from vtlib.update import auto_update_decision  # noqa: E402
from test_dub_cache import make_inputs  # noqa: E402  (tests/ dir is on sys.path)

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


def build_cache(td: Path, *, version=CACHE_VERSION, speaker="Uncle_Fu",
                language="Russian", source_language="en", record_input=True,
                corrupt_manifest=False, with_sidecar=True, with_cache=True):
    """Create an input file, an (optional) sidecar and an (optional) dub cache
    with a hand-built manifest, and return (input_path, sidecar_path, cache_dir)."""
    input_path = td / "movie.mkv"
    input_path.write_bytes(b"video-bytes")
    sidecar_path = td / "movie.sidecar.json"
    if with_sidecar:
        sidecar_path.write_text(json.dumps({"units": []}), encoding="utf-8")
    cache_dir = td / "movie.dubcache"
    if with_cache:
        cache_dir.mkdir(exist_ok=True)
        manifest = {
            "version": version,
            "speaker": speaker,
            "target_language": language,
            "source_language": source_language,
        }
        if record_input:
            manifest["input"] = input_fingerprint(input_path)
        body = "{not json" if corrupt_manifest else json.dumps(manifest)
        (cache_dir / "manifest.json").write_text(body, encoding="utf-8")
    return input_path, sidecar_path, cache_dir


def decide(input_path, sidecar_path, cache_dir, *, speaker="Uncle_Fu",
           language="Russian", source_language=None):
    return auto_update_decision(sidecar_path, cache_dir, input_path=input_path,
                                speaker=speaker, language=language,
                                source_language=source_language)


def test_decision_first_run() -> None:
    print("first run (nothing on disk):")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        use, note = decide(td / "movie.mkv", td / "movie.sidecar.json",
                           td / "movie.dubcache")
        check("no artifacts -> full run, quiet", use is False and note == "",
              f"use={use} note={note!r}")

        # Sidecar without a cache: artifacts exist but cannot be reused.
        (td / "movie.sidecar.json").write_text("{}", encoding="utf-8")
        use, note = decide(td / "movie.mkv", td / "movie.sidecar.json",
                           td / "movie.dubcache")
        check("sidecar without cache -> note", use is False and "manifest" in note,
              f"use={use} note={note!r}")


def test_decision_reuse() -> None:
    print("matching artifacts:")
    with tempfile.TemporaryDirectory() as td:
        input_path, sidecar, cache = build_cache(Path(td))
        use, note = decide(input_path, sidecar, cache)
        check("everything matches -> update", use is True and note == "",
              f"use={use} note={note!r}")

    with tempfile.TemporaryDirectory() as td:
        input_path, sidecar, cache = build_cache(Path(td), with_cache=False)
        use, note = decide(input_path, sidecar, cache)
        check("cache without sidecar -> note", use is False and "sidecar" in note,
              f"use={use} note={note!r}")


def test_decision_guards() -> None:
    print("guard fallbacks:")

    with tempfile.TemporaryDirectory() as td:
        input_path, sidecar, cache = build_cache(Path(td), speaker="Vivian")
        use, note = decide(input_path, sidecar, cache, speaker="Uncle_Fu")
        check("speaker change -> note", use is False and "--speaker" in note,
              f"use={use} note={note!r}")

    with tempfile.TemporaryDirectory() as td:
        input_path, sidecar, cache = build_cache(Path(td), language="German")
        use, note = decide(input_path, sidecar, cache, language="Russian")
        check("target language change -> note", use is False and "--language" in note,
              f"use={use} note={note!r}")

    with tempfile.TemporaryDirectory() as td:
        input_path, sidecar, cache = build_cache(Path(td), source_language="English")
        use, note = decide(input_path, sidecar, cache, source_language="French")
        check("source language change -> note", use is False and "source" in note,
              f"use={use} note={note!r}")
        use, note = decide(input_path, sidecar, cache, source_language=None)
        check("no forced source language skips the guard", use is True and note == "",
              f"use={use} note={note!r}")

    with tempfile.TemporaryDirectory() as td:
        input_path, sidecar, cache = build_cache(Path(td))
        input_path.write_bytes(b"a-longer-video-payload")  # size/mtime changed
        use, note = decide(input_path, sidecar, cache)
        check("input file changed -> note", use is False and "input file changed" in note,
              f"use={use} note={note!r}")

    with tempfile.TemporaryDirectory() as td:
        input_path, sidecar, cache = build_cache(Path(td), version=CACHE_VERSION + 99)
        use, note = decide(input_path, sidecar, cache)
        check("cache version mismatch -> note", use is False and "version" in note,
              f"use={use} note={note!r}")

    with tempfile.TemporaryDirectory() as td:
        input_path, sidecar, cache = build_cache(Path(td), corrupt_manifest=True)
        use, note = decide(input_path, sidecar, cache)
        check("corrupt manifest -> note", use is False and "manifest" in note,
              f"use={use} note={note!r}")

    with tempfile.TemporaryDirectory() as td:
        input_path, sidecar, cache = build_cache(Path(td), record_input=False)
        use, note = decide(input_path, sidecar, cache)
        check("cache without an input record -> note",
              use is False and "input record" in note, f"use={use} note={note!r}")


def test_manifest_input_record() -> None:
    print("manifest input record:")
    kw = make_inputs(n=2)
    m = build_manifest(vocals_path=Path("v.wav"), background_path=None,
                       source_language="en", target_language="ru", total_duration=4.0,
                       speaker="S", input_record={"size": 123, "mtime": 1.0}, **kw)
    check("input_record lands under 'input'", m.get("input") == {"size": 123, "mtime": 1.0},
          str(m.get("input")))
    m2 = build_manifest(vocals_path=Path("v.wav"), background_path=None,
                        source_language="en", target_language="ru", total_duration=4.0,
                        speaker="S", **kw)
    check("no 'input' key without a record (old callers unaffected)",
          "input" not in m2, str(sorted(m2.keys())))


def test_cli_full_flag() -> None:
    print("--full CLI:")
    args, code, err = parse(["input.mkv", "--full"])
    check("--full parses", code == 0 and args is not None and args.full is True,
          err.strip()[:120])

    args, code, err = parse(["input.mkv"])
    check("--full defaults to off", code == 0 and args is not None and args.full is False,
          err.strip()[:120])

    args, code, err = parse(["input.mkv", "--update", "--full"])
    check("--update + --full exits 2", code == 2, f"exit={code}")
    check("error says mutually exclusive", "mutually exclusive" in err, err.strip()[:120])

    args, code, err = parse(["--folder", "dir", "--full"])
    check("--folder + --full parses (per-file full re-render)", code == 0,
          err.strip()[:120])


def test_cleanup_temp_dir() -> None:
    print("temp-dir cleanup on exit:")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "qwen3_asr_tss_fake"
        (d / "separated").mkdir(parents=True)
        (d / "audio.wav").write_bytes(b"x")
        (d / "separated" / "vocals.wav").write_bytes(b"x")
        pipeline._cleanup_temp_dir(d, keep_temp=False, verbose=False)
        check("temp dir removed when --keep-temp is off", not d.exists())

        d.mkdir()
        (d / "translated.wav").write_bytes(b"x")
        pipeline._cleanup_temp_dir(d, keep_temp=True, verbose=False)
        check("--keep-temp keeps the temp dir", d.is_dir() and (d / "translated.wav").exists())
        pipeline._cleanup_temp_dir(d, keep_temp=False, verbose=False)
        check("kept dir is removed on a later non-keep run", not d.exists())

    run_one_src = inspect.getsource(pipeline.run_one)
    run_update_src = inspect.getsource(pipeline.run_update)
    check("run_one cleans its temp dir in finally",
          "_cleanup_temp_dir(temp_dir, args.keep_temp, verbose)" in run_one_src)
    check("run_update cleans its temp dir in finally",
          "_cleanup_temp_dir(temp_dir, args.keep_temp, verbose)" in run_update_src)


def test_pipeline_wiring() -> None:
    print("pipeline wiring (source checks):")
    run_one_src = inspect.getsource(pipeline.run_one)
    run_update_src = inspect.getsource(pipeline.run_update)

    check("run_one consults auto_update_decision", "auto_update_decision(" in run_one_src)
    check("run_one honours --full", "args.full" in run_one_src)
    check("run_one honours --no-unit-cache", "args.no_unit_cache" in run_one_src)
    check("run_one dispatches to run_update when reusable", "return run_update(args)" in run_one_src)
    check("run_one records the input fingerprint in the cache",
          "input_path=input_path" in run_one_src)
    check("run_one shares the path resolver", "_resolve_run_paths(args, input_path)" in run_one_src)
    check("run_update shares the path resolver", "_resolve_run_paths(args, input_path)" in run_update_src)


def main() -> int:
    test_decision_first_run()
    test_decision_reuse()
    test_decision_guards()
    test_manifest_input_record()
    test_cli_full_flag()
    test_cleanup_temp_dir()
    test_pipeline_wiring()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED: {FAILURES}")
        return 1
    print("All auto-update checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
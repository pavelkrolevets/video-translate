#!/usr/bin/env python3
"""Model-free tests for vtlib.workspace: the `.translate/` folder workspace,
batch checkpoints/state, and per-file stage checkpoints with resume.

Run: .venv/bin/python tests/test_workspace.py
Exit code is 0 only if every check passed.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pipeline  # noqa: E402
from vtlib import workspace as ws  # noqa: E402
from vtlib.units import DubUnit, Word  # noqa: E402

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok  ' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def parse(argv: list[str]):
    old_argv = sys.argv
    sys.argv = ["pipeline.py"] + argv
    buf = io.StringIO()
    args, code = None, 0
    try:
        with contextlib.redirect_stderr(buf):
            args = pipeline.parse_args()
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 0
    finally:
        sys.argv = old_argv
    return args, code, buf.getvalue()


OPTS = {"speaker": "Ryan", "language": "Russian"}


def _touch(p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")
    return p


def test_layout() -> None:
    print("workspace layout:")
    folder = Path("/tmp/folder")
    src = folder / "Vol 1.mp4"
    check("workspace dir is .translate/", ws.workspace_dir(folder) == folder / ".translate")
    check("batch checkpoint inside workspace",
          ws.batch_checkpoint_path(folder) == folder / ".translate" / "checkpoint.json")
    check("batch state inside workspace",
          ws.batch_state_path(folder) == folder / ".translate" / "state.json")
    check("work dir per file name", ws.work_dir(folder, src) == folder / ".translate" / "work" / "Vol 1.mp4")
    check("files dir per file name", ws.files_dir(folder, src) == folder / ".translate" / "files" / "Vol 1.mp4")
    check("file key is the full file name", ws.file_key(src) == "Vol 1.mp4")
    check("same stem, different extension do not collide",
          ws.work_dir(folder, folder / "Vol 1.mkv") != ws.work_dir(folder, src))


def test_batch_checkpoint_and_legacy() -> None:
    print("batch checkpoint + legacy fallback:")
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        ws.write_batch_checkpoint(ws.batch_checkpoint_path(folder), folder, OPTS,
                                  ["a.mkv"], current="b.mkv")
        data, path = ws.read_batch_checkpoint(folder)
        check("new checkpoint read back", data and data["completed"] == ["a.mkv"]
              and data["current"] == "b.mkv" and data["version"] == 2
              and path == ws.batch_checkpoint_path(folder), str(data))
        ws.batch_checkpoint_path(folder).unlink()
        legacy = {"version": 1, "folder": str(folder), "options": OPTS,
                  "completed": ["a.mkv"]}
        (folder / ws.LEGACY_CHECKPOINT_NAME).write_text(json.dumps(legacy), encoding="utf-8")
        data, path = ws.read_batch_checkpoint(folder)
        check("legacy root checkpoint is the fallback",
              data and data["version"] == 1 and path == folder / ws.LEGACY_CHECKPOINT_NAME,
              str(data))
        (folder / ws.LEGACY_CHECKPOINT_NAME).write_text("{bad json", encoding="utf-8")
        check("corrupt checkpoint reads as None", ws.read_batch_checkpoint(folder) == (None, None))
        # A corrupt NEW record must not shadow a valid legacy one.
        ws.write_batch_checkpoint(ws.batch_checkpoint_path(folder), folder, OPTS,
                                  ["a.mkv"])
        (folder / ws.LEGACY_CHECKPOINT_NAME).write_text(json.dumps(legacy), encoding="utf-8")
        ws.batch_checkpoint_path(folder).write_text("{torn write", encoding="utf-8")
        data, path = ws.read_batch_checkpoint(folder)
        check("corrupt new checkpoint falls through to legacy",
              data and data["version"] == 1
              and path == folder / ws.LEGACY_CHECKPOINT_NAME, str(data))

        _touch(ws.files_dir(folder, folder / "a.mkv") / "a.translated.dubcache" / "manifest.json")
        _touch(ws.work_dir(folder, folder / "b.mkv") / "checkpoint.json")
        ws.write_batch_state(ws.batch_state_path(folder), folder, OPTS, ["a.mkv"], [], 2)
        state = json.loads(ws.batch_state_path(folder).read_text(encoding="utf-8"))
        check("state records workspace temp files",
              state["temp_files"] == ["files/a.mkv/a.translated.dubcache", "work/b.mkv"], str(state))


def test_file_checkpoint_validation() -> None:
    print("per-file stage checkpoint validation:")
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        src = folder / "v.mp4"
        src.write_bytes(b"video")
        work = ws.work_dir(folder, src)
        _touch(work / "audio.wav")
        _touch(work / "separated" / "vocals.wav")
        _touch(work / "separated" / "accompaniment.wav")
        arts = {"audio": "audio.wav", "separated": True,
                "vocals": "separated/vocals.wav",
                "background": "separated/accompaniment.wav"}
        ws.write_file_checkpoint(folder, src, stage="separated", options=OPTS,
                                 input_path=src, artifacts=arts)
        got = ws.load_file_checkpoint(folder, src, input_path=src, options=OPTS)
        check("separated checkpoint loads", got and got["stage"] == "separated", str(got))
        check("options mismatch rejects",
              ws.load_file_checkpoint(folder, src, input_path=src,
                                      options={"speaker": "Other"}) is None)
        src.write_bytes(b"changed video")  # input identity changed
        check("input change rejects",
              ws.load_file_checkpoint(folder, src, input_path=src, options=OPTS) is None)
        # Restore the source and rewrite the checkpoint so the fingerprint
        # matches again - otherwise the missing-artifact check below would
        # pass on the identity mismatch alone.
        src.write_bytes(b"video")
        ws.write_file_checkpoint(folder, src, stage="separated", options=OPTS,
                                 input_path=src, artifacts=arts)
        (work / "separated" / "accompaniment.wav").unlink()
        check("missing artifact rejects",
              ws.load_file_checkpoint(folder, src, input_path=src, options=OPTS) is None)
        _touch(work / "separated" / "accompaniment.wav")
        # Cumulative: a translation checkpoint without asr.json must not load.
        _touch(work / "translation.json")
        ws.write_file_checkpoint(folder, src, stage="translation", options=OPTS,
                                 input_path=src,
                                 artifacts={**arts, "asr": "asr.json",
                                            "translation": "translation.json"})
        check("translation without asr.json rejects",
              ws.load_file_checkpoint(folder, src, input_path=src, options=OPTS) is None)
        (work / "translation.json").write_text(json.dumps({
            "translated": ["Привет."], "brief": "", "translate_info": {}}),
            encoding="utf-8")
        (work / "asr.json").write_text(json.dumps({
            "text": "Hi.", "language": "en",
            "items": [{"text": "Hi", "start_time": 0.0, "end_time": 0.5}],
            "n_repaired": 0, "words": [],
            "units": [{"text": "Hi.", "start": 0.0, "end": 0.5,
                       "next_start": 1.0, "first": 0, "last": 0}]}), encoding="utf-8")
        got = ws.load_file_checkpoint(folder, src, input_path=src, options=OPTS)
        check("translation loads once the chain is complete",
              got and got["stage"] == "translation", str(got))

        # separated=False (no Demucs / separation failed) needs no stems.
        arts_plain = {"audio": "audio.wav", "separated": False}
        ws.write_file_checkpoint(folder, src, stage="separated", options=OPTS,
                                 input_path=src, artifacts=arts_plain)
        got = ws.load_file_checkpoint(folder, src, input_path=src, options=OPTS)
        check("separated=False checkpoint loads without stems",
              got and got["stage"] == "separated", str(got))

        # Corrupt / truncated payloads reject instead of poisoning resume.
        (work / "asr.json").write_text("{not json", encoding="utf-8")
        ws.write_file_checkpoint(folder, src, stage="asr", options=OPTS,
                                 input_path=src, artifacts={**arts, "asr": "asr.json"})
        check("corrupt asr.json rejects",
              ws.load_file_checkpoint(folder, src, input_path=src, options=OPTS) is None)
        (work / "asr.json").write_text(json.dumps({"text": "x"}), encoding="utf-8")
        check("structurally incomplete asr.json rejects",
              ws.load_file_checkpoint(folder, src, input_path=src, options=OPTS) is None)

        # Synthesis chain: valid payload loads; a deleted unit WAV or a
        # length mismatch rejects.
        import numpy as np
        import soundfile as sf

        (work / "asr.json").write_text(json.dumps({
            "text": "Hi.", "language": "en",
            "items": [{"text": "Hi", "start_time": 0.0, "end_time": 0.5}],
            "n_repaired": 0, "words": [],
            "units": [{"text": "Hi.", "start": 0.0, "end": 0.5,
                       "next_start": 1.0, "first": 0, "last": 0}]}), encoding="utf-8")
        (work / "translation.json").write_text(json.dumps({
            "translated": ["Привет."], "brief": "", "translate_info": {}}),
            encoding="utf-8")
        (work / "synth").mkdir(parents=True, exist_ok=True)
        sf.write(str(work / "synth" / "unit_000000.wav"),
                 np.ones(1600, dtype=np.float32), 16000, subtype="FLOAT")
        (work / "synthesis.json").write_text(json.dumps({
            "translated": ["Привет."], "kept_idx": [0],
            "unit_speakers": None, "unit_wavs": ["synth/unit_000000.wav"],
            "unit_meta": [{}], "srs": [16000]}), encoding="utf-8")
        synth_arts = {**arts, "asr": "asr.json", "translation": "translation.json",
                      "synthesis": "synthesis.json"}
        ws.write_file_checkpoint(folder, src, stage="synthesis", options=OPTS,
                                 input_path=src, artifacts=synth_arts)
        got = ws.load_file_checkpoint(folder, src, input_path=src, options=OPTS)
        check("valid synthesis checkpoint loads (unit_speakers=None ok)",
              got and got["stage"] == "synthesis", str(got))
        (work / "synth" / "unit_000000.wav").unlink()
        check("deleted unit WAV rejects",
              ws.load_file_checkpoint(folder, src, input_path=src, options=OPTS) is None)
        sf.write(str(work / "synth" / "unit_000000.wav"),
                 np.ones(1600, dtype=np.float32), 16000, subtype="FLOAT")
        synth = json.loads((work / "synthesis.json").read_text(encoding="utf-8"))
        synth["srs"] = []
        (work / "synthesis.json").write_text(json.dumps(synth), encoding="utf-8")
        check("synthesis length mismatch rejects",
              ws.load_file_checkpoint(folder, src, input_path=src, options=OPTS) is None)
        # Traversal in a checkpoint artifact path must not escape work/.
        ws.write_file_checkpoint(folder, src, stage="separated", options=OPTS,
                                 input_path=src,
                                 artifacts={"audio": "../escape.wav", "separated": False})
        check("traversal artifact path rejects",
              ws.load_file_checkpoint(folder, src, input_path=src, options=OPTS) is None)


def test_asr_round_trip() -> None:
    print("ASR checkpoint round-trip:")
    items = [type("I", (), {"text": "Hello", "start_time": 0.0, "end_time": 0.5})(),
             type("I", (), {"text": "world", "start_time": 0.5, "end_time": 1.0})()]
    words = [Word(text="Hello", start=0.0, end=0.5, boundary="none", char_start=0,
                  char_end=5, index=0),
             Word(text="world", start=0.5, end=1.0, boundary="sentence", char_start=6,
                  char_end=11, index=1)]
    units = [DubUnit(text="Hello world.", start=0.0, end=1.0, next_start=2.0,
                     first=0, last=1)]
    payload = ws.serialize_asr("Hello world.", "en", items, words, 1, units)
    back = ws.deserialize_asr(payload)
    check("asr text/language restored", back["asr_result"].text == "Hello world."
          and back["asr_result"].language == "en")
    check("asr items restored",
          [(i.text, i.start_time, i.end_time) for i in back["asr_result"].time_stamps.items]
          == [("Hello", 0.0, 0.5), ("world", 0.5, 1.0)])
    check("words restored", back["words"] == words and back["n_repaired"] == 1)
    check("units restored",
          [(u.text, u.start, u.end, u.next_start, u.first, u.last) for u in back["units"]]
          == [("Hello world.", 0.0, 1.0, 2.0, 0, 1)])


def test_synthesis_round_trip() -> None:
    print("synthesis checkpoint round-trip:")
    import numpy as np
    import soundfile as sf

    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        audios = [(np.ones(1600, dtype=np.float32), 16000),
                  (np.zeros(800, dtype=np.float32), 16000)]
        names = []
        for k, (wav, sr) in enumerate(audios):
            name = f"synth/unit_{k:06d}.wav"
            _touch(work / name)
            sf.write(str(work / name), wav, sr, subtype="FLOAT")
            names.append(name)
        meta = [{"fast": False, "natural": 0.1, "condensed": 0, "wer": None,
                 "cer": None, "similarity": None, "verified": False,
                 "phrases": [("Hello", 0.0, 0.1)]}, {}]
        payload = ws.serialize_synthesis(["Привет", "Мир"], audios, [0, 1], meta,
                                         ["Ryan", "Ryan"], names)
        back = ws.deserialize_synthesis(payload, work)
        check("translated restored", back["translated"] == ["Привет", "Мир"])
        check("kept_idx + speakers restored", back["kept_idx"] == [0, 1]
              and back["unit_speakers"] == ["Ryan", "Ryan"])
        check("unit audio restored",
              len(back["chunk_audios"]) == 2 and len(back["chunk_audios"][0][0]) == 1600
              and back["chunk_audios"][0][1] == 16000)
        check("meta phrases survive as JSON-safe lists",
              back["unit_meta"][0]["phrases"] == [["Hello", 0.0, 0.1]], str(back["unit_meta"]))


def test_resolve_run_paths_workspace() -> None:
    print("_resolve_run_paths workspace vs single-file:")
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        src = folder / "v.mp4"
        args, code, err = parse(["--folder", str(folder)])
        assert code == 0, err
        args.input = src
        args._batch_folder = folder
        out, sidecar, cache, sidecar_dir = pipeline._resolve_run_paths(args, src)
        check("batch output next to source", out == src.with_name("v.translated.mkv"), str(out))
        check("batch sidecars in .translate/files/<stem>/",
              sidecar_dir == folder.resolve() / ".translate" / "files" / "v.mp4"
              and sidecar == sidecar_dir / "v.translated.translated.json", str(sidecar_dir))
        check("batch dubcache in files dir",
              cache == sidecar_dir / "v.translated.dubcache", str(cache))
        del args._batch_folder
        out, sidecar, cache, sidecar_dir = pipeline._resolve_run_paths(args, src)
        check("single-file sidecars stay next to the output",
              Path(sidecar_dir).resolve() == src.parent.resolve()
              and sidecar.name == "v.translated.translated.json"
              and cache.name == "v.translated.dubcache", str(sidecar_dir))


def test_batch_uses_workspace() -> None:
    print("run_batch writes checkpoints/state into .translate/:")
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        for name in ("a.mkv", "b.mkv"):
            (folder / name).write_bytes(b"x")
        args, code, err = parse(["--folder", str(folder)])
        assert code == 0, err
        seen: list[str] = []
        currents: list[str | None] = []

        def stub(a) -> int:
            seen.append(str(a.input.name))
            check("run_one sees the batch folder",
                  Path(getattr(a, "_batch_folder", "")).resolve() == folder.resolve())
            data = json.loads(ws.batch_checkpoint_path(folder).read_text(encoding="utf-8"))
            currents.append(data.get("current"))
            (folder / (a.input.stem + ".translated.mkv")).write_bytes(b"dub")
            return 0

        old = pipeline.run_one
        pipeline.run_one = stub
        try:
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                rc = pipeline.run_batch(args)
        finally:
            pipeline.run_one = old
        check("batch succeeds", rc == 0, f"rc={rc}")
        check("checkpoint records the in-flight file", currents == ["a.mkv", "b.mkv"],
              str(currents))
        check("checkpoint removed after a clean batch",
              not ws.batch_checkpoint_path(folder).exists())
        state = json.loads(ws.batch_state_path(folder).read_text(encoding="utf-8"))
        check("state persisted in .translate/ with done files",
              state["done"] == ["a.mkv", "b.mkv"] and state["failed"] == [], str(state))
        check("no legacy checkpoint/state at the folder root",
              not (folder / ".translate_checkpoint.json").exists()
              and not (folder / ".translate_state.json").exists())


def test_legacy_checkpoint_resume() -> None:
    print("--resume accepts a legacy root checkpoint:")
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        for name in ("a.mkv", "b.mkv"):
            (folder / name).write_bytes(b"x")
        (folder / "a.translated.mkv").write_bytes(b"done")
        args, code, err = parse(["--folder", str(folder), "--resume"])
        assert code == 0, err
        (folder / ".translate_checkpoint.json").write_text(json.dumps(
            {"version": 1, "folder": str(folder.resolve()),
             "options": pipeline._batch_options_fingerprint(args),
             "completed": ["a.mkv", "b.mkv"]}), encoding="utf-8")
        seen: list[str] = []
        old = pipeline.run_one
        pipeline.run_one = lambda a: seen.append(str(a.input.name)) or 0
        try:
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                rc = pipeline.run_batch(args)
        finally:
            pipeline.run_one = old
        check("legacy resume succeeds and skips the done file",
              rc == 0 and seen == ["b.mkv"], f"rc={rc} seen={seen}")
        check("legacy checkpoint cleaned up after a clean batch",
              not (folder / ".translate_checkpoint.json").exists())


def main() -> int:
    test_layout()
    test_batch_checkpoint_and_legacy()
    test_file_checkpoint_validation()
    test_asr_round_trip()
    test_synthesis_round_trip()
    test_resolve_run_paths_workspace()
    test_batch_uses_workspace()
    test_legacy_checkpoint_resume()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED: {FAILURES}")
        return 1
    print("All workspace checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

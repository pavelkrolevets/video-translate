#!/usr/bin/env python3
"""End-to-end validation of stage-checkpoint resume inside run_one.

Every model/ffmpeg stage is stubbed with call counters and file-writing
fakes, but run_one itself, the workspace checkpoint code, the sidecar
writers, the dub cache and the finally-cleanup run for real. A run is
"stopped" by making one stage raise, then re-run: the completed stages
must not be called again and the run must finish with all artifacts in
<folder>/.translate/files/<stem>/.

Run: .venv/bin/python tests/test_resume_run_one.py
Exit code is 0 only if every check passed.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import soundfile as sf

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


TRANSLATED = ["Привет мир.", "Второе предложение."]
META = [
    {"fast": False, "natural": 0.1, "condensed": 0, "wer": None, "cer": None,
     "similarity": None, "verified": False, "phrases": [("Привет мир.", 0.0, 0.1)]},
    {"fast": False, "natural": 0.05, "condensed": 0, "wer": None, "cer": None,
     "similarity": None, "verified": False, "phrases": None},
]


class Harness:
    """Stubbed pipeline stages with call counters and one-shot failures."""

    def __init__(self, folder: Path, src: Path) -> None:
        self.folder, self.src = folder, src
        self.counts: dict[str, int] = {}
        self.fail_at: str | None = None

    def _hit(self, name: str) -> None:
        self.counts[name] = self.counts.get(name, 0) + 1
        if self.fail_at == name:
            self.fail_at = None  # one-shot: the resumed run gets through
            raise RuntimeError(f"simulated stop at {name}")

    def _write_wav(self, path: Path, n: int = 32000) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), np.zeros(n, dtype=np.float32), 16000, subtype="FLOAT")
        return path

    def _extract(self, input_path, temp_dir, verbose):
        self._hit("extract")
        return self._write_wav(Path(temp_dir) / "audio.wav")

    def _separate(self, audio_path, output_dir, model=None, verbose=True):
        self._hit("separate")
        out = Path(output_dir)
        return (self._write_wav(out / "vocals.wav"), self._write_wav(out / "accompaniment.wav"))

    def _transcribe(self, model, audio_path, verbose, language=None):
        self._hit("transcribe")
        items = [types.SimpleNamespace(text="Hello", start_time=0.0, end_time=0.5),
                 types.SimpleNamespace(text="world.", start_time=0.5, end_time=1.0)]
        return types.SimpleNamespace(text="Hello world. Second sentence here.",
                                     language="en",
                                     time_stamps=types.SimpleNamespace(items=items))

    def _restore(self, source_text, items):
        return [Word(text="Hello", start=0.0, end=0.5, boundary="none",
                     char_start=0, char_end=5, index=0),
                Word(text="world.", start=0.5, end=1.0, boundary="sentence",
                     char_start=6, char_end=12, index=1)]

    def _repair(self, words, voice, sr):
        return list(words), 0

    def _build_units(self, words, source_text, duration):
        return [DubUnit("Hello world.", 0.0, 1.0, 1.0, 0, 1),
                DubUnit("Second sentence here.", 1.0, 2.0, 2.0, 0, 1)]

    def _translate(self, *args, **kwargs):
        self._hit("translate")
        return list(TRANSLATED), "brief", {
            "qa_failed_indices": [], "condensed_indices": [],
            "risky_by_chunk": [[], []], "terminology_flags": [],
            "mode": "full_context", "embedding_qa": "not_used"}

    def _speech_qa(self, translated, *args, **kwargs):
        self._hit("speech_qa")
        audios = [(np.ones(1600, dtype=np.float32), 16000),
                  (np.ones(800, dtype=np.float32), 16000)]
        return list(translated), audios, [0, 1], [dict(m) for m in META]

    def _place(self, audios, *args, **kwargs):
        self._hit("place")
        if getattr(self, "keyboard_once", False):
            self.keyboard_once = False
            raise KeyboardInterrupt("simulated kill during Stage 4")
        placements = [{"start": 0.0, "end": 0.5, "speed": 1.0, "natural": 0.1, "drift": 0.0},
                      {"start": 1.0, "end": 1.5, "speed": 1.0, "natural": 0.05, "drift": 0.0}]
        return np.zeros(32000, dtype=np.float32), 16000, placements

    def _mix(self, wav, sr, audio_path, background_path, **kwargs):
        self._hit("mix")
        return wav, np.ones(100, dtype=np.float32), np.zeros(100, dtype=np.float32)

    def _mux(self, input_path, translated_wav, output_path, temp_dir, *args, **kwargs):
        self._hit("mux")
        Path(output_path).write_bytes(b"muxed")

    def _patches(self):
        class FakeASRModel:
            @staticmethod
            def from_pretrained(*args, **kwargs):
                return types.SimpleNamespace(device="cpu")

        patches = [
            mock.patch.object(pipeline, "Qwen3ASRModel", FakeASRModel),
            mock.patch.object(pipeline, "device_and_dtype",
                              lambda prefer="auto": ("cpu", None)),
            mock.patch.object(pipeline, "_resolve_translate_model",
                              lambda args: Path("/tmp/fake-translate-model")),
            mock.patch.object(pipeline, "_free_model", lambda: None),
            mock.patch.object(pipeline, "_free_embedding_model", lambda: None),
            mock.patch.object(pipeline, "step_extract_audio", self._extract),
            mock.patch.object(pipeline, "separate_vocals", self._separate),
            mock.patch.object(pipeline, "start_diarization",
                              lambda *a, **k: "diar-job"),
            mock.patch.object(pipeline, "finish_diarization",
                              lambda job, verbose: []),
            mock.patch.object(pipeline, "cancel_diarization", lambda job: None),
            mock.patch.object(pipeline, "diarization_timeout", lambda dur: 60.0),
            mock.patch.object(pipeline, "probe_duration", lambda p: 2.0),
            mock.patch.object(pipeline, "step_transcribe", self._transcribe),
            mock.patch.object(pipeline, "restore_punctuation", self._restore),
            mock.patch.object(pipeline, "repair_word_timings", self._repair),
            mock.patch.object(pipeline, "build_dub_units", self._build_units),
            mock.patch.object(pipeline, "_read_mono",
                              lambda p, sr: np.zeros(32000, dtype=np.float32)),
            mock.patch.object(pipeline, "_load_tts_model", lambda *a, **k: object()),
            mock.patch.object(pipeline, "calibrate_chars_per_second",
                              lambda *a, **k: 10.0),
            mock.patch.object(pipeline, "_load_translation_model",
                              lambda *a, **k: (types.SimpleNamespace(device="cpu"),
                                               object())),
            mock.patch.object(pipeline, "step_translate", self._translate),
            mock.patch.object(pipeline, "_resident_qa_asr_fits", lambda: False),
            mock.patch.object(pipeline, "_load_asr_model", lambda *a, **k: object()),
            mock.patch.object(pipeline, "step_speech_qa", self._speech_qa),
            mock.patch.object(pipeline, "place_dub_units", self._place),
            mock.patch.object(pipeline, "mix_dub_over_original", self._mix),
            mock.patch.object(pipeline, "step_mux", self._mux),
            mock.patch.object(pipeline, "_measure_loudness", lambda p: {}),
            mock.patch.object(pipeline, "normalize_loudness", lambda *a, **k: True),
            mock.patch.object(pipeline, "measure_audio_quality",
                              lambda wav, sr, verbose: {
                                  "peak_dbfs": -1.0, "rms_dbfs": -10.0,
                                  "crest_factor_db": 9.0, "clipping_rate": 0.0}),
            mock.patch.object(pipeline.shutil, "which",
                              lambda cmd: "/usr/bin/ffmpeg"),
        ]
        return patches

    def run(self, extra: list[str] | None = None, fail_at: str | None = None):
        """Run run_one for self.src in batch mode. Returns (rc, raised)."""
        args, code, err = parse(["v.mp4", "--no-qa", "--no-diarize"] + (extra or []))
        assert code == 0, err
        args.input = self.src
        args._batch_folder = self.folder.resolve()
        self.fail_at = fail_at
        patches = self._patches()
        for p in patches:
            p.start()
        try:
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                try:
                    rc = pipeline.run_one(args)
                except Exception as e:  # noqa: BLE001 - report the real failure
                    import traceback
                    return None, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=6)}"
            return rc, None
        finally:
            for p in reversed(patches):
                p.stop()


def _run_batch(folder: Path, h: Harness, extra: list[str] | None = None,
               keyboard_once: bool = False):
    """Drive pipeline.run_batch with the harness patches active.

    keyboard_once makes the first Stage 4 call raise KeyboardInterrupt, the
    same shape a SIGTERM/kill leaves: run_batch does not catch it.
    """
    args, code, err = parse(["--folder", str(folder)] + (extra or []))
    assert code == 0, err
    h.keyboard_once = keyboard_once
    patches = h._patches()
    for p in patches:
        p.start()
    try:
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            try:
                return pipeline.run_batch(args), None
            except KeyboardInterrupt as e:
                return None, str(e)
    finally:
        for p in reversed(patches):
            p.stop()


def _make(folder: Path) -> tuple[Path, Harness]:
    src = folder / "v.mp4"
    src.write_bytes(b"video-bytes")
    return folder, Harness(folder, src)


def _checkpoint(folder: Path) -> dict | None:
    return ws.read_json(ws.work_dir(folder, folder / "v.mp4") / "checkpoint.json")


def _expect_stop(h: Harness, stage: str) -> None:
    rc, raised = h.run(fail_at=stage)
    check(f"stop at {stage}: run_one raised, not a clean rc", rc is None and raised
          and stage in raised, f"rc={rc} raised={raised}")


def _check_success_artifacts(folder: Path, label: str) -> None:
    files = ws.files_dir(folder, folder / "v.mp4")
    for name in ("v.translated.timestamps.json", "v.translated.translated.json",
                 "v.translated.srt", "v.translated.quality.json",
                 "v.translated.stage-timings.json", "v.translated.dub.wav"):
        check(f"{label}: {name} in .translate/files/v/", (files / name).is_file(),
              str(files / name))
    check(f"{label}: dubcache manifest in .translate/files/v/",
          (files / "v.translated.dubcache" / "manifest.json").is_file())
    check(f"{label}: finished MKV next to the source",
          (folder / "v.translated.mkv").is_file())
    root_leftovers = sorted(p.name for p in folder.iterdir()
                            if p.name.startswith("v.translated.") and p.name != "v.translated.mkv")
    check(f"{label}: no sidecars left at the folder root", root_leftovers == [],
          str(root_leftovers))
    check(f"{label}: work dir removed on success",
          not ws.work_dir(folder, folder / "v.mp4").exists())


def test_fresh_run() -> None:
    print("fresh batch run (no checkpoint):")
    with tempfile.TemporaryDirectory() as td:
        folder, h = _make(Path(td))
        rc, raised = h.run()
        check("fresh run returns 0", rc == 0 and raised is None, f"rc={rc} {raised}")
        for stage in ("extract", "separate", "transcribe", "translate", "speech_qa",
                      "place", "mix", "mux"):
            check(f"fresh run called {stage} once", h.counts.get(stage) == 1,
                  str(h.counts))
        _check_success_artifacts(folder, "fresh run")


def test_resume_from_separated() -> None:
    print("resume from 'separated' (stopped during ASR):")
    with tempfile.TemporaryDirectory() as td:
        folder, h = _make(Path(td))
        _expect_stop(h, "transcribe")
        ckpt = _checkpoint(folder)
        check("checkpoint stage is 'separated'",
              ckpt and ckpt["stage"] == "separated", str(ckpt))
        check("work dir kept for resume", ws.work_dir(folder, folder / "v.mp4").is_dir())
        before = dict(h.counts)
        rc, raised = h.run()
        check("resumed run returns 0", rc == 0 and raised is None, f"rc={rc} {raised}")
        check("extract/separate not re-run",
              h.counts.get("extract", 0) == before.get("extract", 0)
              and h.counts.get("separate", 0) == before.get("separate", 0), str(h.counts))
        check("ASR re-run exactly once more", h.counts.get("transcribe") == 2, str(h.counts))
        _check_success_artifacts(folder, "separated resume")


def test_resume_from_asr() -> None:
    print("resume from 'asr' (stopped during translation):")
    with tempfile.TemporaryDirectory() as td:
        folder, h = _make(Path(td))
        _expect_stop(h, "translate")
        ckpt = _checkpoint(folder)
        check("checkpoint stage is 'asr'", ckpt and ckpt["stage"] == "asr", str(ckpt))
        check("asr.json payload written",
              (ws.work_dir(folder, folder / "v.mp4") / "asr.json").is_file())
        before = dict(h.counts)
        rc, raised = h.run()
        check("resumed run returns 0", rc == 0 and raised is None, f"rc={rc} {raised}")
        for stage in ("extract", "separate", "transcribe"):
            check(f"{stage} not re-run", h.counts.get(stage, 0) == before.get(stage, 0),
                  str(h.counts))
        check("translation re-run exactly once more", h.counts.get("translate") == 2,
              str(h.counts))
        _check_success_artifacts(folder, "asr resume")


def test_resume_from_translation() -> None:
    print("resume from 'translation' (stopped during speech QA):")
    with tempfile.TemporaryDirectory() as td:
        folder, h = _make(Path(td))
        _expect_stop(h, "speech_qa")
        ckpt = _checkpoint(folder)
        check("checkpoint stage is 'translation'",
              ckpt and ckpt["stage"] == "translation", str(ckpt))
        check("translation.json payload written",
              (ws.work_dir(folder, folder / "v.mp4") / "translation.json").is_file())
        before = dict(h.counts)
        rc, raised = h.run()
        check("resumed run returns 0", rc == 0 and raised is None, f"rc={rc} {raised}")
        for stage in ("extract", "separate", "transcribe", "translate"):
            check(f"{stage} not re-run", h.counts.get(stage, 0) == before.get(stage, 0),
                  str(h.counts))
        check("speech QA re-run exactly once more", h.counts.get("speech_qa") == 2,
              str(h.counts))
        _check_success_artifacts(folder, "translation resume")


def test_resume_from_synthesis() -> None:
    print("resume from 'synthesis' (stopped during Stage 4):")
    with tempfile.TemporaryDirectory() as td:
        folder, h = _make(Path(td))
        _expect_stop(h, "place")
        ckpt = _checkpoint(folder)
        check("checkpoint stage is 'synthesis'",
              ckpt and ckpt["stage"] == "synthesis", str(ckpt))
        work = ws.work_dir(folder, folder / "v.mp4")
        check("synthesis payload + unit WAVs written",
              (work / "synthesis.json").is_file()
              and (work / "synth" / "unit_000000.wav").is_file()
              and (work / "synth" / "unit_000001.wav").is_file())
        before = dict(h.counts)
        rc, raised = h.run()
        check("resumed run returns 0", rc == 0 and raised is None, f"rc={rc} {raised}")
        for stage in ("extract", "separate", "transcribe", "translate", "speech_qa"):
            check(f"{stage} not re-run", h.counts.get(stage, 0) == before.get(stage, 0),
                  str(h.counts))
        check("assemble re-run exactly once more", h.counts.get("place") == 2, str(h.counts))
        _check_success_artifacts(folder, "synthesis resume")


def test_full_clears_checkpoint() -> None:
    print("--full clears a stage checkpoint:")
    with tempfile.TemporaryDirectory() as td:
        folder, h = _make(Path(td))
        _expect_stop(h, "translate")
        check("checkpoint exists before --full",
              _checkpoint(folder) and _checkpoint(folder)["stage"] == "asr")
        rc, raised = h.run(extra=["--full"])
        check("--full run returns 0", rc == 0 and raised is None, f"rc={rc} {raised}")
        check("extract/ASR/translation all re-run from scratch",
              h.counts.get("extract") == 2 and h.counts.get("transcribe") == 2
              and h.counts.get("translate") == 2, str(h.counts))
        _check_success_artifacts(folder, "--full run")


def test_options_mismatch_restarts() -> None:
    print("changed options invalidate a stage checkpoint:")
    with tempfile.TemporaryDirectory() as td:
        folder, h = _make(Path(td))
        _expect_stop(h, "translate")
        check("checkpoint exists before option change",
              _checkpoint(folder) and _checkpoint(folder)["stage"] == "asr")
        rc, raised = h.run(extra=["--speaker", "Vivian"])
        check("mismatched-options run returns 0", rc == 0 and raised is None,
              f"rc={rc} {raised}")
        check("extract/ASR/translation re-run after option change",
              h.counts.get("extract") == 2 and h.counts.get("transcribe") == 2
              and h.counts.get("translate") == 2, str(h.counts))
        _check_success_artifacts(folder, "options-mismatch run")


def test_batch_kill_then_resume() -> None:
    print("batch kill mid-file, then --resume (real run_batch + run_one):")
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        for name in ("a.mkv", "b.mkv"):
            (folder / name).write_bytes(b"video-bytes")
        h = Harness(folder, folder / "a.mkv")
        rc, raised = _run_batch(folder, h, extra=["--no-qa", "--no-diarize"],
                                keyboard_once=True)
        check("first batch killed during Stage 4", rc is None and raised,
              f"rc={rc} raised={raised}")
        ckpt = json.loads(ws.batch_checkpoint_path(folder).read_text(encoding="utf-8"))
        check("batch checkpoint records in-flight file, none completed",
              ckpt.get("current") == "a.mkv" and ckpt.get("completed") == [], str(ckpt))
        stage_ckpt = ws.read_json(ws.work_dir(folder, folder / "a.mkv") / "checkpoint.json")
        check("a.mkv stage checkpoint is 'synthesis'",
              stage_ckpt and stage_ckpt["stage"] == "synthesis", str(stage_ckpt))
        before = dict(h.counts)
        rc, raised = _run_batch(folder, h, extra=["--resume", "--no-qa", "--no-diarize"])
        check("resumed batch returns 0", rc == 0 and raised is None, f"rc={rc} {raised}")
        check("a.mkv synthesis not re-run (only b.mkv adds one call per stage)",
              all(h.counts.get(s, 0) == before.get(s, 0) + 1
                  for s in ("extract", "separate", "transcribe", "translate", "speech_qa")),
              str(h.counts))
        check("b.mkv ran fresh (one more extract/transcribe/translate/speech_qa)",
              h.counts.get("extract") == 2 and h.counts.get("transcribe") == 2
              and h.counts.get("translate") == 2 and h.counts.get("speech_qa") == 2,
              str(h.counts))
        check("both outputs written",
              (folder / "a.translated.mkv").is_file()
              and (folder / "b.translated.mkv").is_file())
        check("batch checkpoint removed after clean resume",
              not ws.batch_checkpoint_path(folder).exists())
        state = json.loads(ws.batch_state_path(folder).read_text(encoding="utf-8"))
        check("state records both done", sorted(state.get("done", [])) == ["a.mkv", "b.mkv"],
              str(state))


def main() -> int:
    test_fresh_run()
    test_resume_from_separated()
    test_resume_from_asr()
    test_resume_from_translation()
    test_resume_from_synthesis()
    test_full_clears_checkpoint()
    test_options_mismatch_restarts()
    test_batch_kill_then_resume()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED: {FAILURES}")
        return 1
    print("All run_one resume checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

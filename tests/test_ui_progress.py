#!/usr/bin/env python3
"""Model-free tests for the web UI translation progress bar.

No models and no GPU. Two halves:

  1. parser - `app._PipelineProgress` is a pure log-line parser. Feed it
     realistic pipeline log sequences (stage markers, separation/ASR
     milestones, full-context translation windows, legacy per-chunk
     translation, the review loop, TTS synthesis, speech/track QA rounds,
     "Done.") and check the derived snapshot: stage bands, per-unit
     fractions, monotonic high-water percent, and detail strings.
  2. UI - Flask's test client must serve the status page with the
     progress-bar markup and the renderProgress() wiring that consumes the
     /status/<job_id> payload.

Run: .venv/bin/python tests/test_ui_progress.py
Exit code is 0 only if every check passed.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app  # noqa: E402  (flask + stdlib only; no model is loaded)

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok  ' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def near(a: float, b: float, tol: float = 0.06) -> bool:
    """Snapshot percents are rounded to 1 decimal; allow half-a-unit slack."""
    return abs(a - b) <= tol


# -- parser ------------------------------------------------------------------

def test_initial_state() -> None:
    print("initial state:")
    s = app._PipelineProgress().snapshot()
    check("stage is 0", s["stage"] == 0, str(s))
    check("percent is 0", s["percent"] == 0.0, str(s))
    check("label is empty", s["label"] == "", str(s))


def test_stage_bands() -> None:
    print("stage bands:")
    p = app._PipelineProgress()
    expected = {1: (0.0, "Transcribing"), 2: (30.0, "Translating"),
                3: (55.0, "Synthesizing speech"), 4: (90.0, "Mixing & muxing")}
    for stage, (base, label) in expected.items():
        p.feed(f"Stage {stage}: ...")
        s = p.snapshot()
        check(f"stage {stage} enters its band at {base}%",
              s["stage"] == stage and near(s["percent"], base), str(s))
        check(f"stage {stage} label is {label!r}", s["label"] == label, str(s))


def test_stage1_milestones() -> None:
    print("stage 1 milestones:")
    p = app._PipelineProgress()
    p.feed("Stage 1: Extracting audio and transcribing ...")
    p.feed("Separating vocals using Demucs (mdx_extra)...")
    s = p.snapshot()
    check("separation -> 7.5%", near(s["percent"], 7.5), str(s))
    check("detail 'separating vocals'", s["detail"] == "separating vocals", str(s))
    p.feed("Transcribing audio (Qwen3-ASR + forced aligner) ...")
    s = p.snapshot()
    check("transcription -> 18%", near(s["percent"], 18.0), str(s))
    check("detail 'transcribing'", s["detail"] == "transcribing", str(s))
    p.feed("  Aligned 42 token(s)")
    s = p.snapshot()
    check("alignment -> 27%", near(s["percent"], 27.0), str(s))
    check("detail 'aligning words'", s["detail"] == "aligning words", str(s))
    before = p.snapshot()
    p.feed("ffmpeg version 6.0 somewhere in the log")
    check("unrecognised line leaves state alone", p.snapshot() == before, str(p.snapshot()))


# (log line, expected stage, expected percent, expected detail)
FULL_CONTEXT_LOG = [
    ("[pipeline] Stage 1: Extracting audio and transcribing ...", 1, 0.0, ""),
    ("Separating vocals using Demucs (mdx_extra)...", 1, 7.5, "separating vocals"),
    ("Transcribing audio (Qwen3-ASR + forced aligner) ...", 1, 18.0, "transcribing"),
    ("  Aligned 42 token(s)", 1, 27.0, "aligning words"),
    ("Stage 2: Chunking and translating ...", 2, 30.0, ""),
    ("Building terminology glossary...", 2, 33.0, "building glossary"),
    ("Building context brief...", 2, 33.0, "building context brief"),
    ("  translating 6 chunk(s) in 2 context window(s) ...", 2, 33.8, "2 context window(s)"),
    ("  window [1/2] [1-3] (3 segment(s), 120 chars) ...", 2, 37.5, "window 1/2"),
    ("  window [2/2] [4-6] (3 segment(s), 110 chars) ...", 2, 45.0, "window 2/2"),
    ("  [1/6] passes QA (embedding 0.91): skipping review", 2, 46.7, "review 1/6"),
    ("  [2/6] reviewing translation ...", 2, 48.3, "review 2/6"),
    ("  [6/6] QA check (back-translation)...", 2, 55.0, "review 6/6"),
    ("Split into 6 dubbing unit(s)", 2, 55.0, "6 dubbing unit(s)"),
    ("Stage 3: Synthesizing translated speech ...", 3, 55.0, ""),
    ("Synthesizing 6 chunk(s) (tempo-match, Qwen3-TTS, custom voice) ...", 3, 56.8, "synthesizing"),
    ("  [1/6] synthesizing (unit 0, 4.2s) ...", 3, 57.6, "synthesizing 1/6"),
    ("  [6/6] synthesizing (unit 5, 3.1s) ...", 3, 70.8, "synthesizing 6/6"),
    ("Speech QA round 1/2: ...", 3, 70.8, "speech QA round 1/2"),
    ("  [chunk 1/6] transcribing ...", 3, 74.0, "verifying 1/6"),
    ("  [chunk 6/6] round-trip similarity: 0.87", 3, 90.0, "verifying 6/6"),
    ("Stage 4: Assembling final track ...", 4, 90.0, ""),
    ("  assembling 6 chunk(s) (tempo-match) ...", 4, 90.5, "assembling"),
    ("  placed 6 unit(s): 0 sped up ...", 4, 91.0, "placing units"),
    ("Track QA round 1/1: ...", 4, 92.5, "track QA round 1/1"),
    ("  [chunk 1/2] transcribing ...", 4, 93.0, "track QA 1/2"),
    ("Final-track verification: ...", 4, 96.5, "verifying final track"),
    ("Muxing translated audio track into MKV (1 original audio track(s)) ...", 4, 98.5, "muxing"),
    ("Done.", 4, 100.0, "done"),
]


def test_full_context_log() -> None:
    print("full-context log sequence:")
    p = app._PipelineProgress()
    percents: list[float] = []
    for line, stage, pct, detail in FULL_CONTEXT_LOG:
        p.feed(line)
        s = p.snapshot()
        percents.append(s["percent"])
        check(f"{line.strip()[:46]!r} -> stage {stage}, {pct}%, {detail!r}",
              s["stage"] == stage and near(s["percent"], pct) and s["detail"] == detail,
              str(s))
    check("percent never decreases across the run",
          all(b >= a for a, b in zip(percents, percents[1:])), str(percents))


def test_stage_percent_and_step() -> None:
    print("within-stage progress (stage_percent / step):")
    p = app._PipelineProgress()
    s = p.snapshot()
    check("initial stage_percent is 0 and step empty",
          s["stage_percent"] == 0.0 and s["step"] == "", str(s))
    p.feed("Stage 1: Extracting audio and transcribing ...")
    p.feed("Separating vocals using Demucs (mdx_extra)...")
    s = p.snapshot()
    check("separation -> stage_percent 25, step 'separating vocals'",
          near(s["stage_percent"], 25.0) and s["step"] == "separating vocals", str(s))
    p.feed("Performing speaker diarization (diarizen) in the background ...")
    s = p.snapshot()
    check("diarization -> stage_percent 35, step 'diarizing speakers'",
          near(s["stage_percent"], 35.0) and s["step"] == "diarizing speakers", str(s))
    p.feed("Stage 2: Chunking and translating ...")
    p.feed("Building context brief from source text...")
    s = p.snapshot()
    check("stage change resets stage_percent; brief -> 5, step set",
          near(s["stage_percent"], 5.0) and s["step"] == "building context brief", str(s))
    p.feed("  translating 6 chunk(s) in 2 context window(s) ...")
    p.feed("  window [1/2] [1-3] (3 segment(s), 120 chars) ...")
    s = p.snapshot()
    check("window 1/2 -> stage_percent 30, step 'window 1/2'",
          near(s["stage_percent"], 30.0) and s["step"] == "window 1/2", str(s))
    p.feed("Stage 3: Synthesizing translated speech ...")
    p.feed("Speech QA round 1/2: synthesizing + verifying 6 unit(s) ...")
    s = p.snapshot()
    check("speech QA round -> stage_percent 45, step 'speech QA round 1/2'",
          near(s["stage_percent"], 45.0) and s["step"] == "speech QA round 1/2", str(s))
    p.feed("Stage 4: Assembling final track ...")
    p.feed("Muxing translated audio track into MKV (1 original audio track(s)) ...")
    s = p.snapshot()
    check("muxing -> stage_percent 85, step 'muxing'",
          near(s["stage_percent"], 85.0) and s["step"] == "muxing", str(s))
    p.feed("Done.")
    s = p.snapshot()
    check("done -> stage_percent 100, step 'done'",
          near(s["stage_percent"], 100.0) and s["step"] == "done", str(s))


def test_legacy_per_chunk_log() -> None:
    print("legacy per-chunk translation log:")
    p = app._PipelineProgress()
    p.feed("Stage 2: Chunking and translating ...")
    p.feed("  [1/3] translating (50 chars) ...")
    s = p.snapshot()
    check("[1/3] translating -> 35%, detail 'chunk 1/3'",
          near(s["percent"], 35.0) and s["detail"] == "chunk 1/3", str(s))
    p.feed("  [3/3] translating (48 chars) ...")
    s = p.snapshot()
    check("[3/3] translating -> 45%", near(s["percent"], 45.0), str(s))
    p.feed("  [1/3] passes QA (embedding 0.8): skipping review")
    s = p.snapshot()
    check("review [1/3] -> 48.3%, detail 'review 1/3'",
          near(s["percent"], 48.3) and s["detail"] == "review 1/3", str(s))


def test_percent_is_monotonic_across_qa_rounds() -> None:
    print("high-water mark across QA rounds:")
    p = app._PipelineProgress()
    p.feed("Stage 3: Synthesizing translated speech ...")
    p.feed("  [chunk 4/6] round-trip similarity: 0.9")
    high = p.snapshot()["percent"]
    check("verifying 4/6 -> 83.6%", near(high, 83.6), str(high))
    p.feed("Speech QA round 2/2: ...")
    p.feed("  [chunk 1/6] transcribing ...")
    s = p.snapshot()
    check("second round restart does not move the bar back",
          near(s["percent"], high), str(s))
    check("detail reflects the current chunk", s["detail"] == "verifying 1/6", str(s))


def test_unrecognised_lines_are_ignored() -> None:
    print("unrecognised lines:")
    p = app._PipelineProgress()
    p.feed("Stage 2: Chunking and translating ...")
    p.feed("  translating 2 chunk(s) in 1 context window(s) ...")
    before = p.snapshot()
    for line in ["", "ffmpeg version 6.0", "  demucs noise", "Some random text"]:
        p.feed(line)
    check("state unchanged by noise", p.snapshot() == before, str(p.snapshot()))


def test_batch_progress() -> None:
    print("folder batch progress:")
    p = app._PipelineProgress()
    percents: list[float] = []
    p.feed("[batch 1/2] a.mkv")
    s = p.snapshot()
    check("batch marker captured",
          s.get("batch") == {"index": 1, "total": 2, "name": "a.mkv", "done": False}, str(s))
    percents.append(s["percent"])
    p.feed("Stage 4: Assembling final track ...")
    s = p.snapshot()
    check("stage 4 of file 1/2 -> 45%", near(s["percent"], 45.0), str(s))
    percents.append(s["percent"])
    p.feed("Done.")
    s = p.snapshot()
    check("done of file 1/2 -> 50%", near(s["percent"], 50.0), str(s))
    percents.append(s["percent"])
    p.feed("[batch 2/2] b.mkv")
    s = p.snapshot()
    check("batch marker advances",
          s.get("batch") == {"index": 2, "total": 2, "name": "b.mkv", "done": False}, str(s))
    check("per-file state restarts at the previous file's mark (50%)",
          near(s["percent"], 50.0), str(s))
    percents.append(s["percent"])
    p.feed("Stage 4: Assembling final track ...")
    s = p.snapshot()
    check("stage 4 of file 2/2 -> 95%", near(s["percent"], 95.0), str(s))
    percents.append(s["percent"])
    p.feed("Done.")
    s = p.snapshot()
    check("done of file 2/2 -> 100%", near(s["percent"], 100.0), str(s))
    percents.append(s["percent"])
    p.feed("Batch finished: 2/2")
    s = p.snapshot()
    check("batch finished clears the batch state", "batch" not in s, str(s))
    check("batch finished -> 100%, detail 'batch finished'",
          near(s["percent"], 100.0) and s["detail"] == "batch finished", str(s))
    percents.append(s["percent"])
    check("whole-batch percent never decreases",
          all(b >= a for a, b in zip(percents, percents[1:])), str(percents))


def test_batch_file_failed() -> None:
    print("batch file-failed marker:")
    p = app._PipelineProgress()
    p.feed("[batch 1/2] a.mkv")
    p.feed("[batch failed 1/2] a.mkv")
    s = p.snapshot()
    check("batch-failed records the file and sits at 1/2",
          s.get("failures") == ["a.mkv"] and near(s["percent"], 50.0), str(s))
    p.feed("[batch 2/2] b.mkv")
    p.feed("[batch done 2/2] b.mkv")
    s = p.snapshot()
    check("failures survive to the end of the batch",
          s.get("failures") == ["a.mkv"] and near(s["percent"], 100.0), str(s))
    p.feed("[batch failed 2/2] b.mkv")
    s = p.snapshot()
    check("duplicate failure is not double-counted",
          s.get("failures") == ["a.mkv", "b.mkv"], str(s))


def test_batch_file_done() -> None:
    print("batch file-done marker:")
    p = app._PipelineProgress()
    p.feed("[batch 2/3] b.mkv")  # a.mkv already translated before this run
    s = p.snapshot()
    check("first file of a partial run starts at its global mark (33.3%)",
          near(s["percent"], 33.3) and s["batch"]["done"] is False, str(s))
    p.feed("[batch done 2/3] b.mkv")
    s = p.snapshot()
    check("batch-done flags the file done at 2/3",
          s.get("batch") == {"index": 2, "total": 3, "name": "b.mkv", "done": True}
          and near(s["percent"], 66.7), str(s))
    p.feed("[batch 3/3] c.mkv")
    s = p.snapshot()
    check("next [batch] clears the done flag",
          s.get("batch", {}).get("done") is False and near(s["percent"], 66.7), str(s))


# -- UI ----------------------------------------------------------------------

def test_speed_flags_argv() -> None:
    print("speed-flag argv (--no-qa / --no-separate-vocals / --no-diarize):")
    captured: list[list[str]] = []

    class _FakePopen:
        def __init__(self, argv, **kwargs):
            captured.append(argv)
            self.stdout = None  # _run_translation bails right after recording argv

    old_popen = app.subprocess.Popen
    app.subprocess.Popen = _FakePopen
    try:
        # _run_translation acquires _JOB_LOCK itself, so only the JOBS
        # setup/cleanup happen under the lock - never the calls.
        with app._JOB_LOCK:
            app.JOBS["flags"] = {"status": "queued", "log": [], "last_line": "",
                                 "progress": {}, "created_at": 0.0,
                                 "input_path": None, "output_path": None,
                                 "job_dir": None, "folder": "/tmp/folder",
                                 "stop_requested": False, "proc": None,
                                 "error": None, "argv": []}
        app._run_translation("flags", None, None, "Uncle_Fu", "Russian", None,
                             True, 30.0, True, False, None, True, None,
                             "/tmp/folder", False, True)
        argv = captured[-1]
        check("no_qa -> --no-qa", "--no-qa" in argv, " ".join(argv))
        check("no_diarize -> --no-diarize", "--no-diarize" in argv, " ".join(argv))
        check("no_separate_vocals -> --no-separate-vocals",
              "--no-separate-vocals" in argv, " ".join(argv))
        app._run_translation("flags", None, None, "Uncle_Fu", "Russian", None,
                             True, 30.0, False, False, None, False, None,
                             "/tmp/folder", False, False)
        argv = captured[-1]
        check("defaults add no speed flags",
              "--no-qa" not in argv and "--no-diarize" not in argv
              and "--no-separate-vocals" not in argv, " ".join(argv))
        with app._JOB_LOCK:
            app.JOBS.pop("flags", None)
    finally:
        app.subprocess.Popen = old_popen


def test_local_file_argv() -> None:
    print("local-file argv (no --output: result lands next to the source):")
    captured: list[list[str]] = []

    class _FakePopen:
        def __init__(self, argv, **kwargs):
            captured.append(argv)
            self.stdout = None

    old_popen = app.subprocess.Popen
    app.subprocess.Popen = _FakePopen
    try:
        with app._JOB_LOCK:
            app.JOBS["local"] = {"status": "queued", "log": [], "last_line": "",
                                 "progress": {}, "created_at": 0.0,
                                 "input_path": "/videos/clip.mkv",
                                 "output_path": "/videos/clip.translated.mkv",
                                 "job_dir": None, "folder": None,
                                 "local_file": "/videos/clip.mkv",
                                 "stop_requested": False, "proc": None,
                                 "error": None, "argv": []}
        app._run_translation("local", Path("/videos/clip.mkv"),
                             Path("/videos/clip.translated.mkv"),
                             "Uncle_Fu", "Russian", None, True, 30.0,
                             False, False, None, False, None, None, False, False, True)
        argv = captured[-1]
        check("local file passed as the input", "/videos/clip.mkv" in argv, " ".join(argv))
        check("no --output for a local file", "--output" not in argv, " ".join(argv))
        with app._JOB_LOCK:
            app.JOBS.pop("local", None)
    finally:
        app.subprocess.Popen = old_popen


def test_index_serves_progress_bar() -> None:
    print("status page markup:")
    client = app.app.test_client()
    r = client.get("/")
    check("GET / returns 200", r.status_code == 200, str(r.status_code))
    html = r.get_data(as_text=True)
    for marker in ['id="job-progress"', 'id="job-progress-bar"',
                   'id="job-progress-text"', 'id="job-progress-detail"',
                   'id="job-progress-sub"', 'id="job-progress-stage-bar"',
                   'id="job-progress-stage-text"', 'id="job-progress-stage-detail"',
                   'function renderProgress', 'function renderStageProgress',
                   'renderStageProgress(prog)', 'prog.stage_percent',
                   'id="job-progress-time"',
                   'id="job-progress-elapsed"', 'id="job-progress-eta"',
                   'function renderRunTime', 'renderRunTime(data)',
                   'function formatDuration',
                   'id="ui-tooltip"', 'function initTooltips']:
        check(f"page contains {marker}", marker in html)
    check("poll() feeds renderProgress from /status", "renderProgress(data.status" in html)
    for marker in ['id="no_qa"', 'id="no_separate_vocals"', 'id="no_diarize"',
                   "form.append('no_separate_vocals'",
                   "form.append('no_diarize'"]:
        check(f"page has speed flag {marker}", marker in html)
    # Regression: toggleAdvanced must flip to the opposite state. Using
    # `!== 'none'` re-applied the current state, so clicks never opened it.
    check("toggleAdvanced flips to the opposite display state",
          "content.style.display === 'none'" in html)
    check("done branch forces 100%", "renderProgress({ percent: 100" in html)
    check("new job resets the bar", "renderProgress(null)" in html)
    check("renderProgress shows the batch file line", "prog.batch" in html)
    for marker in ['id="pick-file-btn"', "'/pick-file'", "form.append('local_file'",
                   "data.local_file", "saved next to the original"]:
        check(f"page has local-file pick {marker}", marker in html)
    # One pick control for the file tile: the old Choose…/Browse-on-disk
    # pair must not come back.
    check("file tile has a single Browse… button",
          html.count('id="pick-file-btn"') == 1 and 'Browse…</button>' in html)
    check("no duplicate Choose… control", 'Choose…' not in html
          and 'Browse on disk' not in html)
    check("native-picker failure falls back to the browser upload",
          'res.status === 500' in html and 'fileInput.click()' in html)
    for marker in ['function pollUntil', 'function renderLines',
                   'function renderProgressBar', 'role="progressbar"',
                   'id="announce"', 'function refreshModelsStatus',
                   'started_elapsed', 'waiting for GPU',
                   'batch.done ? \'✓\'']:
        check(f"page has improvement {marker}", marker in html)
    check("tooltips are attached to data-tip elements",
          html.count('data-tip="') >= 12, str(html.count('data-tip="')))


def main() -> int:
    test_initial_state()
    test_stage_bands()
    test_stage1_milestones()
    test_stage_percent_and_step()
    test_full_context_log()
    test_legacy_per_chunk_log()
    test_percent_is_monotonic_across_qa_rounds()
    test_unrecognised_lines_are_ignored()
    test_batch_progress()
    test_batch_file_failed()
    test_batch_file_done()
    test_speed_flags_argv()
    test_local_file_argv()
    test_index_serves_progress_bar()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED: {FAILURES}")
        return 1
    print("All UI-progress checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
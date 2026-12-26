# UI Improvements Round 3 — Correctness, Visibility, and Structure

Status: **implemented** (2026-12-26). All P1–P5 items landed; covered by
the model-free UI suites (`test_ui_progress`, `test_ui_polish`,
`test_stop_resume`, `test_folder_batch`, `test_file_picker`, etc.).
Scope: `templates/index.html` (all UI work), small additions to `app.py`
where a status payload or guard is missing, and new/extended model-free
tests. No new JS dependencies, no build step — the single-file vanilla
architecture from `docs/UI_POLISH.md` is preserved.

## Current state (what already exists — do not redo)

Round 2 (`docs/UI_POLISH.md`, implemented 2026-12-25) delivered: live
per-file batch checklist + `[batch i/N]` progress, `/open-folder`,
reload re-attach (`vdub.activeJob`), settings persistence
(`vdub.settings.v1`), log follow mode + copy-log, stage chips,
`prefers-reduced-motion`, modal focus handling, Ctrl/Cmd+Enter, two-step
cleanup. Since then: a native single-file picker (`/pick-file`,
results saved next to the source), batch skip of already-translated
files, and `[batch done]` markers.

What remains is mostly defects in that machinery, stale/dead UI, and
missing feedback — not missing features.

## Goals

1. **No dead or misleading controls** — every visible control works, every
   hidden control is gone or reachable.
2. **A run is fully observable** — current file, per-file outcome
   (done/failed/pending), queued vs. running, and where the result went.
3. **No destructive surprise** — cleanup, stop, and model actions cannot
   harm a running job or hide failures.
4. **Cheaper, calmer polling** — incremental log rendering, unified
   poll helpers, retry instead of silent death on a transient error.
5. **Accessible progress** — real `progressbar` semantics without
   screen-reader spam from the log.

## Non-goals (deferred, as in Round 2)

Light theme / i18n / SSE-WebSocket / multi-folder queue / completion
sound / folder-path text input. Model-download cancellation is an
investigation item only (snapshot_download has no clean abort).

---

## P1 — Fix defects (small, high certainty)

### 1.1 Translation-model change disables Translate for folder/local-file jobs

`templates/index.html:1532-1536` — the `translate_model` change handler
sets `btn.disabled = !fileInput.files || !fileInput.files[0]`, ignoring
`selectedFolder`/`selectedLocalFile`. Changing the model after picking a
folder or on-disk file wedges the button.

**Change:** replace with `updateTranslateBtn()` (already defined at
`index.html:806` and correct for all three sources).

### 1.2 Dead Demucs/diarization sections

`templates/index.html:423, 450` — both fields are `style="display:none"`
and nothing ever unhides them, yet `loadDemucsModels()` /
`loadDiarizeModels()` (`index.html:2485, 2544`) fetch two endpoints on
every page load, and the diarization `<select>` still drives
`no_diarize` only via its empty-option check (`index.html:2300-2303`).

**Change (pick one, do not leave both):** either (a) delete both hidden
fields and their load/update JS, keeping the Advanced
`no_separate_vocals` / `no_diarize` checkboxes as the only controls
(the README already says these models are fixed), or (b) surface them
inside Advanced. Prefer (a) — matches the documented UX.

### 1.3 Model status goes stale; `setModelsStatus` is dead code

`setModelsStatus`/`showDownloadBtn` (`index.html:993-1008`) are never
called and `/models-status` (`app.py:1701`) is never fetched. The
Models row is rendered once from the Jinja `models_present` flag
(`index.html:418`), so after a successful "Download all models" the
header still says "Models missing" (the download-done path even calls
`checkModels()`, which opens a second modal over the download modal —
see 1.4).

**Change:** after any download job finishes, `GET /models-status` and
call `setModelsStatus`; hide/show the "Download all models" button from
that response. Remove the `checkModels()` call from
`pollAllModelsDownload` done (`index.html:1819`) — replace with the
status refresh plus a dropdown refresh.

### 1.4 Two modals can be visible at once; focus state clobbers

`openVerifyModal` (`index.html:1031`) and `openDownloadModal`
(`index.html:1616`) both just set `display:flex` and overwrite
`openModalEl`/`modalTrigger`. Closing one while the other is open
restores focus to the wrong trigger.

**Change:** a single `openModal(el)` / `closeModal()` pair that closes
any currently open modal first; Esc closes the one that is open.

### 1.5 Polling dies permanently on a transient fetch error

- `pollVerify` catch (`index.html:1144-1149`) never re-enables
  `checkBtn` — one dropped request bricks "Check models" until reload.
- `poll` catch (`index.html:2148-2156`) disables Translate and never
  retries; a 1.2 s blip ends the view of a still-running job.
- `pollModelDownload` / `pollAllModelsDownload` catches
  (`index.html:1707`, `1831`) end polling with no retry.

**Change:** unify on one `pollUntil(fn, interval)` helper (see P4.1)
that retries up to N times with backoff, re-enables the originating
button on terminal failure, and only surfaces "Connection error" after
the retries are exhausted. Job polling should keep the status panel
and, after retries, offer a "Retry" affordance rather than a dead end.

### 1.6 Cleanup can delete a running job's temp directory

`app.py:2344-2366` removes every `qwen3_ui_*` / `qwen3_asr_tss_*` dir
unconditionally; the UI button (`index.html:1859`) does not check
`runActive`. A cleanup click mid-run deletes the uploaded input /
in-flight output.

**Change:** backend skips temp dirs belonging to queued/running jobs
(their `job_dir` in `JOBS`); UI disables the cleanup button while
`runActive`. Keep the existing two-step arm.

### 1.7 Subtitle download link shown even when subtitles were disabled

`index.html:2111-2113` always shows the subtitles link on done. With
`--no-subtitles` the sidecar fallback may still work, but this is
unchecked. **Change:** include `embed_subtitles` (already stored on the
job) in `/status` and only show the link when it was enabled; verify
the backend fallback path in a test either way.

## P2 — Run visibility and pre-flight feedback

### 2.1 Per-file failure state in the batch checklist

Today a failed file stays `○ pending` in the checklist
(`index.html:907-926`) — indistinguishable from not-yet-run; failures
only exist as `FAILED:` lines in the log (`pipeline.py` `run_batch`).

**Change:** `run_batch` prints `[batch failed {pos}/{total}] {name}`
on failure (parallel to `[batch done …]`); `_PipelineProgress` records
a `failures` list in the snapshot; the checklist renders failed rows
with `✗` (and `/folder-info` gains a `failed` flag only if the
checkpoint is extended — prefer deriving from the progress snapshot
plus the on-disk output check, no checkpoint format change).

### 2.2 Queued vs. running, and honest elapsed/ETA

`renderRunTime` (`index.html:2032-2061`) counts `elapsed` from job
creation, including time spent queued behind `_PIPELINE_SEMAPHORE`,
and renders "ETA —" until the first percent arrives.

**Change:** record `started_at` in `_run_translation` when the pipeline
actually spawns (`app.py:1250` area) and expose `queued` vs `running`
plus `started` in `/status`; show "Queued — waiting for the GPU" and
start elapsed/ETA at `started_at` (fall back to `created_at` for old
jobs).

### 2.3 Pre-flight checks before Translate

- File size > 2 GB (`MAX_UPLOAD_BYTES`, `app.py:33`) is only discovered
  after the upload; reject client-side in `setFile` with a clear error.
- `accept` on the file input (`index.html:403`) lists only
  `video/*,.mkv,.mp4,.mov,.webm`, while the server accepts 20+ media
  types including audio. Align the attribute with
  `ALLOWED_UPLOAD_EXTENSIONS`, and reject unsupported drag-and-drop
  files client-side (currently `setFile` accepts anything).
- On pick, show the expected result: e.g. `→ clip.translated.mkv
  (next to original)` for local-file/folder sources, `→ download
  after run` for uploads.
- If the selected translation model is not downloaded
  (`selectedModelIsDownloaded`, `index.html:1554`), warn inline next to
  Translate instead of failing mid-run after an upload.

### 2.4 Job history beyond the last job

Only `vdub.activeJob` is kept; after the 24 h TTL (`app.py:47`) upload
results vanish with no notice. **Change:** keep a small
`vdub.recentJobs` list (id, kind, source name, status, done-at) for
the last ~5 finished jobs, rendered as a compact "Recent runs" row
under the status panel; each entry re-attaches via `/status` and
hides itself on 404. Upload jobs get a "download within 24 h" hint on
done.

## P3 — Accessibility and responsive polish

### 3.1 Progressbar semantics without log spam

The status panel is `aria-live="polite"` (`index.html:611`) and
`renderLog` rewrites it every poll — a screen reader would re-read the
whole log. **Change:** move `aria-live` to a visually-hidden
"announcement" element updated only on status transitions
(Queued/Running/Done/Failed) and batch-file changes; give the overall
bar `role="progressbar" aria-valuenow/min/max` and `aria-label`, and
mark the log `aria-hidden` (or `aria-label="Run log"` with
`aria-live="off"`).

### 3.2 Layout and focus

- `body` uses `align-items: center` (`index.html:33`) — a card taller
  than the viewport clips its top. Switch to `align-items: flex-start`
  with `margin: auto` on the card, or `align-items: safe center`.
- Modals focus only the close button (`index.html:1018`); Tab can
  leave the dialog. Add a simple focus trap (keep Tab/Shift+Tab inside
  while a modal is open).
- `.tile-head` (`index.html:63`) does not wrap; "Choose…" + "Browse
  on disk…" overflow at 360 px. Add `flex-wrap: wrap` and test at
  360 px.
- Replace the inline `onclick="toggleAdvanced()"` (`index.html:571`)
  and inline `oninput` on the volume slider (`index.html:566`) with
  addEventListener wiring (already the norm elsewhere).
- Fix the persistence comment/code mismatch: source language *is*
  persisted (`index.html:2364, 2391`) despite the comment at
  `index.html:2354` saying it is not. Persist `demucs_model` too if
  1.2(a) is not chosen; otherwise drop it from the form entirely.
- Tooltips are hover/focus only — acceptable for a desktop-local tool,
  but ensure `data-tip` elements remain usable without hover (they are
  all also labeled). No change beyond a note in the manual pass.

## P4 — Structure and performance (same file, no build step)

### 4.1 One polling helper, one progress renderer

Six near-duplicate loops exist: `poll` (1.2 s), `pollVerify`,
`pollModelDownload`, `pollAllModelsDownload`, `pollAudioDownload`,
`scheduleStateRefresh` (`index.html:1119, 1365, 1493, 1686, 1811,
2147`). Extract:

- `pollUntil({fetch, onData, interval, maxRetries})` returning a
  cancel handle, used by all six.
- One `renderProgressBar(bar, text, pct)` used by the job, stage-sub,
  modal, demucs, and diarization bars instead of five hand-rolled
  width/text updates.
- One `renderLogInto(el, lines)` shared by the job, modal, and verify
  logs (see 4.2).

### 4.2 Incremental log rendering

`renderLog` (`index.html:1910`) clears `innerHTML` and rebuilds all
nodes on every 1.2 s poll, losing text selection and forcing layout.
The server already caps the payload to the last 50 lines
(`app.py:1289`) — keep that cap, but render incrementally: keep the
last rendered line count, append only new lines, and drop leading
nodes when the cap trims. Same for the modal/verify logs.

### 4.3 Shared model-status logic

`updateDemucsStatus` / `updateDiarizeStatus` (`index.html:2446, 2507`)
are ~40-line twins. If 1.2(a) deletes them this is moot; if the
sections are surfaced, collapse into one `updateAudioModelStatus(kind)`
driven by a small config table.

### 4.4 Server-side cheap wins

- `/folder-info` re-scans and `stat`s the whole folder every other
  poll tick. Cache by `(folder, mtime)` server-side for ~2 s; the
  checklist's correctness does not need sub-second freshness.
- `/status` returns the full 50-line log on every poll; combined with
  4.2 the client can ignore unchanged payloads via a cheap `len` +
  last-line check before re-rendering.

## P5 — Tests

All model-free, following the existing `check()` pattern; no existing
test file needs renaming or ID changes.

- `tests/test_ui_polish.py`: extend with `role="progressbar"`,
  announcement element, modal-trap marker, `updateTranslateBtn` in
  the model-change handler (static marker), cleanup-disabled-while-
  running marker.
- `tests/test_ui_progress.py`: `[batch failed …]` parsing + `failures`
  in the snapshot; batch-done/failed rows in the checklist markup.
- `tests/test_folder_batch.py` / `tests/test_stop_resume.py`:
  `[batch failed]` line on a failing file; `/status` exposes
  `embed_subtitles` and `started`.
- `tests/test_file_picker.py`: local-file job's expected-output hint
  data (input/output pair) and cleanup skipping a running job's
  `job_dir` (`app.py` cleanup test with a registered running job).
- `tests/test_ui_progress.py` (or new `test_ui_models.py`):
  `/models-status` reflected after download-done (stubbed runner +
  `setModelsStatus` call marker); verify-poll retry re-enables the
  button.
- Manual pass (record in the implementing commit): 360 px viewport,
  keyboard-only run (Tab → pick → Ctrl+Enter → Stop → Resume),
  reload mid-batch, cleanup during a run, model change after folder
  pick, download-all completion (single modal, status text updated).

## Risks and constraints

- Single-file template grows further; P4 mitigates with shared
  helpers rather than a framework or build step.
- `[batch failed]` changes a log contract only `app.py`'s parser
  consumes — low blast radius; existing batch tests assert exact
  stdout lines and must be updated in the same commit.
- Focus-trap and aria changes must not break the existing
  `test_ui_polish.py` marker checks; keep all current IDs.
- Removing the hidden Demucs/diarization fields (1.2a) changes the
  submit form (`demucs_model` field) — update `test_folder_batch` /
  `test_source_language` argv expectations in the same commit.
- Job TTL and cleanup changes must not delete a `job_dir` that is
  still registered as queued/running; the sweep already skips those
  statuses, cleanup must match it.

# UI Polish Round 2 — Batch Visibility, Continuity, Accessibility

Status: implemented (2026-12-25) — workstreams P1–P6 all landed; covered by
`tests/test_ui_polish.py` plus the five existing UI suites.

## Overview

A proposed refinement of the web UI (`templates/index.html`), focused on the
parts users actually feel: monitoring long batch runs, withstanding page
reload, retaining settings across sessions, reading logs, and operating the
page with a keyboard / screen reader. All items are model-free and testable
with the existing GPU-less test patterns.

Scope: `templates/index.html` (all UI work), one small addition to `app.py`
(`/open-folder/<job_id>`), one new test file. No new JS dependencies, no
build step — the single-file vanilla architecture is preserved.

## Current State (rationale)

- Single 2039-line `templates/index.html`: dark card UI, source tiles, models
  section, voice/language, output, advanced settings section, status console
  with progress bar + elapsed/ETA, tooltips, two modals, cleanup row.
- Folder batches just landed: `/folder-info` returns
  `files: [{name, done}]` (app.py:2106-2113); progress snapshots carry
  `batch: {index, total, name}` (app.py:947-953). The UI only shows counts —
  the per-file list is unused, and there is no way to open the results after
  a batch (the download link is hidden for folder jobs).
- Page reload loses `currentJobId`: the job keeps running server-side but the
  UI forgets about it (JOBS is in-memory, `/status/<id>` works for any live job).
- Form settings are never persisted; every visit starts from defaults.
- `renderLog` force-scrolls to the bottom on every poll (index.html:1666) —
  scrolling back through the log fights the 1.2s poll.
- No light theme, no reduced-motion support, minimal ARIA, modals close only
  via ×/overlay-click, cleanup is one click away from deleting temp files.

## Workstreams (in priority order)

### P1 — Batch run visibility

1. **Live per-file checklist** inside the status panel (`#job-files`, folder
   jobs only, between the progress block and the log):
   - During a folder run, poll `/folder-info?path=<folder>` every other poll
     tick (~2.4s) and render one row per file:
     `✓ name` (done: `.translated.mkv` exists or is checkpointed),
     `▶ name` (current: matches `progress.batch.name`), `○ name` (pending).
   - Auto-scroll the checklist to the current row; keep the final list after
     done (all ✓); on stop, remaining files stay ○.
   - Collapsible header ("Files 3/12") so it never dominates single-file runs
     (hidden entirely for them).
2. **"Open results folder" button** for completed folder jobs (`#open-folder-btn`,
   shown in the done state next to the status title):
   - New endpoint `POST /open-folder/<job_id>` in app.py: opens
     `JOBS[job_id]["folder"]` with the platform opener (`open` on macOS,
     `xdg-open` on Linux, otherwise 501). 404 for unknown jobs, 400 when the
     job is not a folder job or the directory is gone. **No arbitrary-path
     parameter** — the path always comes from the job registry, so the endpoint
     cannot be used to open unrelated directories.
   - The button hides itself if the call fails (e.g. after a server restart
     wiped the job registry).
3. **Final elapsed time**: keep the time row visible on done/stop as
   "took m:ss" instead of hiding it (renderRunTime currently hides it for any
   non-running status, index.html:1707-1710).

### P2 — Continuity and persistence

4. **Re-attach to a running job after reload**:
   - On successful submit: `localStorage.setItem('vdub.activeJob', jobId)`;
     clear it when the job reaches done/error/stopped and on 404.
   - On page load, if the key exists: `GET /status/<id>` —
     running/queued → set `currentJobId`, show the status panel,
     `showRunControls(true, !!data.folder)`, render log/progress, resume
     polling (reuse the existing poll branches); terminal status → render that
     terminal state once; 404 → silently clear the key.
   - No backend change needed; a server restart simply 404s and the key clears.
5. **Persist form settings** (`localStorage['vdub.settings.v1']`):
   speaker, target language, source language, translation model,
   embed-subtitles, original volume, no_qa, no_phrase_level, advanced
   open/closed. Save on `change`/`input`; restore on load **before**
   `loadTranslationModels()` runs; for the translation model, re-apply after
   its options load only if the saved value exists (else keep the default).
   File/folder selections are deliberately not persisted (ephemeral machine
   state; the folder picker is native).

### P3 — Log console

6. **Follow mode**: remember whether the user is near the bottom (within 24px)
   on `scroll`; `renderLog` only auto-scrolls while following. When new lines
   arrive and the user has scrolled up, show a "↓ latest" pill above the log;
   clicking it (or scrolling back down) re-enables follow.
7. **"Copy log" button** in the status head: `navigator.clipboard.writeText`
   of the rendered lines with a `execCommand` fallback and a transient
   "copied ✓" label.
8. **Dark scrollbars** for `.log` and the checklist (`::-webkit-scrollbar` +
   `scrollbar-width`), plus `::selection` tint.

### P4 — Accessibility and keyboard

9. Semantics: `role="status"` + `aria-live="polite"` on the status panel;
   advanced header becomes a real `<button>` with `aria-expanded`/`aria-controls`
   (replaces the `onclick` div); `<main>` landmark around the card;
   `aria-label`s on icon-only controls.
10. Modals: `role="dialog"` + `aria-modal="true"` + `aria-labelledby`, Esc
    closes the topmost modal, focus moves to the close button on open and is
    restored to the trigger on close.
11. `@media (prefers-reduced-motion: reduce)`: disable the pulse/sheen/
    modal-in animations and the bar transition.
12. Keyboard: Ctrl/Cmd+Enter runs the job when the Translate button is
    enabled (same path as clicking it); Esc handled per item 10.

### P5 — Progress visualization and small polish

13. **Stage chips** above the bar: Transcribing / Translating / Speech / Mix,
    driven by the `stage` field already in every progress snapshot (bands
    0/30/55/90): completed = dim check, current = accent, future = faint.
    Hidden when `prog == null`.
14. Inline SVG favicon (data URI, mic/clapper glyph) — kills the 404 and
    gives the tab an identity.
15. Log empty state ("waiting for output…") shown until the first line arrives.

### P6 — Safety

16. **Two-step cleanup**: first click turns the button into "Sure? Click
    again" (warning color, reverts after 3s); only the second click runs
    `/cleanup`. No `confirm()` dependency, no new markup beyond the label swap.

## Deferred on purpose (pull any of these in if wanted)

- **Light theme / `prefers-color-scheme` toggle** — doubles the token surface
  and invites contrast regressions; the dark look is the established brand.
- **SSE/WebSocket instead of 1.2s polling** — backend rework; polling is fine
  at this scale and the re-attach feature covers the reload case.
- **Folder path text input** — deliberately removed earlier; the native
  picker is the design.
- **Multi-file / multi-folder queue** — the pipeline accepts one input or one
  folder; UI-only queues would be misleading.
- **UI i18n** — English-only tool for now.
- **Completion sound** — would need a WebAudio beep or an asset; trivial to
  add later if wanted.

## Test plan

- New `tests/test_ui_polish.py` (model-free, same `check()` pattern):
  - Markup/JS markers: `id="job-files"`, `id="open-folder-btn"`,
    `id="log-latest"`, copy-log control, `role="status"`, `aria-live`,
    `aria-expanded`, `prefers-reduced-motion`, favicon, `vdub.activeJob`,
    `vdub.settings`, Esc handler, stage-chips container.
  - `/open-folder/<job_id>`: register a fake folder job in `app.JOBS`,
    monkeypatch `app.subprocess.Popen` and assert argv is the platform opener
    + the job's folder; unknown job → 404; file job (`folder=None`) → 400.
  - Cleanup two-step marker.
- The five existing UI suites must pass **unmodified** — no renaming of
  existing IDs or markers (folder picker, folder batch, source language,
  stop/resume, UI progress contracts).
- Manual pass: start a folder batch → reload mid-run (re-attach + checklist
  fills in) → settings survive a reload → cleanup needs two clicks → Esc
  closes modals → reduced-motion kills animations.

## Risks and constraints

- Stale `vdub.activeJob` after a server restart → handled by the 404 path
  (key cleared, UI back to idle).
- Checklist polling adds one extra `/folder-info` call per ~2.4s during
  folder runs only — a cheap directory scan, negligible.
- `open`/`xdg-open` availability: guard by platform, 501 elsewhere; the
  button hides on any endpoint failure.
- `templates/index.html` stays a single file; all new JS is vanilla and
  follows the existing const/function style.

## TODO scan (checked before saving this plan)

Repo-wide scan for `TODO|FIXME|XXX|HACK` on 2026-12-25:

- **First-party code — one TODO**: `vtlib/diarize.py:308` —
  `assign_speaker_to_text()` is a placeholder that returns the text unchanged
  ("Implement proper text-speaker alignment"). It is exported from `vtlib`
  and only used by `test_diarization_infer.py`; the main pipeline
  (`app.py`/`pipeline.py`) never calls it. It is a diarization-quality item,
  unrelated to the UI, and stays out of scope for this plan.
- `docs/archive/*` — informational mentions inside archived review notes.
- `DiariZen/pyannote-audio/**` — vendored third-party library (pyannote),
  not ours to fix.

No pending TODO blocks or changes this UI plan.
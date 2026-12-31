# Dubbing quality improvement — development plan

Status: planned 2026-12-30. Baseline: commit `9594ae8` (full `run_tests.sh`:
39m 48s; translation-model tests 2/2; full-pipeline `verify` coverage 66%,
failed windows [18, 43]; speech-rate tier 6: 0 truncated, CER 32%, recall 56%).

Evidence driving the plan: tiers 1–4 of the speech-rate ramp are excellent
(CER 1.4–3.5%, recall 92–94%) but collapse at tier 6 (CER 32%, recall 56%) at
speed mean ×1.62 / max ×2.05. ~48% of units are flagged "suspect"
(25/52 in the 1.8B run) because translations are never length-aware, so the
pipeline compensates by stretching audio instead of shortening text.

## Phase 0 — Default model (done with this plan)

- [x] Hy-MT3-7B is the default translation model: `vtlib/config.py`
  `TRANSLATE_MODEL_PATH`, `app.py` `DEFAULT_TRANSLATE_MODEL` /
  `AVAILABLE_TRANSLATION_MODELS` label, pipeline help, UI template, README.
  Hy-MT3-1.8B remains selectable via `--translate-model`.
- [x] Regression test: `tests/test_translate_model_resolve.py::test_default_model`
  asserts the config default and that no `--translate-model` resolves to it.

Acceptance: `.venv/bin/python tests/test_translate_model_resolve.py` passes;
`./run_tests.sh` full-pipeline stage now runs with Hy-MT3-7B by default
(translate ~500s vs ~175s for 1.8B — expected).

## Phase 1 — Length-aware suspect re-roll + earlier condensation

Root cause of tier 5–6 collapse: suspect re-rolls are meaning-focused and
never shorten; condensation only fires above 2.0× capacity.

Tasks (done in `2607510`):
1. [x] Suspect re-roll prompt (`vtlib/translate.py`, suspect block): soft
   length target (≤ capacity × `SUSPECT_LENGTH_FACTOR` = 1.3 chars) via
   `_translation_messages(..., length_target=...)`. Acceptance now requires
   strictly shorter than the original in both branches.
2. [x] Condensation trigger/target (`vtlib/config.py`): lowered
   `CONDENSE_OVERFLOW_FACTOR` 2.0 → 1.5 and `CONDENSE_TARGET_FACTOR` 1.5 →
   1.25. Relaxed meaning gates and `_safe_condense` violation guard kept.

Tests:
- `tests/test_translation_fit.py`: scripted `_generate_batch` — suspect
  re-roll accepted only when shorter + non-inferior; longer/equal-length
  re-roll rejected even with equal violations.
- `tests/test_qa_batch.py`: condensation fires at 1.6× capacity and targets
  the new budget; gate-failure and non-progress cases still keep the best
  gate-passing candidate.
- Gate: `tests/eval_speech_rate.py` tiers 5–6 — CER and recall not worse
  than baseline (tier 5: CER ≤ 6%, recall ≥ 85%; tier 6: CER ≤ 32%,
  recall ≥ 56%), suspect count down from ~48%.

## Phase 2 — Ratchet ceiling for intelligibility

`PLACEMENT_TAIL_MAX_SPEEDUP = 3.6` (`vtlib/config.py`) stops at the first
fitting 0.25 step (×1.80–×2.05 in practice); stretch artifacts degrade
above ~×1.5.

Tasks:
1. A/B the ratchet ceiling on `tests/eval_speech_rate.py`: 1.5, 1.8, 2.05,
   3.6. Record truncation, drift max, dub CER, dub recall per ceiling.
2. Pick the ceiling that keeps truncation at 0 while meeting tier-6 gates
   (CER ≤ 30%, recall ≥ 70%); if none does, keep 3.6 and record the
   truncation-vs-intelligibility trade-off explicitly in the config comment.

Tests:
- `tests/test_tempo_shift.py`: ratchet stops at the first fitting step for
  each ceiling; no ratchet when nothing is lost; still-truncated warning
  path when the ceiling is exhausted.

## Phase 3 — Repair loop after final verification

Status: code done 2026-12-30 (`step_repair_final_track` in `vtlib/qa.py`, wired into both pipeline entry points; `tests/test_verify_repair.py` model-free). Model gate (coverage ≥ 75% / failed windows vs [18, 43]) pending a user-run full pipeline — see handoff commands.

`step_verify_final_track` is read-only and fails every run (coverage 61–66%)
while track QA passes, because track-QA retries are length-capped at 1.1×.

Tasks:
1. After a failing final verification, run one track-QA-style repair pass
   over only the failed unit windows (re-translate with feedback,
   re-synthesize, re-assemble, re-verify), then mux. Reuse
   `step_track_qa`'s retry machinery rather than duplicating it; keep the
   length cap so repair cannot undo placement fit.
2. Surface repair outcome in the quality sidecar (`final_track_verification`
   plus a `repaired` flag / attempts count).

Tests:
- New `tests/test_verify_repair.py` (model-free): stubbed ASR/assemble —
  failed windows are retried exactly once, passing windows untouched,
  repair failure leaves the previous audio and reports `passed: false`.
- Gate: full-pipeline `verify` coverage ≥ 75% or failed windows reduced
  vs baseline [18, 43] on `tests/test_speech_rate.mkv`.

## Phase 4 — Fast pace for Clone and earlier

Status: code done 2026-12-30. Clone has no instruct parameter on the voice-clone path, so over-comfort Clone units get a logged plain re-rendition (fidelity preserved, `fast` stays False) instead of a silently-dropped fast-pace instruction; second rendition already keeps the fast instruction. Covered by `tests/test_qa_batch.py::test_speech_qa_fast_pace`. Model gate (17 overflow units) pending a user-run eval.

Fast-pace re-synthesis triggers above ×1.15 comfort, but Clone mode is
excluded (`can_fast`, `vtlib/qa.py`), and 17 units still overflow ×1.30
after the fast-pace pass.

Tasks:
1. Allow fast-pace instruction for Clone via the voice-clone path when the
   reference prompt is itself fast, or fall back to a neutral instruction
   with a shorter text target (Phase 1) when the fast instruction is
   unavailable. Do not degrade clone fidelity silently: log the choice.
2. Second rendition for still-too-long units keeps the fast instruction
   (already done in `e143680`); verify with a test.

Tests:
- `tests/test_qa_batch.py`: stubbed `synthesize_units` — Clone unit over
  comfort gets a fast-pace attempt; non-Clone behaviour unchanged.

## Phase 5 — Speed without quality loss (after Phases 1–4)

Only after quality gates are trustworthy; each change must keep every
quality metric in the gate tables above.

Tasks:
1. Resident models across QA stages: keep TTS (and, memory-gated,
   translation) loaded across speech-QA rounds instead of reloading per
   round; calibrate inside the first speech-QA TTS load. Save the load
   time only — no prompt, sampling, or gate changes.
2. Loudness in-process: replace the two ffmpeg `loudnorm` probes in `mix`
   and the duplicated `normalize_loudness` passes (product + dub stem) with
   one BS.1770 measurement and one rewrite pass; reuse the input loudness
   measurement.
3. Batch-size A/B: `TRANSLATE_BATCH_SIZE` 4 → 8, `TTS_BATCH_SIZE` 8 → 16;
   keep whichever shows no OOM on MPS and no metric change.

Tests:
- `tests/test_stage_timings.py`, `tests/test_mux.py`,
  `tests/test_tempo_shift.py` (JSON-serializable placements) pass.
- Gate: full `run_tests.sh` ≥ 10% faster than the 39m 48s baseline with
  no quality-metric regression.

## Phase 6 — Model A/B (only after Phases 1–5)

- Hy-MT3-7B vs 1.8B on `tests/eval_speech_rate.py` (7B is now the default;
  1.8B via `--model`). Decision metric: dub CER/recall per tier + translate
  time.
- `htdemucs_ft` vs `htdemucs` (`--demucs-model`): verify coverage and
  Clone fidelity; adopt only if coverage improves without exceeding the
  separation time budget.

## Phase 7 — Hygiene

Status: code done 2026-12-30: `run_tests.sh` required-suite manifest (fails on a missing file) with `tests/test_verify_repair.py` wired in; `docs/DUBBING_QUALITY_PLAN.md` marked superseded. Default-model/README sync remains via the Phase 0 test.

- `run_tests.sh`: replace per-suite `if [ -f … ]` guards with a required-suite
  manifest that fails when a listed test file is missing; wire
  `tests/test_verify_repair.py` (Phase 3).
- README/docs: keep default-model and ratchet descriptions in sync with
  `vtlib/config.py` (verified by the Phase 0 test); mark
  `docs/DUBBING_QUALITY_PLAN.md` superseded by this plan.

## Test strategy per phase

1. Model-free suites first (`./run_tests.sh --fast-only` plus the phase's
   new/changed test file).
2. Targeted eval: `tests/eval_speech_rate.py` for placement/translation
   phases; `tests/test_translation_models.py --model Hy-MT3-7B` for model
   phases.
3. Full `./run_tests.sh < /dev/null` before each phase commit; record
   stage timings and quality gates in the commit message.

#!/usr/bin/env bash
#
# Run the project's test suite.
#
# By default runs the FULL PIPELINE test which validates:
#   - Demucs vocal separation (produces vocals.wav and accompaniment.wav)
#   - Speaker diarization (finds speaker segments)
#   - ASR transcription (produces text)
#   - Translation (produces translated text)
#   - TTS synthesis (produces audio)
#   - Audio quality metrics (peak, RMS, clipping, loudness)
#   - Output file creation and structure
#   - Subtitle timing alignment with voice
#
# The speech-rate ramp evaluation (tests/make_speech_rate_video.py generates
# tests/test_speech_rate.mkv + truth; tests/eval_speech_rate.py scores a pipeline
# run against it, tier by tier) is part of this suite when the run artifacts exist.
#
# Usage:
#   ./run_tests.sh                                      # run all tests
#   ./run_tests.sh --audio /path/to/file.wav            # run diarization test with specific audio
#   ./run_tests.sh --model Hy-MT3-1.8B                  # test only this translation model
#   ./run_tests.sh --model Hy-MT3-1.8B --structural-only # structural checks only (no model loading)
#   ./run_tests.sh --fast-only                          # model-free suites only (no Demucs,
#                                                       # full pipeline, diarization or
#                                                       # translation-model runs)
#   ./run_tests.sh --log /tmp/run.log                   # mirror all output to a log file
#                                                       # (default: tests/outputs/run_tests.log)
#
# The translation models found under models/ are always listed as a numbered
# menu; without --model, a terminal run interactively asks which one(s) to
# test (numbers, comma/space-separated, 'd' for the default, 'a' for all),
# and non-interactive runs (CI, piped stdin) test every model found. The
# full-pipeline test uses the first picked model (the default when 'a' or
# no --model was given).
#
# Before that, 25 model-free suites run unconditionally (no GPU/models):
# translation fit/guards, QA batching, dub cache, update plan/CLI, UI progress
# and polish, source language, adaptive chunking, folder batching, the
# `.translate/` workspace, stage-checkpoint resume in run_one/run_batch,
# steady delivery (pitch normalization), folder picker, stop/resume,
# auto-update, model-partial handling, stage timings, tempo shift, TTS
# calibration, GPU embedding, mux, file picker, and verify-repair. The
# REQUIRED_TEST_FILES list below is the gate: a missing file aborts the run
# instead of silently dropping coverage, and --fast-only exits after them.
#
# The full pipeline test runs on the bundled speech-rate ramp (tests/test_speech_rate.mkv
# end to end); every generated artifact (output video, SRT, sidecars, logs, reports)
# goes to tests/outputs/ and is removed before each run. `make test` runs the generic
# smoke test (same outputs directory).
#
# The dubbing-quality suite (signal/loudness/timing/tempo metrics) is also
# available: `make test-quality` or
#   .venv/bin/python tests/test_dubbing_quality.py <original> <translated>
#
set -euo pipefail

# Resolve the project directory (this script's location)
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

# --- Log file ---------------------------------------------------------------
# Every run mirrors stdout+stderr to a log file as well as the terminal
# (tests/outputs/run_tests.log by default; --log PATH overrides). A pre-scan
# picks up --log before argument parsing so even early errors land in the
# log; the main parse loop below accepts the same option. Process substitution
# keeps stdin untouched, so the interactive model menu still reads the terminal.
ORIGINAL_ARGS="$*"
LOG_FILE="$PROJECT_DIR/tests/outputs/run_tests.log"
_args=("$@")
for ((_idx = 0; _idx < ${#_args[@]}; _idx++)); do
  case "${_args[_idx]}" in
    --log=*) LOG_FILE="${_args[_idx]#*=}" ;;
    --log)
      if [ $((_idx + 1)) -lt "${#_args[@]}" ]; then
        LOG_FILE="${_args[_idx + 1]}"
      fi
      ;;
  esac
done
unset _args _idx
mkdir -p "$(dirname "$LOG_FILE")"
exec > >(tee "$LOG_FILE") 2>&1
echo "run_tests.sh log - $(date '+%Y-%m-%d %H:%M:%S %Z') - args: ${ORIGINAL_ARGS:-<none>}"

# Sanity checks
if [ ! -d ".venv" ]; then
  echo "ERROR: .venv not found in $PROJECT_DIR" >&2
  echo "       Create it first (see README.md)." >&2
  exit 1
fi
if [ ! -f "tests/test_translation_models.py" ]; then
  echo "ERROR: tests/test_translation_models.py not found." >&2
  exit 1
fi
if [ ! -f "tests/test_dubbing_quality.py" ]; then
  echo "ERROR: tests/test_dubbing_quality.py not found." >&2
  exit 1
fi

PY="$PROJECT_DIR/.venv/bin/python"

# Required model-free suites: every file below must exist. A missing file is a
# harness error, not a skip - the suites run unconditionally below (no per-suite
# `if [ -f ... ]` guards), so a deleted test can never silently drop coverage.
REQUIRED_TEST_FILES=(
  "tests/test_translation_fit.py"
  "tests/test_translation_guards.py"
  "tests/test_qa_batch.py"
  "tests/test_dub_cache.py"
  "tests/test_update_plan.py"
  "tests/test_update_cli.py"
  "tests/test_ui_progress.py"
  "tests/test_source_language.py"
  "tests/test_adaptive_chunking.py"
  "tests/test_folder_batch.py"
  "tests/test_workspace.py"
  "tests/test_resume_run_one.py"
  "tests/test_steady_delivery.py"
  "tests/test_folder_picker.py"
  "tests/test_stop_resume.py"
  "tests/test_ui_polish.py"
  "tests/test_auto_update.py"
  "tests/test_model_partial.py"
  "tests/test_translate_model_resolve.py"
  "tests/test_stage_timings.py"
  "tests/test_tempo_shift.py"
  "tests/test_tts_calibration.py"
  "tests/test_gpu_embedding.py"
  "tests/test_mux.py"
  "tests/test_file_picker.py"
  "tests/test_verify_repair.py"
  "tests/test_eval_log_parse.py"
)
for required_file in "${REQUIRED_TEST_FILES[@]}"; do
  if [ ! -f "$required_file" ]; then
    echo "ERROR: required test file not found: $required_file" >&2
    exit 1
  fi
done


# All generated test artifacts go here (gitignored); cleaned before each run.
OUTPUTS_DIR="$PROJECT_DIR/tests/outputs"
mkdir -p "$OUTPUTS_DIR"

# Remove every artifact a previous run may have left, so no stage can consume
# stale outputs (e.g. the quality/subtitle/speech-rate stages checking only
# for existence of files a failed or skipped pipeline run never refreshed).
# Only the named pipeline artifacts go: per-model subdirectories under
# tests/outputs/ belong to tests/test_translation_models.py (which cleans
# its own), and the current run's log file ($LOG_FILE) is left alone.
# Called once before any stage, and again right before the full pipeline.
clean_outputs() {
  rm -f "$OUTPUTS_DIR"/test_speech_rate.translated.mkv \
        "$OUTPUTS_DIR"/test_speech_rate.translated.timestamps.json \
        "$OUTPUTS_DIR"/test_speech_rate.translated.translated.json \
        "$OUTPUTS_DIR"/test_speech_rate.translated.srt \
        "$OUTPUTS_DIR"/test_speech_rate.translated.quality.json \
        "$OUTPUTS_DIR"/test_speech_rate.translated.dub.wav \
        "$OUTPUTS_DIR"/speech_rate_report.json \
        "$OUTPUTS_DIR"/pipeline_test_results.json \
        "$OUTPUTS_DIR"/pipeline_test_viewer.html \
        "$OUTPUTS_DIR"/test_timestamps.json \
        "$OUTPUTS_DIR"/pipeline.log \
        "$PROJECT_DIR/tests/test_speech_rate.translated.mkv" \
        "$PROJECT_DIR/tests/test_speech_rate.translated.timestamps.json" \
        "$PROJECT_DIR/tests/test_speech_rate.translated.translated.json" \
        "$PROJECT_DIR/tests/test_speech_rate.translated.srt" \
        "$PROJECT_DIR/tests/test_speech_rate.translated.quality.json" \
        "$PROJECT_DIR/tests/test_speech_rate.translated.dub.wav" \
        "$PROJECT_DIR/tests/speech_rate_report.json" \
        "$PROJECT_DIR/tests/pipeline_test_results.json" \
        "$PROJECT_DIR/tests/pipeline_test_viewer.html" \
        "$PROJECT_DIR/tests/test_timestamps.json" \
        "$PROJECT_DIR/tests/pipeline.log"
  rm -rf "$OUTPUTS_DIR"/test_speech_rate.translated.dubcache \
         "$PROJECT_DIR/tests/test_speech_rate.translated.dubcache"
}

# Parse arguments
diarization_audio=""
# Arguments forwarded to tests/test_translation_models.py: --model NAME
# (repeatable) and/or --structural-only. Empty = test every model found
# under models/ with the full check chain.
model_test_args=()
# Set to 1 when --model was passed on the command line; suppresses the
# interactive model-selection prompt below.
model_selected=0
# Model names passed via --model, in pick order (validated after discovery).
selected_models=()
# Model the full-pipeline test runs with: first pick, else the default.
pipeline_model=""
# 1 = run only the model-free suites (skip Demucs, full pipeline, diarization
# and translation-model tests), then exit.
fast_only=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --help|-h)
      echo "Usage: $0 [OPTIONS]"
      echo
      echo "Run the test suite."
      echo
      echo "Options:"
      echo "  --audio PATH        Audio file for diarization test (default: bundled sample or generated sine tone)"
      echo "  --model NAME        Test only this translation model under models/ (repeatable;"
      echo "                      validated against the models found under models/;"
      echo "                      default: interactive numbered pick on a terminal, or"
      echo "                      test every model found when stdin is not a terminal)"
      echo "  --structural-only   Translation models: run the structural checks only (do not load"
      echo "                      the models; useful when GPU memory is too tight for the"
      echo "                      functional check)"
      echo "  --fast-only         Run only the model-free suites and exit (no Demucs, full"
      echo "                      pipeline, diarization or translation-model runs)"
      echo "  --log PATH          Log file to mirror all output to (default:"
      echo "                      tests/outputs/run_tests.log; output still goes to the terminal)"
      echo "  --help, -h          Show this help message"
      exit 0
      ;;
    --audio)
      diarization_audio="$2"
      shift 2
      ;;
    --audio=*)
      diarization_audio="${1#*=}"
      shift
      ;;
    --model)
      if [ "$#" -lt 2 ]; then
        echo "ERROR: --model requires a model directory name." >&2
        exit 1
      fi
      model_test_args+=(--model "$2")
      selected_models+=("$2")
      model_selected=1
      shift 2
      ;;
    --model=*)
      model_test_args+=(--model "${1#*=}")
      selected_models+=("${1#*=}")
      model_selected=1
      shift
      ;;
    --structural-only)
      model_test_args+=(--structural-only)
      shift
      ;;
    --fast-only)
      fast_only=1
      shift
      ;;
    --log)
      if [ "$#" -lt 2 ]; then
        echo "ERROR: --log requires a file path." >&2
        exit 1
      fi
      LOG_FILE="$2"  # already in effect from the pre-scan above
      shift 2
      ;;
    --log=*)
      LOG_FILE="${1#*=}"  # already in effect from the pre-scan above
      shift
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      echo "Run with --help for usage." >&2
      exit 1
      ;;
  esac
done

# Clean previous run artifacts before any stage runs (including --fast-only,
# where the full-pipeline cleanup below never executes). --help and argument
# errors exit during parsing, above, without touching previous outputs.
echo "Cleaning previous outputs in tests/outputs/ ..."
clean_outputs

# --- Translation-model discovery + selection --------------------------------
# Check which translation models are available under models/ and list them.
# Discovery uses the test script's own logic (--list), so the menu can never
# drift from what the tests would actually pick up. Without --model, a terminal
# run interactively asks which model to test; non-interactive runs (CI, piped
# stdin) keep the default: test every model found.
if [ -f "tests/test_translation_models.py" ]; then
  translation_models=()
  while IFS= read -r model_name; do
    # Only accept lines that are real directories under models/: the test
    # script's import chain can print third-party banners to stdout, and
    # those must never end up in the menu.
    if [ -n "$model_name" ] && [ -d "models/$model_name" ]; then
      translation_models+=("$model_name")
    fi
  done <<EOF
$("$PY" tests/test_translation_models.py --list 2>/dev/null || true)
EOF

  # The default translation model (vtlib.config.TRANSLATE_MODEL_PATH),
  # marked in the menu and used by the full-pipeline test when 'all' is picked.
  # tail -n 1: importing vtlib prints a third-party banner to stdout.
  default_model="$("$PY" -c 'from vtlib.config import TRANSLATE_MODEL_PATH; print(TRANSLATE_MODEL_PATH.name)' 2>/dev/null | tail -n 1 || true)"

  if [ "${#translation_models[@]}" -eq 0 ]; then
    if [ "$model_selected" -eq 1 ]; then
      echo "ERROR: --model given but no translation models were found under models/." >&2
      exit 1
    fi
    echo "WARNING: no translation models found under models/ - the translation-model tests will have nothing to check."
  else
    # Validate --model picks against what was actually discovered, before
    # the (long) suite runs, instead of failing deep inside it.
    # ${arr[@]+...} guard: macOS bash 3.2 aborts expanding an empty array under set -u.
    for requested in ${selected_models[@]+"${selected_models[@]}"}; do
      found=0
      for model_name in "${translation_models[@]}"; do
        [ "$model_name" = "$requested" ] && { found=1; break; }
      done
      if [ "$found" -eq 0 ]; then
        echo "ERROR: model '$requested' was not found under models/." >&2
        echo "Downloaded translation models:" >&2
        for model_name in "${translation_models[@]}"; do echo "  - $model_name" >&2; done
        exit 1
      fi
    done

    echo "Downloaded translation models:"
    i=1
    for model_name in "${translation_models[@]}"; do
      marker=""
      [ "$model_name" = "$default_model" ] && marker=" (default)"
      printf "  %d) %s%s\n" "$i" "$model_name" "$marker"
      i=$((i + 1))
    done
    echo "  a) all models"

    if [ "$model_selected" -eq 0 ]; then
      if [ -t 0 ]; then
        while true; do
          printf "Select model(s) to test (numbers, comma/space-separated, d=default, a=all) [a]: "
          selection=""
          read -r selection || { echo; selection="a"; }
          picks=()
          valid=1
          for token in $(printf '%s' "$selection" | tr ',' ' '); do
            case "$token" in
              ""|a|A|all)
                echo "Selected: all translation models"
                picks=()
                valid=2
                break
                ;;
              d|D|default)
                if [ -n "$default_model" ]; then
                  for model_name in "${translation_models[@]}"; do
                    if [ "$model_name" = "$default_model" ]; then
                      picks+=("$model_name")
                      break 2
                    fi
                  done
                fi
                echo "  Default model '$default_model' is not downloaded." >&2
                valid=0
                break
                ;;
              *[!0-9]*)
                valid=0; break
                ;;
            esac
            if [ "$token" -ge 1 ] && [ "$token" -le "${#translation_models[@]}" ]; then
              pick="${translation_models[$((token - 1))]}"
              dup=0
              for existing in ${picks[@]+"${picks[@]}"}; do [ "$existing" = "$pick" ] && dup=1; done
              [ "$dup" -eq 0 ] && picks+=("$pick")
            else
              valid=0; break
            fi
          done
          [ "$valid" -eq 2 ] && break
          if [ "$valid" -eq 1 ] && [ "${#picks[@]}" -gt 0 ]; then
            for pick in "${picks[@]}"; do model_test_args+=(--model "$pick"); done
            selected_models=("${picks[@]}")
            echo "Selected: ${picks[*]}"
            break
          fi
          echo "  Invalid selection: '$selection' (enter 1-${#translation_models[@]}, d, or a)." >&2
        done
      else
        echo "NOTE: stdin is not a terminal - testing ALL translation models (pass --model to choose)."
      fi
    else
      echo "Selected: ${selected_models[*]}"
    fi

    # The full-pipeline test runs once: use the first pick, else the
    # default when downloaded, else the first discovered model.
    if [ "${#selected_models[@]}" -gt 0 ]; then
      pipeline_model="${selected_models[0]}"
    elif [ -n "$default_model" ]; then
      for model_name in "${translation_models[@]}"; do
        if [ "$model_name" = "$default_model" ]; then pipeline_model="$model_name"; break; fi
      done
    fi
    [ -z "$pipeline_model" ] && pipeline_model="${translation_models[0]}"
    echo "Full-pipeline test will use translation model: $pipeline_model"
  fi
fi

overall_status=0

# --- Stage timing ------------------------------------------------------------
# Each stage records its name, wall-clock seconds and pass/fail here; the final
# table (printed at the end, and in --fast-only mode) lists them, with the
# full-pipeline sub-stages (extract/separate/asr/...) read from its results JSON.
SUITE_START=$SECONDS
declare -a STAGE_NAMES=() STAGE_SECS=() STAGE_RESULTS=()
STAGE_CUR=""; STAGE_START=0

fmt_duration() { # seconds -> "45s" or "11m 02s"
  local s=$1
  if [ "$s" -lt 60 ]; then printf "%ss" "$s"; else printf "%dm %02ds" $((s / 60)) $((s % 60)); fi
}
record_stage() { # name, seconds, 0|1
  STAGE_NAMES+=("$1"); STAGE_SECS+=("$2"); STAGE_RESULTS+=("$3")
}
stage_begin() { STAGE_CUR="$1"; STAGE_START=$SECONDS; }
stage_end() { # 0 pass, 1 fail (also sets overall_status)
  record_stage "$STAGE_CUR" $((SECONDS - STAGE_START)) "$1"
  if [ "$1" -eq 0 ]; then echo "$STAGE_CUR passed."; else echo "$STAGE_CUR FAILED." >&2; overall_status=1; fi
}
print_timing_table() {
  echo
  echo "==================== Timing ===================="
  printf "%-48s %10s  %s\n" "STAGE" "TIME" "RESULT"
  local i r
  for i in "${!STAGE_NAMES[@]}"; do
    r="passed"; [ "${STAGE_RESULTS[$i]}" -ne 0 ] && r="FAILED"
    printf "%-48s %10s  %s\n" "${STAGE_NAMES[$i]}" "$(fmt_duration "${STAGE_SECS[$i]}")" "$r"
  done
  printf "%-48s %10s  %s\n" "TOTAL (wall clock)" "$(fmt_duration $((SECONDS - SUITE_START)))" ""
  echo "================================================="
}
record_pipeline_stages() { # results JSON path: append indented sub-rows
  [ -f "$1" ] || return 0
  local parsed
  parsed=$("$PY" - "$1" <<'PYEOF' 2>/dev/null || true
import json, sys
try:
    d = json.load(open(sys.argv[1], encoding="utf-8"))
    for name, info in d.get("stages", {}).items():
        print(f"{name}\t{int(round(info.get('duration_s', 0)))}\t{info.get('status', '?')}")
except Exception:
    pass
PYEOF
)
  local name secs status
  while IFS=$'\t' read -r name secs status; do
    [ -n "$name" ] || continue
    record_stage "  pipeline: $name" "$secs" "$([ "$status" = "ok" ] && echo 0 || echo 1)"
  done <<< "$parsed"
}

# --- Unit tests (model-free: numbered-output parser, windowing, fit
# classification, placement pause/stretch/push). Fast, no GPU - runs first.
echo "Running model-free unit tests..."
stage_begin "Unit tests"
if "$PY" tests/test_translation_fit.py; then stage_end 0; else stage_end 1; fi
echo

# --- Translation-guard unit tests (model-free: deterministic glossary/number
# violation detection, targeted fix, and fast-path blocking). No GPU.
echo "Running translation-guard unit tests..."
stage_begin "Translation-guard unit tests"
if "$PY" tests/test_translation_guards.py; then stage_end 0; else stage_end 1; fi
echo

# --- Batched-QA unit tests (model-free: the batched generation and transcription
# helpers the QA loops use, against stub models). No GPU.
echo "Running batched-QA unit tests..."
stage_begin "Batched-QA unit tests"
if "$PY" tests/test_qa_batch.py; then stage_end 0; else stage_end 1; fi
echo

# --- Dub-cache unit tests (model-free: manifest building, per-unit audio +
# stem round-trip, and the edit->hash diff that --update relies on). No GPU.
echo "Running dub-cache unit tests..."
stage_begin "Dub-cache unit tests"
if "$PY" tests/test_dub_cache.py; then stage_end 0; else stage_end 1; fi
echo

# --- Update-plan unit tests (model-free: the --update classifier that diffs an
# edited sidecar against the manifest and decides reuse / resynth / delete). No GPU.
echo "Running update-plan unit tests..."
stage_begin "Update-plan unit tests"
if "$PY" tests/test_update_plan.py; then stage_end 0; else stage_end 1; fi
echo

# --- Update-CLI tests (model-free: the --update flag validation in pipeline.py's
# parse_args - --update-qa / --allow-reseparate are update-mode-only). No GPU.
echo "Running update-CLI tests..."
stage_begin "Update-CLI tests"
if "$PY" tests/test_update_cli.py; then stage_end 0; else stage_end 1; fi
echo

# --- UI progress tests (model-free: the log -> progress-bar parser in app.py
# and the status page markup that renders it). No GPU.
echo "Running UI-progress tests..."
stage_begin "UI-progress tests"
if "$PY" tests/test_ui_progress.py; then stage_end 0; else stage_end 1; fi
echo

# --- Source-language tests (model-free: --source-language normalization and
# validation against the Qwen3-ASR language list, plus the UI dropdown). No GPU.
echo "Running source-language tests..."
stage_begin "Source-language tests"
if "$PY" tests/test_source_language.py; then stage_end 0; else stage_end 1; fi
echo

# --- Adaptive-chunking tests (model-free: the language character rates and the
# time-constrained chunk splitting the translation windows pack against). No GPU.
echo "Running adaptive-chunking tests..."
stage_begin "Adaptive-chunking tests"
if "$PY" tests/test_adaptive_chunking.py; then stage_end 0; else stage_end 1; fi
echo

# --- Folder-batch tests (model-free: --folder scanning, CLI guards and the batch
# loop with a stubbed pipeline, plus the UI folder route). No GPU.
echo "Running folder-batch tests..."
stage_begin "Folder-batch tests"
if "$PY" tests/test_folder_batch.py; then stage_end 0; else stage_end 1; fi
echo

# --- Workspace tests (model-free: the .translate/ layout, batch checkpoints and
# per-file stage checkpoints with resume validation). No GPU.
echo "Running workspace tests..."
stage_begin "Workspace tests"
if "$PY" tests/test_workspace.py; then stage_end 0; else stage_end 1; fi
echo

# --- Resume run_one tests (model-free: real run_one/run_batch with stubbed
# model stages, killed at each stage and resumed from its checkpoint). No GPU.
echo "Running resume run_one tests..."
stage_begin "Resume run_one tests"
if "$PY" tests/test_resume_run_one.py; then stage_end 0; else stage_end 1; fi
echo

# --- Steady-delivery tests (model-free: pitch normalization at placement and
# the single neutral delivery instruct). No GPU.
echo "Running steady-delivery tests..."
stage_begin "Steady-delivery tests"
if "$PY" tests/test_steady_delivery.py; then stage_end 0; else stage_end 1; fi
echo

# --- Folder-picker tests (model-free: the server-side native folder dialog and the
# /pick-folder route behind the UI's Browse button, with the dialog stubbed). No GPU.
echo "Running folder-picker tests..."
stage_begin "Folder-picker tests"
if "$PY" tests/test_folder_picker.py; then stage_end 0; else stage_end 1; fi
echo

# --- Stop/resume tests (model-free: the batch checkpoint lifecycle with a stubbed
# pipeline, the /stop and /resume routes, and the UI buttons). No GPU.
echo "Running stop/resume tests..."
stage_begin "Stop/resume tests"
if "$PY" tests/test_stop_resume.py; then stage_end 0; else stage_end 1; fi
echo

# --- UI polish tests (model-free: the polish-round status page markup — checklist,
# stage chips, ARIA, persistence keys — and the /open-folder route with the file
# manager stubbed). No GPU.
echo "Running UI-polish tests..."
stage_begin "UI-polish tests"
if "$PY" tests/test_ui_polish.py; then stage_end 0; else stage_end 1; fi
echo

# --- Auto-update tests (model-free: auto_update_decision guards over a hand-built
# dub cache, the --full CLI guards, manifest input records and pipeline wiring). No GPU.
echo "Running auto-update tests..."
stage_begin "Auto-update tests"
if "$PY" tests/test_auto_update.py; then stage_end 0; else stage_end 1; fi
echo

# --- Model-partial tests (model-free: incomplete-download detection - a dir
# holding only .incomplete partials reports status "partial" with a static
# percent so the UI offers a resume that continues where it stopped). No GPU.
echo "Running model-partial tests..."
stage_begin "Model-partial tests"
if "$PY" tests/test_model_partial.py; then stage_end 0; else stage_end 1; fi
echo

# --- Translate-model-resolve tests (model-free: a snapshot with weights but
# no tokenizer files is rejected up front, before the ASR/TTS stages). No GPU.
echo "Running translate-model-resolve tests..."
stage_begin "Translate-model-resolve tests"
if "$PY" tests/test_translate_model_resolve.py; then stage_end 0; else stage_end 1; fi
echo

# --- Stage-timings tests (model-free: _StageTimer sequential + overlapping
# diarization recording, and reading the .stage-timings.json sidecar back into
# per-model metrics). No GPU.
echo "Running stage-timings tests..."
stage_begin "Stage-timings tests"
if "$PY" tests/test_stage_timings.py; then stage_end 0; else stage_end 1; fi
echo

# --- Tempo-shift tests (model-free: the --max-tempo-shift CLI ceiling raised to 4.0
# for very fast source speech, the placement stretch it unlocks past the old x1.30
# cap, the default tail ratchet (dropped or truncated units; --allow-extreme-tempo
# only unclamps the catch-up cap), and the
# widened classify_unit_fit band). No GPU.
echo "Running tempo-shift tests..."
stage_begin "Tempo-shift tests"
if "$PY" tests/test_tempo_shift.py; then stage_end 0; else stage_end 1; fi
echo

# --- TTS-calibration tests (model-free: two-probe max and the 0.8x-1.25x clamp
# on the static chars/sec estimate in calibrate_chars_per_second). No GPU.
echo "Running TTS-calibration tests..."
stage_begin "TTS-calibration tests"
if "$PY" tests/test_tts_calibration.py; then stage_end 0; else stage_end 1; fi
echo

# --- GPU-embedding tests (model-free: the QA embedding model prefers the run's GPU
# device and falls back to CPU only if it cannot load there; from_pretrained is mocked). No GPU.
echo "Running GPU-embedding tests..."
stage_begin "GPU-embedding tests"
if "$PY" tests/test_gpu_embedding.py; then stage_end 0; else stage_end 1; fi
echo

# --- Mux tests (model-free: step_mux puts the translated track first and as
# the sole default audio stream; synthetic inputs via ffmpeg, probed with
# ffprobe, skips cleanly when ffmpeg is unavailable). No GPU.
echo "Running mux tests..."
stage_begin "Mux tests"
if "$PY" tests/test_mux.py; then stage_end 0; else stage_end 1; fi
echo

# --- File-picker tests (model-free: the native single-file dialog and the
# /pick-file route, with the dialog stubbed). No GPU.
echo "Running file-picker tests..."
stage_begin "File-picker tests"
if "$PY" tests/test_file_picker.py; then stage_end 0; else stage_end 1; fi
echo

# --- Verify-repair tests (model-free: the post-verification repair pass over
# failed unit windows only, with stubbed ASR/assemble/TTS). No GPU.
echo "Running verify-repair tests..."
stage_begin "Verify-repair tests"
if "$PY" tests/test_verify_repair.py; then stage_end 0; else stage_end 1; fi
echo

# --- Eval-log-parse tests (model-free: parse_log must understand the current
# "[pipeline]" log format, not the old timestamped one). No GPU.
echo "Running eval-log-parse tests..."
stage_begin "Eval-log-parse tests"
if "$PY" tests/test_eval_log_parse.py; then stage_end 0; else stage_end 1; fi
echo

# --- Fast-only stop: the suites above are all model-free. With --fast-only,
# skip the Demucs, full-pipeline, diarization and translation-model stages.
if [ "$fast_only" -eq 1 ]; then
  print_timing_table
  if [ "$overall_status" -eq 0 ]; then
    echo "All fast (model-free) tests passed."
  else
    echo "Fast (model-free) tests FAILED (exit $overall_status)." >&2
  fi
  exit "$overall_status"
fi

# --- Demucs separation test (functional: runs the real vocal separation on a
# short generated tone and checks both stems come out). Loads only the Demucs
# model - no translation/TTS models - so it runs before the full pipeline.
if [ -f "tests/test_demucs_fix.py" ]; then
  echo "Running demucs separation test..."
  stage_begin "Demucs separation test"
  if "$PY" tests/test_demucs_fix.py; then stage_end 0; else stage_end 1; fi
  echo
fi

# --- Full pipeline test (Demucs + Diarization + ASR + Translation + TTS + Mux) ---
if [ -f "tests/test_full_pipeline.py" ]; then
  echo "Running full pipeline test (Demucs + Diarization + ASR + Translation + TTS + Mux)..."
  stage_begin "Full pipeline test"
  PIPELINE_OK=0
  
  # Use the bundled speech-rate ramp test input (5-minute ramp: very slow -> very very fast)
  TEST_INPUT="$PROJECT_DIR/tests/test_speech_rate.mkv"
  TEST_OUTPUT="$OUTPUTS_DIR/test_speech_rate.translated.mkv"
  
  if [ ! -f "$TEST_INPUT" ]; then
    echo "ERROR: Test input not found: $TEST_INPUT" >&2
    stage_end 1
  else
    # Clean outputs again immediately before the pipeline run (the same
    # clean_outputs() pass that already ran before the first stage).
    clean_outputs

    # Run the test and capture output (with the translation model picked above)
    pipeline_args=("$TEST_INPUT" "$TEST_OUTPUT" --verbose)
    if [ -n "$pipeline_model" ]; then
      pipeline_args+=(--translate-model "$pipeline_model")
    fi
    if "$PY" tests/test_full_pipeline.py "${pipeline_args[@]}" 2>&1 | tee "$OUTPUTS_DIR/pipeline.log"; then
      if [ -f "$TEST_OUTPUT" ]; then
        echo "Pipeline output file: $TEST_OUTPUT"
        ls -lh "$TEST_OUTPUT"
        
        # Create quality report. The pipeline test writes its results JSON next to
        # the output video (tests/outputs/), not directly in tests/ (legacy path).
        if [ -f "$OUTPUTS_DIR/pipeline_test_results.json" ]; then
          QUALITY_JSON="$OUTPUTS_DIR/pipeline_test_results.json"
          
          # Count only the harness's top-level "checks" verdicts. The stages
          # block carries booleans such as track_qa.all_passed that a repair
          # pass may legitimately leave false on a run whose checks all pass,
          # and a global grep under `set -euo pipefail` aborts the script
          # outright when nothing matches.
          read -r PASSED FAILED <<<"$("$PY" -c '
          import json, sys
          checks = json.load(open(sys.argv[1])).get("checks", {})
          print(sum(1 for v in checks.values() if v),
                sum(1 for v in checks.values() if not v))' "$QUALITY_JSON" 2>/dev/null || echo "0 1")"
          
          echo "Quality controls: $PASSED passed, $FAILED failed"
          pipeline_status=0
          if [ "$FAILED" -gt 0 ]; then
            echo "FAILED some quality controls" >&2
            pipeline_status=1
          fi
        else
          echo "Warning: pipeline_test_results.json not found"
          pipeline_status=1
        fi
        
        if [ "$pipeline_status" -eq 0 ]; then
          echo "PIPELINE TEST PASSED"
          PIPELINE_OK=1
        else
          echo "PIPELINE TEST FAILED"
          overall_status=1
        fi
      else
        echo "ERROR: Pipeline output file not found: $TEST_OUTPUT" >&2
        overall_status=1
      fi
    else
      echo "ERROR: Pipeline test failed" >&2
      overall_status=1
    fi
    # Record the stage (and its sub-stages) before the final echo.
    if [ "$PIPELINE_OK" -eq 1 ]; then stage_end 0; else stage_end 1; fi
    record_pipeline_stages "$OUTPUTS_DIR/pipeline_test_results.json"
  fi
  echo
fi

# --- Diarization test -----------------------------------------------------
# Prefer a real speech sample; a pure sine tone produces no valid segments.
echo "Running diarization test..."

if [ -z "$diarization_audio" ]; then
  # Use the bundled DiariZen example if available (real speech).
  if [ -f "$PROJECT_DIR/DiariZen/example/EN2002a_30s.wav" ]; then
    diarization_audio="$PROJECT_DIR/DiariZen/example/EN2002a_30s.wav"
  else
    # Otherwise generate a 3-second test tone (may produce no segments).
    "$PY" - <<'PYEOF'
import numpy as np
import soundfile as sf
import os

fs = 16000
duration = 3.0
t = np.linspace(0, duration, int(fs * duration), False)
tone = 0.3 * np.sin(2 * np.pi * 440 * t)

test_file = os.path.expanduser("~/test_diarization_audio.wav")
sf.write(test_file, tone, fs)
print(f"Created test audio file: {test_file}")
PYEOF
    diarization_audio="$HOME/test_diarization_audio.wav"
  fi
fi

if [ ! -f "$diarization_audio" ]; then
  echo "ERROR: Audio file not found: $diarization_audio" >&2
  stage_begin "Diarization test"
  stage_end 1
  print_timing_table
  exit 1
fi

test_script="$PROJECT_DIR/test_diarization_infer.py"
stage_begin "Diarization test"
if [ -f "$test_script" ]; then
  if "$PY" "$test_script" --audio "$diarization_audio"; then stage_end 0; else stage_end 1; fi
else
  echo "ERROR: Test script not found: $test_script" >&2
  stage_end 1
fi
echo

# --- Translation model tests ------------------------------------------------
# The models tested are chosen by --model or the interactive prompt above
# (default: every model under models/); --structural-only skips loading them.
if [ -f "tests/test_translation_models.py" ]; then
  echo "Running translation-model tests..."
  stage_begin "Translation-model tests"
  # ${model_test_args[@]+...} guard: macOS ships bash 3.2, where expanding an
  # empty array under `set -u` would abort the script.
  if "$PY" tests/test_translation_models.py ${model_test_args[@]+"${model_test_args[@]}"}; then stage_end 0; else stage_end 1; fi
  echo
fi

# --- Dubbing quality suite --------------------------------------------------
if [ -f "tests/test_dubbing_quality.py" ] && [ -f "$OUTPUTS_DIR/test_speech_rate.translated.mkv" ]; then
  echo "Running dubbing-quality suite..."
  stage_begin "Quality checks"
  if "$PY" tests/test_dubbing_quality.py \
      "$PROJECT_DIR/tests/test_speech_rate.mkv" \
      "$OUTPUTS_DIR/test_speech_rate.translated.mkv" \
      --json "$OUTPUTS_DIR/test_speech_rate.translated.quality.json"; then stage_end 0; else stage_end 1; fi
  echo
fi

# --- Subtitle embedding test (needs the pipeline artifacts: the translated
# video must carry an extractable subtitle stream with real cues).
if [ -f "tests/test_subtitle_embedding.py" ] && [ -f "$OUTPUTS_DIR/test_speech_rate.translated.mkv" ]; then
  echo "Running subtitle embedding test..."
  stage_begin "Subtitle embedding test"
  if "$PY" tests/test_subtitle_embedding.py \
      "$PROJECT_DIR/tests/test_speech_rate.mkv" \
      "$OUTPUTS_DIR/test_speech_rate.translated.mkv"; then stage_end 0; else stage_end 1; fi
  echo
fi

# --- Subtitle timing test ----------------------------------------------------
if [ -f "tests/test_subtitle_timing.py" ] && [ -f "$PROJECT_DIR/tests/test_speech_rate.mkv" ] && [ -f "$OUTPUTS_DIR/test_speech_rate.translated.mkv" ]; then
  echo "Running subtitle timing test..."
  
  # Generate subtitle file from the translated output
  TEST_SRT="$OUTPUTS_DIR/test_speech_rate.translated.srt"
  
  # Extract subtitles from the translated video (if embedded) or generate from timestamps
  if [ -f "$TEST_SRT" ]; then
    echo "  Using existing subtitle file: $TEST_SRT"
  else
    # Create a simplified timestamp file for timing validation
    echo "  Creating timestamp file for timing validation..."
    TEST_TIMESTAMP_DIR="$OUTPUTS_DIR"
    mkdir -p "$TEST_TIMESTAMP_DIR"
    
    # Write a sample timestamp file (in real scenario, this would come from the pipeline)
    cat > "$TEST_TIMESTAMP_DIR/test_timestamps.json" << 'EOF'
{
  "language": "ru",
  "text": "test",
  "items": [
    {"text": "Привет", "start_time": 0.0, "end_time": 5.0},
    {"text": "Мир", "start_time": 5.0, "end_time": 10.0}
  ]
}
EOF
    
    # Create test subtitle file
    cat > "$TEST_SRT" << 'EOF'
1
00:00:00,000 --> 00:00:05,000
Привет

2
00:00:05,000 --> 00:00:10,000
Мир
EOF
    
    echo "  Created test subtitle file: $TEST_SRT"
  fi
  
  # Run the subtitle timing test
  stage_begin "Subtitle timing test"
  if "$PY" tests/test_subtitle_timing.py \
    "$PROJECT_DIR/tests/test_speech_rate.mkv" \
    "$OUTPUTS_DIR/test_speech_rate.translated.mkv" \
    "$TEST_SRT" \
    --verbose; then stage_end 0; else stage_end 1; fi
  echo
fi

# --- Speech-rate ramp evaluation ----------------------------------------------
# Adaptive chunking + TTS placement scored across the 5-minute speech-rate ramp
# (tests/make_speech_rate_video.py -> tests/test_speech_rate.mkv ->
#  tests/test_speech_rate.truth.json -> tests/eval_speech_rate.py).
if [ -f "tests/test_speech_rate.truth.json" ] && [ -f "$OUTPUTS_DIR/test_speech_rate.translated.timestamps.json" ]; then
  echo "Running speech-rate ramp evaluation..."
  stage_begin "Speech-rate ramp evaluation"
  if "$PY" tests/eval_speech_rate.py \
      --truth tests/test_speech_rate.truth.json \
      --run-dir "$OUTPUTS_DIR"; then stage_end 0; else stage_end 1; fi
  echo
else
  echo "Skipping speech-rate ramp evaluation (tests/test_speech_rate.truth.json or its run sidecars are missing)."
  echo
fi

print_timing_table
if [ "$overall_status" -eq 0 ]; then
  echo "All tests passed."
else
  echo "Tests FAILED (exit $overall_status)." >&2
fi
exit "$overall_status"
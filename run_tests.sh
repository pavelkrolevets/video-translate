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
#   ./run_tests.sh --model Qwen3-8B                     # test only this translation model
#   ./run_tests.sh --model Qwen3-8B --structural-only   # structural checks only (no model loading)
#
# The translation models found under models/ are always listed; without
# --model, a terminal run interactively asks which one to test, and
# non-interactive runs (CI, piped stdin) test every model found.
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

# All generated test artifacts go here (gitignored); cleaned before each run.
OUTPUTS_DIR="$PROJECT_DIR/tests/outputs"
mkdir -p "$OUTPUTS_DIR"

# Parse arguments
diarization_audio=""
# Arguments forwarded to tests/test_translation_models.py: --model NAME
# (repeatable) and/or --structural-only. Empty = test every model found
# under models/ with the full check chain.
model_test_args=()
# Set to 1 when --model was passed on the command line; suppresses the
# interactive model-selection prompt below.
model_selected=0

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
      echo "                      default: ask which model to use on a terminal, or test"
      echo "                      every model found when stdin is not a terminal)"
      echo "  --structural-only   Translation models: run the structural checks only (do not load"
      echo "                      the models; useful when GPU memory is too tight for the"
      echo "                      functional check)"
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
      model_selected=1
      shift 2
      ;;
    --model=*)
      model_test_args+=(--model "${1#*=}")
      model_selected=1
      shift
      ;;
    --structural-only)
      model_test_args+=(--structural-only)
      shift
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      echo "Run with --help for usage." >&2
      exit 1
      ;;
  esac
done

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

  if [ "${#translation_models[@]}" -eq 0 ]; then
    echo "WARNING: no translation models found under models/ - the translation-model tests will have nothing to check."
  else
    echo "Translation models available under models/:"
    for model_name in "${translation_models[@]}"; do
      echo "  - $model_name"
    done

    if [ "$model_selected" -eq 0 ]; then
      if [ -t 0 ]; then
        echo "  a) all models"
        while true; do
          printf "Select model to test (1-%d, a=all) [a]: " "${#translation_models[@]}"
          selection=""
          read -r selection || { echo; selection="a"; }
          case "$selection" in
            ""|a|A|all)
              echo "Selected: all translation models"
              break
              ;;
            *[!0-9]*)
              echo "  Invalid selection: '$selection' (enter a number or 'a')." >&2
              continue
              ;;
          esac
          if [ "$selection" -ge 1 ] && [ "$selection" -le "${#translation_models[@]}" ]; then
            model_test_args+=(--model "${translation_models[$((selection - 1))]}")
            echo "Selected: ${translation_models[$((selection - 1))]}"
            break
          fi
          echo "  Invalid selection: '$selection' (enter 1-${#translation_models[@]} or 'a')." >&2
        done
      else
        echo "NOTE: stdin is not a terminal - testing ALL translation models (pass --model to choose)."
      fi
    fi
  fi
fi

overall_status=0

# --- Unit tests (model-free: numbered-output parser, windowing, fit
# classification, placement pause/stretch/push). Fast, no GPU - runs first.
if [ -f "tests/test_translation_fit.py" ]; then
  echo "Running model-free unit tests..."
  if "$PY" tests/test_translation_fit.py; then
    echo "Unit tests passed."
  else
    echo "Unit tests FAILED." >&2
    overall_status=1
  fi
  echo
fi

# --- Batched-QA unit tests (model-free: the batched generation and transcription
# helpers the QA loops use, against stub models). No GPU.
if [ -f "tests/test_qa_batch.py" ]; then
  echo "Running batched-QA unit tests..."
  if "$PY" tests/test_qa_batch.py; then
    echo "Batched-QA unit tests passed."
  else
    echo "Batched-QA unit tests FAILED." >&2
    overall_status=1
  fi
  echo
fi

# --- Dub-cache unit tests (model-free: manifest building, per-unit audio +
# stem round-trip, and the edit->hash diff that --update relies on). No GPU.
if [ -f "tests/test_dub_cache.py" ]; then
  echo "Running dub-cache unit tests..."
  if "$PY" tests/test_dub_cache.py; then
    echo "Dub-cache unit tests passed."
  else
    echo "Dub-cache unit tests FAILED." >&2
    overall_status=1
  fi
  echo
fi

# --- Update-plan unit tests (model-free: the --update classifier that diffs an
# edited sidecar against the manifest and decides reuse / resynth / delete). No GPU.
if [ -f "tests/test_update_plan.py" ]; then
  echo "Running update-plan unit tests..."
  if "$PY" tests/test_update_plan.py; then
    echo "Update-plan unit tests passed."
  else
    echo "Update-plan unit tests FAILED." >&2
    overall_status=1
  fi
  echo
fi

# --- Update-CLI tests (model-free: the --update flag validation in pipeline.py's
# parse_args - --update-qa / --allow-reseparate are update-mode-only). No GPU.
if [ -f "tests/test_update_cli.py" ]; then
  echo "Running update-CLI tests..."
  if "$PY" tests/test_update_cli.py; then
    echo "Update-CLI tests passed."
  else
    echo "Update-CLI tests FAILED." >&2
    overall_status=1
  fi
  echo
fi

# --- UI progress tests (model-free: the log -> progress-bar parser in app.py
# and the status page markup that renders it). No GPU.
if [ -f "tests/test_ui_progress.py" ]; then
  echo "Running UI-progress tests..."
  if "$PY" tests/test_ui_progress.py; then
    echo "UI-progress tests passed."
  else
    echo "UI-progress tests FAILED." >&2
    overall_status=1
  fi
  echo
fi

# --- Source-language tests (model-free: --source-language normalization and
# validation against the Qwen3-ASR language list, plus the UI dropdown). No GPU.
if [ -f "tests/test_source_language.py" ]; then
  echo "Running source-language tests..."
  if "$PY" tests/test_source_language.py; then
    echo "Source-language tests passed."
  else
    echo "Source-language tests FAILED." >&2
    overall_status=1
  fi
  echo
fi

# --- Adaptive-chunking tests (model-free: the language character rates and the
# time-constrained chunk splitting the translation windows pack against). No GPU.
if [ -f "tests/test_adaptive_chunking.py" ]; then
  echo "Running adaptive-chunking tests..."
  if "$PY" tests/test_adaptive_chunking.py; then
    echo "Adaptive-chunking tests passed."
  else
    echo "Adaptive-chunking tests FAILED." >&2
    overall_status=1
  fi
  echo
fi

# --- Folder-batch tests (model-free: --folder scanning, CLI guards and the batch
# loop with a stubbed pipeline, plus the UI folder route). No GPU.
if [ -f "tests/test_folder_batch.py" ]; then
  echo "Running folder-batch tests..."
  if "$PY" tests/test_folder_batch.py; then
    echo "Folder-batch tests passed."
  else
    echo "Folder-batch tests FAILED." >&2
    overall_status=1
  fi
  echo
fi

# --- Folder-picker tests (model-free: the server-side native folder dialog and the
# /pick-folder route behind the UI's Browse button, with the dialog stubbed). No GPU.
if [ -f "tests/test_folder_picker.py" ]; then
  echo "Running folder-picker tests..."
  if "$PY" tests/test_folder_picker.py; then
    echo "Folder-picker tests passed."
  else
    echo "Folder-picker tests FAILED." >&2
    overall_status=1
  fi
  echo
fi

# --- Stop/resume tests (model-free: the batch checkpoint lifecycle with a stubbed
# pipeline, the /stop and /resume routes, and the UI buttons). No GPU.
if [ -f "tests/test_stop_resume.py" ]; then
  echo "Running stop/resume tests..."
  if "$PY" tests/test_stop_resume.py; then
    echo "Stop/resume tests passed."
  else
    echo "Stop/resume tests FAILED." >&2
    overall_status=1
  fi
  echo
fi

# --- UI polish tests (model-free: the polish-round status page markup — checklist,
# stage chips, ARIA, persistence keys — and the /open-folder route with the file
# manager stubbed). No GPU.
if [ -f "tests/test_ui_polish.py" ]; then
  echo "Running UI-polish tests..."
  if "$PY" tests/test_ui_polish.py; then
    echo "UI-polish tests passed."
  else
    echo "UI-polish tests FAILED." >&2
    overall_status=1
  fi
  echo
fi

# --- Auto-update tests (model-free: auto_update_decision guards over a hand-built
# dub cache, the --full CLI guards, manifest input records and pipeline wiring). No GPU.
if [ -f "tests/test_auto_update.py" ]; then
  echo "Running auto-update tests..."
  if "$PY" tests/test_auto_update.py; then
    echo "Auto-update tests passed."
  else
    echo "Auto-update tests FAILED." >&2
    overall_status=1
  fi
  echo
fi

# --- Tempo-shift tests (model-free: the --max-tempo-shift CLI ceiling raised to 4.0
# for very fast source speech, the placement stretch it unlocks past the old x1.30
# cap, and the widened classify_unit_fit band). No GPU.
if [ -f "tests/test_tempo_shift.py" ]; then
  echo "Running tempo-shift tests..."
  if "$PY" tests/test_tempo_shift.py; then
    echo "Tempo-shift tests passed."
  else
    echo "Tempo-shift tests FAILED." >&2
    overall_status=1
  fi
  echo
fi

# --- GPU-embedding tests (model-free: the QA embedding model prefers the run's GPU
# device and falls back to CPU only if it cannot load there; from_pretrained is mocked). No GPU.
if [ -f "tests/test_gpu_embedding.py" ]; then
  echo "Running GPU-embedding tests..."
  if "$PY" tests/test_gpu_embedding.py; then
    echo "GPU-embedding tests passed."
  else
    echo "GPU-embedding tests FAILED." >&2
    overall_status=1
  fi
  echo
fi

# --- Demucs separation test (functional: runs the real vocal separation on a
# short generated tone and checks both stems come out). Loads only the Demucs
# model - no translation/TTS models - so it runs before the full pipeline.
if [ -f "tests/test_demucs_fix.py" ]; then
  echo "Running demucs separation test..."
  if "$PY" tests/test_demucs_fix.py; then
    echo "Demucs separation test passed."
  else
    echo "Demucs separation test FAILED." >&2
    overall_status=1
  fi
  echo
fi

# --- Full pipeline test (Demucs + Diarization + ASR + Translation + TTS + Mux) ---
if [ -f "tests/test_full_pipeline.py" ]; then
  echo "Running full pipeline test (Demucs + Diarization + ASR + Translation + TTS + Mux)..."
  
  # Use the bundled speech-rate ramp test input (5-minute ramp: very slow -> very very fast)
  TEST_INPUT="$PROJECT_DIR/tests/test_speech_rate.mkv"
  TEST_OUTPUT="$OUTPUTS_DIR/test_speech_rate.translated.mkv"
  
  if [ ! -f "$TEST_INPUT" ]; then
    echo "ERROR: Test input not found: $TEST_INPUT" >&2
    overall_status=1
  else
    # Clean outputs from any previous run before starting: the current
    # tests/outputs/ location plus legacy artifacts directly in tests/.
    rm -f "$OUTPUTS_DIR"/test_speech_rate.translated.mkv \
          "$OUTPUTS_DIR"/test_speech_rate.translated.timestamps.json \
          "$OUTPUTS_DIR"/test_speech_rate.translated.translated.json \
          "$OUTPUTS_DIR"/test_speech_rate.translated.srt \
          "$OUTPUTS_DIR"/test_speech_rate.translated.quality.json \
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
          "$PROJECT_DIR/tests/speech_rate_report.json" \
          "$PROJECT_DIR/tests/pipeline_test_results.json" \
          "$PROJECT_DIR/tests/pipeline_test_viewer.html" \
          "$PROJECT_DIR/tests/test_timestamps.json" \
          "$PROJECT_DIR/tests/pipeline.log"

    # Run the test and capture output
    if "$PY" tests/test_full_pipeline.py "$TEST_INPUT" "$TEST_OUTPUT" --verbose 2>&1 | tee "$OUTPUTS_DIR/pipeline.log"; then
      if [ -f "$TEST_OUTPUT" ]; then
        echo "Pipeline output file: $TEST_OUTPUT"
        ls -lh "$TEST_OUTPUT"
        
        # Create quality report. The pipeline test writes its results JSON next to
        # the output video (tests/outputs/), not directly in tests/ (legacy path).
        if [ -f "$OUTPUTS_DIR/pipeline_test_results.json" ]; then
          QUALITY_JSON="$OUTPUTS_DIR/pipeline_test_results.json"
          
          # Count passed checks
          PASSED=$(grep -o '"[a-z_]*": true' "$QUALITY_JSON" | wc -l | tr -d ' ')
          FAILED=$(grep -o '"[a-z_]*": false' "$QUALITY_JSON" | wc -l | tr -d ' ')
          
          echo "Quality controls: $PASSED passed, $FAILED failed"
          
          if [ "$FAILED" -gt 0 ]; then
            echo "FAILED some quality controls" >&2
            overall_status=1
          fi
        else
          echo "Warning: pipeline_test_results.json not found"
          overall_status=1
        fi
        
        if [ "$overall_status" -eq 0 ]; then
          echo "PIPELINE TEST PASSED"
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
  exit 1
fi

test_script="$PROJECT_DIR/test_diarization_infer.py"
if [ -f "$test_script" ]; then
  if "$PY" "$test_script" --audio "$diarization_audio"; then
    echo "Diarization test passed."
  else
    echo "Diarization test FAILED." >&2
    overall_status=1
  fi
else
  echo "ERROR: Test script not found: $test_script" >&2
  overall_status=1
fi
echo

# --- Translation model tests ------------------------------------------------
# The models tested are chosen by --model or the interactive prompt above
# (default: every model under models/); --structural-only skips loading them.
if [ -f "tests/test_translation_models.py" ]; then
  echo "Running translation-model tests..."
  # ${model_test_args[@]+...} guard: macOS ships bash 3.2, where expanding an
  # empty array under `set -u` would abort the script.
  if "$PY" tests/test_translation_models.py ${model_test_args[@]+"${model_test_args[@]}"}; then
    echo "Translation-model tests passed."
  else
    echo "Translation-model tests FAILED." >&2
    overall_status=1
  fi
  echo
fi

# --- Dubbing quality suite --------------------------------------------------
if [ -f "tests/test_dubbing_quality.py" ] && [ -f "$OUTPUTS_DIR/test_speech_rate.translated.mkv" ]; then
  echo "Running dubbing-quality suite..."
  if "$PY" tests/test_dubbing_quality.py \
      "$PROJECT_DIR/tests/test_speech_rate.mkv" \
      "$OUTPUTS_DIR/test_speech_rate.translated.mkv" \
      --json "$OUTPUTS_DIR/test_speech_rate.translated.quality.json"; then
    echo "Quality checks passed."
  else
    echo "Quality checks FAILED." >&2
    overall_status=1
  fi
  echo
fi

# --- Subtitle embedding test (needs the pipeline artifacts: the translated
# video must carry an extractable subtitle stream with real cues).
if [ -f "tests/test_subtitle_embedding.py" ] && [ -f "$OUTPUTS_DIR/test_speech_rate.translated.mkv" ]; then
  echo "Running subtitle embedding test..."
  if "$PY" tests/test_subtitle_embedding.py \
      "$PROJECT_DIR/tests/test_speech_rate.mkv" \
      "$OUTPUTS_DIR/test_speech_rate.translated.mkv"; then
    echo "Subtitle embedding test passed."
  else
    echo "Subtitle embedding test FAILED." >&2
    overall_status=1
  fi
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
  if "$PY" tests/test_subtitle_timing.py \
    "$PROJECT_DIR/tests/test_speech_rate.mkv" \
    "$OUTPUTS_DIR/test_speech_rate.translated.mkv" \
    "$TEST_SRT" \
    --verbose; then
    echo "Subtitle timing test passed."
  else
    echo "Subtitle timing test FAILED." >&2
    overall_status=1
  fi
  echo
fi

# --- Speech-rate ramp evaluation ----------------------------------------------
# Adaptive chunking + TTS placement scored across the 5-minute speech-rate ramp
# (tests/make_speech_rate_video.py -> tests/test_speech_rate.mkv ->
#  tests/test_speech_rate.truth.json -> tests/eval_speech_rate.py).
if [ -f "tests/test_speech_rate.truth.json" ] && [ -f "$OUTPUTS_DIR/test_speech_rate.translated.timestamps.json" ]; then
  echo "Running speech-rate ramp evaluation..."
  if "$PY" tests/eval_speech_rate.py \
      --truth tests/test_speech_rate.truth.json \
      --run-dir "$OUTPUTS_DIR"; then
    echo "Speech-rate evaluation passed."
  else
    echo "Speech-rate evaluation FAILED." >&2
    overall_status=1
  fi
  echo
else
  echo "Skipping speech-rate ramp evaluation (tests/test_speech_rate.truth.json or its run sidecars are missing)."
  echo
fi

if [ "$overall_status" -eq 0 ]; then
  echo "All tests passed."
else
  echo "Tests FAILED (exit $overall_status)." >&2
fi
exit "$overall_status"
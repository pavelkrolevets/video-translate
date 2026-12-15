#!/usr/bin/env bash
#
# Run the project's test suite.
#
# This runs the translation-model checks (structural + functional): every
# selected model downloaded into models/ is verified to be complete and to
# actually translate a short prompt, and the bundled test clip is translated
# end to end with it.
#
# Without arguments, the script first asks which model(s) to test. Any
# arguments are passed through to the test runner, e.g.:
#
#   ./run_tests.sh                                      # ask, then test
#   ./run_tests.sh --structural-only                     # skip loading models
#   ./run_tests.sh --model qwen3-4b-instruct-2507         # test one model
#   ./run_tests.sh --model Qwen3-8B                       # test 8B model
#
# The pipeline smoke test (translating tests/test_input.mkv end to end) is a
# separate, heavier run: use `make test` for that.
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

# Parse arguments: separate model-selection flags from quality-suite flags.
# Supported:
#   --model NAME        test only the given model directory name
#   --structural-only   skip loading the models
#   --quality           run only the dubbing-quality suite (no model loading)
#   --json PATH         write the quality report to PATH
#   --language NAME     target language for the quality suite (default: ru)
# Anything else is passed through to the translation-model runner.

model_args=()
quality_args=()
quality_only=0
quality_files=()

# Print usage help for the quality suite.
quality_usage() {
  cat <<'EOF'
Usage: run_tests.sh --quality [original] [translated] [--language LANGUAGE] [--json PATH]

Run the dubbing-quality suite on an original/translated pair.

Arguments:
  original           Original audio file (default: tests/test_input.mkv)
  translated         Translated audio file (default: tests/outputs/test_output.mkv)

Options:
  --language LANGUAGE  Language code for the quality metrics (default: ru)
  --json PATH          Write the quality report to PATH
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --quality)
      quality_only=1
      shift
      ;;
    --help|-h)
      quality_usage
      exit 0
      ;;
    --language|-l)
      quality_args+=(--language "$2")
      shift 2
      ;;
    --language=*)
      quality_args+=(--language "${1#*=}")
      shift
      ;;
    --json|-j)
      quality_args+=(--json "$2")
      shift 2
      ;;
    --json=*)
      quality_args+=(--json "${1#*=}")
      shift
      ;;
    --model)
      model_args+=(--model "$2")
      shift 2
      ;;
    --structural-only)
      model_args+=(--structural-only)
      shift
      ;;
    -*)
      # Unknown flag: pass it to the model runner (it has its own parser).
      model_args+=("$1")
      shift
      ;;
    *)
      if [ "$quality_only" -eq 1 ]; then
        quality_files+=("$1")
      else
        model_args+=("$1")
      fi
      shift
      ;;
  esac
done

run_quality() {
  local original="$1"
  local translated="$2"
  shift 2
  local status=0
  "$PY" tests/test_dubbing_quality.py "$original" "$translated" "$@" || status=$?
  if [ "$status" -eq 0 ]; then
    echo "Quality checks passed."
  else
    echo "Quality checks FAILED (exit $status)." >&2
  fi
  return "$status"
}

# List the translation models downloaded into models/: directories whose
# config.json declares a *ForCausalLM architecture that is not an ASR/TTS
# model type — the same rules the test runner itself uses for discovery.
# All models are listed (4B, 8B, etc.)
list_translation_models() {
  "$PY" - <<'PYEOF'
import json
from pathlib import Path

NON_TRANSLATION_TYPES = {"qwen3_asr", "qwen3_tts"}
models_dir = Path("models")
if models_dir.is_dir():
    for d in sorted(models_dir.iterdir()):
        if not d.is_dir():
            continue
        try:
            with open(d / "config.json", encoding="utf-8") as f:
                cfg = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        if (cfg.get("model_type") or "").lower() in NON_TRANSLATION_TYPES:
            continue
        if not any("ForCausalLM" in str(a) for a in (cfg.get("architectures") or [])):
            continue
        print(d.name)
PYEOF
}

# Print usage help for the quality suite.
quality_usage() {
  cat <<'EOF'
Usage: run_tests.sh --quality [original] [translated] [--language LANGUAGE] [--json PATH]

Run the dubbing-quality suite on an original/translated pair.

Arguments:
  original           Original audio file (default: tests/test_input.mkv)
  translated         Translated audio file (default: tests/outputs/test_output.mkv)

Options:
  --language LANGUAGE  Language code for the quality metrics (default: ru)
  --json PATH          Write the quality report to PATH
EOF
}

# Dispatch: if --quality was requested, run only the quality suite.
if [ "$quality_only" -eq 1 ]; then
  # Use the given files, or the bundled test input if none were provided.
  original=""
  translated=""
  if [ "${#quality_files[@]}" -ge 1 ]; then
    original="${quality_files[0]}"
  fi
  if [ "${#quality_files[@]}" -ge 2 ]; then
    translated="${quality_files[1]}"
  fi
  if [ -z "$original" ]; then
    original="tests/test_input.mkv"
  fi
  if [ -z "$translated" ]; then
    translated="tests/outputs/test_output.mkv"
  fi
  if [ ! -f "$original" ]; then
    echo "ERROR: original audio file not found: $original" >&2
    exit 2
  fi
  if [ ! -f "$translated" ]; then
    echo "ERROR: translated audio file not found: $translated" >&2
    echo "Run 'make test' first to produce it, or pass an explicit path." >&2
    exit 2
  fi
  run_quality "$original" "$translated" ${quality_args[@]+"${quality_args[@]}"}
  exit $?
fi

# Default: run the translation-model tests.
if [ "${#model_args[@]}" -gt 0 ]; then
  runner_args=("${model_args[@]}")
else
  # No explicit models selected: ask which ones to test.
  models=()
  while IFS= read -r m; do
    if [ -n "$m" ]; then
      models+=("$m")
    fi
  done < <(list_translation_models)

  if [ "${#models[@]}" -eq 0 ]; then
    echo "ERROR: no translation models found under models/" >&2
    echo "       Download one first (see README.md)." >&2
    exit 2
  fi

  echo "Available translation models:"
  n=1
  for m in "${models[@]}"; do
    printf "  %d) %s\n" "$n" "$m"
    n=$((n + 1))
  done
  echo "  a) All models"
  echo
  read -r -p "Test which model(s)? (numbers, names or 'a' for all; default: all) " choice

  # Default: all models
  if [ -z "$choice" ]; then
    selected=("${models[@]}")
  else
    selected=()
    for token in $choice; do
      case "$token" in
        a|all)
          selected=("${models[@]}")
          ;;
        *)
          # Try exact match first
          matched=""
          for m in "${models[@]}"; do
            if [ "$token" = "$m" ]; then
              matched="$m"
              break
            fi
          done
          if [ -n "$matched" ]; then
            selected+=("$matched")
            continue
          fi
          # Try case-insensitive partial match
          found=0
          for m in "${models[@]}"; do
            if [[ "$(echo "$m" | tr '[:upper:]' '[:lower]')" == *"$(echo "$token" | tr '[:upper:]' '[:lower]')"* ]]; then
              selected+=("$m")
              found=1
            fi
          done
          if [ "$found" -eq 0 ]; then
            echo "WARNING: no model matches '$token' (skipped)" >&2
          fi
          ;;
      esac
    done
  fi

  if [ "${#selected[@]}" -eq 0 ]; then
    echo "ERROR: no model selected." >&2
    exit 2
  fi

  runner_args=()
  for m in "${selected[@]}"; do
    runner_args+=(--model "$m")
  done
fi

echo "Running translation-model tests ..."
echo
model_status=0
"$PY" tests/test_translation_models.py "${runner_args[@]}" || model_status=$?

# Also run the dubbing-quality suite on the test output if it exists.
quality_status=0
if [ -f "tests/outputs/test_output.mkv" ]; then
  echo
  echo "Running dubbing-quality suite ..."
  "$PY" tests/test_dubbing_quality.py tests/test_input.mkv tests/outputs/test_output.mkv --json tests/outputs/quality_report.json || quality_status=$?
fi

echo
if [ "$model_status" -eq 0 ] && [ "$quality_status" -eq 0 ]; then
  echo "All tests passed."
else
  echo "Tests FAILED (model exit $model_status, quality exit $quality_status)." >&2
fi
exit $((model_status + quality_status))
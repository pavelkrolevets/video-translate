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

PY="$PROJECT_DIR/.venv/bin/python"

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

runner_args=()
if [ "$#" -gt 0 ]; then
  # Explicit arguments: pass them straight through (no menu).
  runner_args=("$@")
else
  # No arguments: ask which model(s) to test.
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

  for m in "${selected[@]}"; do
    runner_args+=("--model" "$m")
  done
fi

echo "Running test suite ..."
echo
status=0
"$PY" tests/test_translation_models.py "${runner_args[@]}" || status=$?

echo
if [ "$status" -eq 0 ]; then
  echo "All tests passed."
else
  echo "Tests FAILED (exit $status)." >&2
fi
exit "$status"
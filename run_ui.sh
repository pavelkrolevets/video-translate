#!/usr/bin/env bash
#
# Start the Qwen3 Voice Translator web UI.
# Opens the UI in your default browser at http://127.0.0.1:5000/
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
if [ ! -f "app.py" ]; then
  echo "ERROR: app.py not found in $PROJECT_DIR" >&2
  exit 1
fi

# Make sure the pipeline's models are present (warn only)
if [ ! -d "models" ]; then
  echo "WARNING: models/ not found — the pipeline will fail at runtime." >&2
  echo "         See README.md for the download commands." >&2
fi

URL="http://127.0.0.1:5000/"

echo "Starting Qwen3 Voice Translator UI ..."
echo "  UI:  $URL"
echo "  Press Ctrl+C to stop."
echo

# Open the browser shortly after the server is up (macOS: `open`)
( sleep 2 && open "$URL" ) &

exec .venv/bin/python app.py

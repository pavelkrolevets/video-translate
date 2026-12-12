#!/usr/bin/env bash
#
# Stop the Qwen3 Voice Translator web UI if it is running.
# Kills the process that serves http://127.0.0.1:5000/ (or the project's
# app.py if it was started differently), then exits.
#
set -euo pipefail

# Resolve the project directory (this script's location)
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_SCRIPT="$PROJECT_DIR/app.py"
PORT=5000

# Collect candidate PIDs:
#  1. Whatever is listening on the UI port.
#  2. Any python process running this project's app.py.
SELF_PID=$$
declare -a PIDS=()

if command -v lsof >/dev/null 2>&1; then
  while IFS= read -r pid; do
    [ -n "$pid" ] && [ "$pid" != "$SELF_PID" ] && PIDS+=("$pid")
  done < <(lsof -tiTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true)
fi

# pgrep -f also matches this very script (its command line contains the
# project path), so filter out the script's own PID.
while IFS= read -r pid; do
  [ -n "$pid" ] && [ "$pid" != "$SELF_PID" ] && PIDS+=("$pid")
done < <(pgrep -f "$APP_SCRIPT" 2>/dev/null || true)

# De-duplicate.
if [ "${#PIDS[@]}" -gt 0 ]; then
  PIDS=($(printf '%s\n' "${PIDS[@]}" | sort -un))
fi

if [ "${#PIDS[@]}" -eq 0 ]; then
  echo "The Qwen3 Voice Translator UI is not running."
  exit 0
fi

echo "Stopping Qwen3 Voice Translator UI ..."
for pid in "${PIDS[@]}"; do
  # Only kill processes that actually look like our app (avoid clobbering an
  # unrelated process that happens to own the port).
  if pgrep -f "$APP_SCRIPT" >/dev/null 2>&1; then
    kill "$pid" 2>/dev/null || true
  fi
done

# Give the processes a moment to shut down, then force-kill any survivors.
for _ in 1 2 3 4 5; do
  alive=0
  for pid in "${PIDS[@]}"; do
    kill -0 "$pid" 2>/dev/null && alive=1
  done
  [ "$alive" -eq 0 ] && break
  sleep 1
done

for pid in "${PIDS[@]}"; do
  if kill -0 "$pid" 2>/dev/null; then
    kill -9 "$pid" 2>/dev/null || true
  fi
done

# Final check that the port is free again.
if command -v lsof >/dev/null 2>&1 && lsof -tiTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "WARNING: port $PORT is still in use (the owning process was not ours?)." >&2
  exit 1
fi

echo "UI stopped."
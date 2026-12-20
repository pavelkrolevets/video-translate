#!/usr/bin/env bash
#
# Install system dependencies for voice-translate pipeline.
#
# This script installs:
#   - SoX (audio processing)
#   - ffmpeg (audio conversion)
#   - Python dependencies (main .venv)
#   - DiariZen speaker diarization (isolated .venv-diarizen sub-environment)
#
# Usage: ./install_dependencies.sh
#
set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

echo "=== Installing system dependencies ==="

# Check for Homebrew (on macOS)
if [[ "$OSTYPE" == "darwin"* ]] && command -v brew &> /dev/null; then
    echo "Installing SoX (audio processing)..."
    brew install sox || true

    echo "Installing ffmpeg (audio/Video processing)..."
    brew install ffmpeg || true
fi

# Linux
if [[ "$OSTYPE" == "linux-gnu"* ]]; then
    echo "Installing ffmpeg and SoX..."
    sudo apt-get update && sudo apt-get install -y ffmpeg sox libsox-dev || true
fi

echo
echo "=== Installing main environment dependencies ==="
.venv/bin/pip install --upgrade pip
# qwen packages pin conflicting transformers versions; install them without
# dependency resolution first (see requirements.txt header).
.venv/bin/pip install --no-deps qwen-asr==0.0.6 qwen-tts==0.1.1 qwen-omni-utils==0.0.9 || true
.venv/bin/pip install -r requirements.txt || true

echo
echo "=== Installing DiariZen sub-environment (.venv-diarizen) ==="
echo "DiariZen requires an older dependency stack (numpy<2, torch 2.2-era API)"
echo "that conflicts with the main environment, so it is isolated here."

# The DiariZen toolkit lives in this repo as a git submodule; make sure it is
# checked out before installing from it (fresh clones have an empty directory).
if [ ! -f "DiariZen/pyproject.toml" ]; then
    echo "DiariZen/ is empty — initializing the git submodule (may take a while) ..."
    git submodule update --init --recursive DiariZen || {
        echo "ERROR: could not initialize the DiariZen submodule." >&2
        echo "       Run manually: git submodule update --init --recursive" >&2
        exit 1
    }
fi

if [ ! -d ".venv-diarizen" ]; then
    python3 -m venv .venv-diarizen
fi

DIARIZEN_PY=".venv-diarizen/bin/pip"

# Base stack pinned to what DiariZen / its bundled pyannote fork support.
"$DIARIZEN_PY" install --upgrade pip
"$DIARIZEN_PY" install -r diarizen-requirements/requirements.txt

# DiariZen's bundled (patched) pyannote-audio fork — the upstream PyPI
# release does not accept the 'config' parameter DiariZen passes.
"$DIARIZEN_PY" install -e DiariZen/pyannote-audio -c diarizen-requirements/requirements.txt

# accelerate must be old enough for torch 2.2 (newer versions force
# torch>=2.6 and break the pinned stack).
"$DIARIZEN_PY" install --no-deps "accelerate==0.34.2"

# DiariZen itself.
"$DIARIZEN_PY" install --no-deps -e DiariZen

echo
echo "=== Installation complete ==="
echo
echo "Verifying DiariZen installation..."
.venv-diarizen/bin/python -c "from diarizen.pipelines.inference import DiariZenPipeline; print('DiariZen OK')" \
    || echo "WARNING: DiariZen verification failed — check the output above."
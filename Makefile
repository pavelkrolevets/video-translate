# Qwen3 Voice Translator — Flask web UI
#
# The UI is served by app.py (Flask) on http://127.0.0.1:5000/.
# run_ui.sh is a thin wrapper that starts the same server and opens a browser.

VENV    := .venv
PY      := $(VENV)/bin/python
PIP     := $(VENV)/bin/pip

.PHONY: all install install-python run ui stop test test-models test-quality test-clean clean cleanup help

# Default target
all: install

# Create the virtual environment and install Python dependencies.
# qwen-asr and qwen-tts pin conflicting transformers versions, so they are
# installed with --no-deps and the shared deps are pinned manually (see README).
install: | $(VENV)/bin/activate
	$(PIP) install -U pip
	$(PIP) install --no-deps qwen-asr==0.0.6 qwen-tts==0.1.1
	$(PIP) install -r requirements.txt

$(VENV)/bin/activate:
	python3 -m venv $(VENV)

# Install/refresh Python dependencies only (assumes .venv already exists).
install-python:
	$(PIP) install -r requirements.txt

# Run the web UI (starts the Flask server and opens a browser).
run ui:
	./run_ui.sh

# Stop the web UI if it is running.
stop:
	./stop_ui.sh

# Run the test media through the pipeline (smoke test). All generated artifacts
# go to tests/outputs/ and stale ones are removed before the run.
test:
	@mkdir -p tests/outputs
	@rm -f tests/outputs/test_speech_rate.translated.mkv tests/outputs/test_speech_rate.translated.srt tests/outputs/test_speech_rate.translated.timestamps.json tests/outputs/test_speech_rate.translated.translated.json tests/outputs/test_speech_rate.translated.quality.json
	$(PY) pipeline.py tests/test_speech_rate.mkv --output tests/outputs/test_speech_rate.translated.mkv

# Check every translation model downloaded into models/ (structure + a short
# generate per model); each model's results go to tests/outputs/<name>.*
# (equivalently: ./run_tests.sh [args])
test-models:
	$(PY) tests/test_translation_models.py

# Measure the quality of a dubbing output (signal, loudness, timing, tempo).
# Compares the original and translated tracks; writes a JSON report and
# exits non-zero if any check fails.
# Requires a prior `make test` run to produce the output file.
test-quality:
	@if [ ! -f tests/outputs/test_speech_rate.translated.mkv ]; then \
		echo "ERROR: no test output found. Run 'make test' first (or pass files manually):"; \
		echo "  $(PY) tests/test_dubbing_quality.py <original> <translated> [--json report.json]"; \
		exit 2; \
	fi
	$(PY) tests/test_dubbing_quality.py tests/test_speech_rate.mkv tests/outputs/test_speech_rate.translated.mkv --json tests/outputs/test_speech_rate.translated.quality.json

# Remove generated test artifacts (output videos, sidecars, reports).
test-clean:
	rm -rf tests/outputs

# Remove build artifacts and caches.
clean:
	rm -rf $(VENV) .pytest_cache
	find . -type d -name '__pycache__' -prune -exec rm -rf {} +

# Clean temp files created by the UI and the pipeline.
cleanup:
	$(PY) -c "import shutil, tempfile, os; [shutil.rmtree(os.path.join(tempfile.gettempdir(), d)) for d in os.listdir(tempfile.gettempdir()) if d.startswith('qwen3_')]"

# Help
help:
	@echo "Qwen3 Voice Translator — Makefile"
	@echo ""
	@echo "Targets:"
	@echo "  install        Create .venv and install Python dependencies"
	@echo "  install-python  Install/refresh Python dependencies (venv must exist)"
	@echo "  run | ui       Start the web UI (http://127.0.0.1:5000/)"
	@echo "  stop            Stop the web UI if it is running"
	@echo "  test            Run the pipeline on the bundled test media (outputs to tests/outputs/)"
	@echo "  test-models     Test every downloaded translation model (structure + generate)"
	@echo "  test-quality    Measure dubbing quality of the test output (signal/loudness/timing)"
	@echo "  test-clean      Remove generated test artifacts (tests/outputs/)"
	@echo "  clean           Remove the virtualenv and caches"
	@echo "  cleanup         Clean temp files created by the UI and pipeline"
	@echo ""
	@echo "Note: ffmpeg and ffprobe must be on PATH (brew install ffmpeg)."

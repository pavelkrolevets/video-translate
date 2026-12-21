#!/usr/bin/env bash
#
# Regenerate tests/test_speech_rate.mkv (+ tests/test_speech_rate.truth.json)
# with RAW Qwen3-TTS output levels: no per-tier -20 dB RMS matching, so the
# tiers differ in loudness the way real TTS samples do. The speech-rate targets
# (110 / 150 / 200 wpm) and the 1-minute, 3-tier layout are unchanged.
#
# Extra arguments are forwarded to the generator, e.g.:
#   tests/regenerate_speech_rate_raw_levels.sh --takes 5
#   tests/regenerate_speech_rate_raw_levels.sh --speaker Ryan --out /tmp/raw.mkv
#
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

exec .venv/bin/python tests/make_speech_rate_video_tts.py --no-level-match "$@"
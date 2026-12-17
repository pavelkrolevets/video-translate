"""Config module."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODELS_DIR = PROJECT_ROOT / "models"

ASR_MODEL_PATH = MODELS_DIR / "Qwen3-ASR-1.7B"

TTS_MODEL_PATH = MODELS_DIR / "Qwen3-TTS-12Hz-1.7B-CustomVoice"

TRANSLATE_MODEL_PATH = MODELS_DIR / "Qwen3-4B-Instruct-2507"

FORCED_ALIGNER_MODEL_PATH = MODELS_DIR / "Qwen3-ForcedAligner-0.6B"

BASE_TTS_MODEL_PATH = MODELS_DIR / "Qwen3-TTS-12Hz-1.7B-Base"

DEFAULT_CHUNK_SIZE = 800           # chars per translation chunk

DEFAULT_MAX_NEW_TOKENS_TRANSLATE = 1024

DEFAULT_MAX_NEW_TOKENS_REVIEW = 2048

DEFAULT_MAX_NEW_TOKENS_GLOSSARY = 1024

DEFAULT_MAX_NEW_TOKENS_BACKTRANSLATE = 1024

DEFAULT_MAX_NEW_TOKENS_BRIEF = 512

BRIEF_MAX_SOURCE_CHARS = 20000  # max chars of source analyzed for the context brief

DEFAULT_SPEAKER = "Uncle_Fu"

DEFAULT_LANGUAGE = "Russian"

DEFAULT_AUDIO_SR = 16000            # ASR expects 16kHz mono

DEFAULT_TTS_SR = 24000             # TTS output sample rate (from model)

DEFAULT_AAC_BITRATE = "192k"

ORIGINAL_BLEND_VOLUME = 0.3        # original audio mixed under the translation at this volume

SUBTITLE_LINE_MAX_CHARS = 42       # hard cap for a single subtitle line

SUBTITLE_LINES_PER_CUE = 2         # target lines per cue (merged when short)

BACKTRANSLATE_SIMILARITY_THRESHOLD = 0.65  # flag chunks below this for review

FALLBACK_CHARS_PER_SECOND = 12    # assumed maximum spoken chars/sec for timing-constrained translation

LANG_CHARS_PER_SECOND = {
    "russian": 13,
    "english": 14,
    "german": 13,
    "french": 14,
    "spanish": 14,
    "italian": 13,
    "portuguese": 13,
    "dutch": 13,
    "polish": 13,
    "ukrainian": 13,
    "czech": 13,
    "romanian": 13,
    "hungarian": 13,
    "turkish": 13,
    "swedish": 13,
    "norwegian": 13,
    "danish": 13,
    "finnish": 12,
    "greek": 13,
    "japanese": 11,
    "korean": 11,
    "chinese": 9,
    "arabic": 12,
    "hindi": 12,
    "indonesian": 12,
    "malay": 12,
    "vietnamese": 12,
}

BUDGET_SAFETY_FACTOR = 0.9

DEFAULT_MAX_BUDGET_RETRIES = 2

EMBEDDING_MODEL_ID = "paraphrase-multilingual-MiniLM-L12-v2"  # hub id or local path

SPEECH_QA_MAX_ATTEMPTS = 2          # total synthesis attempts per chunk before giving up

SPEECH_QA_MIN_SIMILARITY = 0.60    # minimum round-trip similarity for a chunk to pass

LOUDNORM_TARGET_RANGE = (-32.0, -13.0)  # clamp auto-matched target LUFS to a sane range

TEMPO_TOLERANCE = 0.02

TEMPO_MAX_SHIFT = 0.30

CONTEXT_WINDOW_CHUNKS = 2

GLOSSARY_MAX_SOURCE_CHARS = 60000

FINAL_QA_MAX_ATTEMPTS = 2          # total verification rounds for the assembled track

# Demucs vocal separation
DEMUCS_MODEL = "mdx_extra"  # default model: MDX Extra challenge winner, great quality

# Speaker diarization (DiariZen via isolated sub-environment)
# DiariZen is installed into .venv-diarizen by install_dependencies.sh;
# vtlib/diarize.py calls it via subprocess (it requires numpy<2 /
# torch 2.2-era API which conflicts with the main environment).
DIARIZATION_BACKEND = "diarizen"

# DiariZen models
DIARIZATION_MODEL_DIARIZEN = "BUT-FIT/diarizen-wavlm-large-s80-md"  # HF model id

# Default model (can be overridden by config)
DIARIZATION_MODEL = DIARIZATION_MODEL_DIARIZEN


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

EMBEDDING_MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # hub id or local path

# Translation QA gate: pass when the cross-lingual embedding similarity between the
# source and the translation reaches this value. Calibrated on the speech-rate benchmark
# (tests/eval_speech_rate.py): correct renderings ~0.90-0.92, wrong key term ~0.78,
# lost negation 0.49-0.64, mid-sentence fragments ~0.52. The back-translation overlap
# (BACKTRANSLATE_SIMILARITY_THRESHOLD) is only the fallback when the embedder is unavailable:
# on short spoken lines its median is ~0.42 even for acceptable translations.
SEMANTIC_QA_THRESHOLD = 0.80

GLOSSARY_MAX_TERMS = 20             # terms proposed by the model (the prompts pin at most 20)

DEFAULT_MAX_NEW_TOKENS_GLOSSARY_TERM = 32   # back-translation of one glossary term

# Qwen3-ASR stops generating after max_new_tokens *per audio chunk* (the library default
# is 512). With timestamps the audio is split into <=180 s chunks; 180 s of normal-pace
# speech is ~470 words (~560 tokens), so 512 silently drops the end of each chunk.
ASR_MAX_NEW_TOKENS = 4096

# Final loudness normalization: gain to the target LUFS, then a 4x-oversampled lookahead
# limiter so the gain can never clip (measured on the speech-rate benchmark: true peak
# -1.9 dBTP with this ceiling, vs -1.4 dBTP without oversampling).
LOUDNORM_PEAK_LIMIT_DBFS = -2.0

SPEECH_QA_MAX_ATTEMPTS = 2          # total synthesis attempts per chunk before giving up

SPEECH_QA_MIN_SIMILARITY = 0.60    # minimum round-trip similarity for a chunk to pass

LOUDNORM_TARGET_RANGE = (-32.0, -13.0)  # clamp auto-matched target LUFS to a sane range

TEMPO_TOLERANCE = 0.02

TEMPO_MAX_SHIFT = 0.30             # max speed-up of a dub unit to fit its slot (x1.30)

TEMPO_MAX_SLOWDOWN = 0.10          # max slow-down when filling a source window (x0.90);
                                   # slower stretched speech drawls - silence is better

# Dubbing units (vtlib/units.py): whole sentences, long ones split, tiny ones merged.
UNIT_MIN_SECONDS = 1.2
UNIT_MAX_SECONDS = 10.0
UNIT_MIN_WORDS = 3
UNIT_PAUSE_SPLIT_SECONDS = 1.0     # a pause this long also ends a unit

# Fitting the dub into each unit's slot (time until the next unit starts), measured on
# the synthesized audio. Above FIT_COMFORT_SPEED the unit is re-synthesized with the
# fast-pace instruction; if it still needs more than the max speed-up, the translation
# is condensed to fit at FIT_COMFORT_SPEED (up to FIT_MAX_ROUNDS times).
FIT_COMFORT_SPEED = 1.15
FIT_MAX_ROUNDS = 2
# Condensing: aim to fit at FIT_CONDENSE_SPEED (the result is re-measured, so no need to
# aim lower), keep at least CONDENSE_MIN_KEEP of the line per round (asking a small
# model for extreme compression in one step produced telegraphic, garbled lines), and
# reject a condensed line whose embedding similarity to the source falls below
# CONDENSE_MIN_SIMILARITY (benchmark: normal lines median 0.87 / p10 0.76; the garbled
# condensations scored 0.59-0.69).
FIT_CONDENSE_SPEED = 1.25
CONDENSE_MIN_KEEP = 0.65
CONDENSE_MIN_SIMILARITY = 0.70
# Qwen3-TTS CustomVoice `instruct` for fast passages: x1.16 faster on sentence-length
# Russian with 0.7% CER (default pace 0.3%); "brisk pace" wording gave only x1.08.
FAST_PACE_INSTRUCT = ("Speak very fast but clearly, like a fast-talking narrator, "
                      "keeping every word distinct.")
FAST_PACE_SPEEDUP = 1.16

# Placement: units never overwrite each other. A unit still playing pushes the next one
# (drift); once drift exceeds PLACEMENT_MAX_DRIFT the next units may speed up to
# PLACEMENT_HARD_MAX_SPEEDUP to catch up.
PLACEMENT_GAP = 0.08
PLACEMENT_MAX_DRIFT = 0.6
PLACEMENT_HARD_MAX_SPEEDUP = 1.5

TTS_BATCH_SIZE = 4                 # units synthesized per TTS call (batch of 4: ~2x faster)
PHRASE_SPLIT_CHARS = 200           # longer units are synthesized phrase by phrase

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

# DiariZen runs on CPU here (it only selects CUDA). The pipeline starts it in the background
# and collects it at the end; the deadline scales with the audio length:
# max(DIARIZATION_MIN_TIMEOUT, DIARIZATION_TIMEOUT_PER_AUDIO_SECOND * duration).
DIARIZATION_MIN_TIMEOUT = 300.0
DIARIZATION_TIMEOUT_PER_AUDIO_SECOND = 3.0


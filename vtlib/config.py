"""Config module."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODELS_DIR = PROJECT_ROOT / "models"

ASR_MODEL_PATH = MODELS_DIR / "Qwen3-ASR-1.7B"

TTS_MODEL_PATH = MODELS_DIR / "Qwen3-TTS-12Hz-1.7B-CustomVoice"

TRANSLATE_MODEL_PATH = MODELS_DIR / "Hy-MT3-7B"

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

# Full-context translation (vtlib/translate.py): the whole transcript is translated in
# windows of at most this many source chars - one pass for short transcripts, sequential
# windows (each seeing the previous window's last translated units) for long ones - and
# the result is split back into per-unit chunks. Length is never a translation constraint:
# over-long chunks are sped up at placement, under-long ones simply pause - except at
# extreme overflow (see CONDENSE_OVERFLOW_FACTOR below), where one compressed
# re-translation keeps the playback speed intelligible.
FULL_CONTEXT_WINDOW_CHARS = 2500
FULL_CONTEXT_MAX_NEW_TOKENS = 4096  # Russian runs ~1.5-2x the source char count
FULL_CONTEXT_TAIL_UNITS = 2         # previous window's last translated units passed as context

# Slot alignment: a translated unit longer than its slot's tempo-match ceiling
# (capacity x (1 + max_tempo_shift)) by more than this extra factor is suspected of
# window bleed and re-translated on its own with a soft length target.
ALIGN_OVER_MARGIN = 1.15
# Suspect re-rolls aim for at most capacity x this factor: a re-roll that is
# not shorter than the original is not worth the extra generation.
SUSPECT_LENGTH_FACTOR = 1.3
# A shorter suspect re-roll with equal violations is accepted when its embedding
# similarity is within this tolerance of the original: a strictly-shorter line
# that is only marginally less similar still lowers the placement speed, which
# is the point of the re-roll.
SUSPECT_SIM_TOLERANCE = 0.02

# Condensation - the place length becomes a translation constraint, for
# overflow only. A unit longer than capacity x CONDENSE_OVERFLOW_FACTOR would
# have to be played back at more than that speed to fit its slot, which no
# time-stretch keeps intelligible; it gets one compressed re-translation
# targeting capacity x CONDENSE_TARGET_FACTOR chars, kept only if it survives
# the relaxed meaning gate (condensation drops modifiers by design, so the
# normal QA floor is too strict). If the compressed candidate fails the gate,
# the original stays and placement ratchets as before - never worse than the
# no-condensation path.
CONDENSE_OVERFLOW_FACTOR = 1.5
CONDENSE_TARGET_FACTOR = 1.25
CONDENSE_SEMANTIC_FLOOR = 0.65   # relaxed embedding floor for a condensed candidate
CONDENSE_LEXICAL_FLOOR = 0.55    # relaxed back-translation floor when no embedder

# QA retries sample instead of decoding greedily: with do_sample=False a retry
# reproduces the rejected candidate verbatim ("retry produced the same text"),
# so the retry loop cannot escape a bad first draft.
QA_RETRY_TEMPERATURE = 0.7
QA_RETRY_TOP_P = 0.9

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

# Best-of-N glossary retry: a term whose first rendering fails the round-trip check
# gets up to GLOSSARY_TERM_CANDIDATES established alternatives in one prompt; the
# candidates are back-translated together and the best round-tripping one is kept.
# A term whose candidates all fail is dropped and reported as risky, so the
# translation stage reviews every chunk that mentions it instead of letting the
# embedding fast path wave a coinage through.
GLOSSARY_TERM_CANDIDATES = 3
DEFAULT_MAX_NEW_TOKENS_GLOSSARY_CANDIDATES = 96   # numbered candidate lines per term

# Glossary term round-trips: the back-translation and the source term are both in
# the source language, so a semantic match catches correct renderings whose wording
# differs ("lighthouse" -> "маяк" -> back "beacon"). Lexical checks alone dropped
# such terms and left the model to hallucinate replacements ("фонарь"/"лампа").
TERM_BACKTRANSLATE_EMBED_THRESHOLD = 0.75

# Terminology consistency post-check: a capitalized token in a translation that is
# neither the line's first word, an all-caps token (acronym/numeral), glossary-
# covered, nor present in the source is back-translated and checked against the
# source words; a term that does not map back is a hallucination and the chunk is
# re-translated once with the term named as wrong. The re-translation is kept only
# if it drops the term and does not lower the embedding similarity to the source.
TERM_FIX_TOLERANCE = 0.02

# Qwen3-ASR stops generating after max_new_tokens *per audio chunk* (the library default
# is 512). With timestamps the audio is split into <=180 s chunks; 180 s of normal-pace
# speech is ~470 words (~560 tokens), so 512 silently drops the end of each chunk.
ASR_MAX_NEW_TOKENS = 4096

# max_inference_batch_size for the main (timestamped) transcription. The
# library default (32) pads many <=180 s chunks into one aligner forward
# pass, materializing a vocab x positions logits matrix (151936 x ~62842
# positions for a 77-minute file) that MPS rejects ("destination is too
# large for kernel"). There is no separate aligner knob - this one value
# also batches the ASR decode - so 1 serializes both: one chunk at a time
# keeps every logits matrix (~151936 x ~2000 positions) within the MPS
# kernel limit, at the cost of unbatched decode.
ASR_ALIGN_BATCH_SIZE = 1

# Final loudness normalization: gain to the target LUFS, then a 4x-oversampled lookahead
# limiter so the gain can never clip (measured on the speech-rate benchmark: true peak
# -1.9 dBTP with this ceiling, vs -1.4 dBTP without oversampling).
LOUDNORM_PEAK_LIMIT_DBFS = -2.0

SPEECH_QA_MAX_ATTEMPTS = 2          # total synthesis attempts per chunk before giving up

SPEECH_QA_MIN_SIMILARITY = 0.60    # legacy round-trip similarity floor (kept for reporting)
# Speech/track QA pass on the ASR round-trip error rates against the intended
# text (order-sensitive, unlike the set-based similarity): a unit is misheard
# when its WER or CER exceeds these ceilings. Calibrate per speech-rate tier
# with tests/eval_speech_rate.py before tightening further.
SPEECH_QA_MAX_WER = 0.35
SPEECH_QA_MAX_CER = 0.25

LOUDNORM_TARGET_RANGE = (-32.0, -13.0)  # clamp auto-matched target LUFS to a sane range

TEMPO_TOLERANCE = 0.02

TEMPO_MAX_SHIFT = 0.30             # max speed-up of a dub unit to fit its slot (x1.30)

TEMPO_MAX_SLOWDOWN = 0.0           # 0: a unit shorter than its window plays at natural
                                   # speed and the rest of the slot is silence (a pause) -
                                   # never slow down to fill (stretched speech drawls)

# Dubbing units (vtlib/units.py): whole sentences, long ones split, tiny ones merged.
UNIT_MIN_SECONDS = 1.2
UNIT_MAX_SECONDS = 10.0
UNIT_MIN_WORDS = 3
UNIT_PAUSE_SPLIT_SECONDS = 1.0     # a pause this long also ends a unit

# Fitting the dub into each unit's slot (time until the next unit starts), measured on
# the synthesized audio. Above FIT_COMFORT_SPEED the unit is re-synthesized with the
# fast-pace instruction. Length is never fixed by rephrasing or condensing: whatever
# still overflows is sped up at placement (up to 1 + max_tempo_shift) and pushed if the
# tempo cap is not enough; short units play at natural speed and the silence is the pause.
FIT_COMFORT_SPEED = 1.15
FIT_MAX_ROUNDS = 2
# Qwen3-TTS CustomVoice `instruct` for fast passages: x1.16 faster on sentence-length
# Russian with 0.7% CER (default pace 0.3%); "brisk pace" wording gave only x1.08.
# The "fast-talking narrator" persona was replaced by a neutral-tone clause (no
# emotional delivery): a probe on a dubbing line kept the speed-up (x1.12 vs the
# default reading, same as the old wording's x1.10).
FAST_PACE_INSTRUCT = ("Speak very fast but clearly, in a calm neutral tone, "
                      "keeping every word distinct.")
FAST_PACE_SPEEDUP = 1.16

# Default delivery instruct for every named-speaker unit: the model adapts tone and
# emotional expression to the text semantics, so without guidance dubbing lines come
# out acted. This pins a neutral, unemotional reading (probe: no slower than the
# default reading). Voice cloning has no instruct parameter (it copies the source
# delivery). Applied wherever an empty instruct would be passed (vtlib/tts.py).
NEUTRAL_INSTRUCT = ("Speak in a calm, neutral, matter-of-fact tone, "
                    "without emotional expression or acting.")

# Source lines that are questions get a neutral-but-rising reading instead of the
# flat neutral delivery: a declarative intonation on a question sounds wrong even
# when the tone stays neutral. Fast-pace fit still wins when a unit must be sped up.
# --steady-delivery (on by default) drops this distinction: every non-fast unit
# uses the single neutral delivery so the dub sounds as steady as the source.
QUESTION_INSTRUCT = ("Speak in a calm, neutral tone, with natural rising intonation "
                     "at the end of the question.")

# Steady delivery: pitch-level normalization at placement (vtlib/track.py).
# Per-unit synthesis is sampled independently, so unit median pitches wander
# several semitones from unit to unit - the main audible "intonation keeps
# changing" cue. Units whose median F0 deviates more than STEADY_PITCH_MIN_SHIFT
# semitones from the track's median are pitch-shifted toward it (relative
# intonation contour preserved), capped at STEADY_PITCH_MAX_SHIFT.
STEADY_PITCH_MIN_SHIFT = 1.0   # semitones: below this, leave the unit alone
STEADY_PITCH_MAX_SHIFT = 2.0   # semitones: never correct more than this
STEADY_PITCH_FMIN = 75.0       # Hz: voiced-range floor for F0 estimation
STEADY_PITCH_FMAX = 400.0      # Hz: voiced-range ceiling for F0 estimation

# Per-speaker voices (--per-speaker-voices): diarization clusters are mapped onto
# these CustomVoice speakers in order (the run's --speaker first), so each detected
# speaker gets a distinct voice. Only named-speaker mode; voice cloning keeps a
# single reference voice.
PER_SPEAKER_VOICES = ["Uncle_Fu", "Ryan", "Serena", "Aiden", "Vivian",
                      "Sohee", "Ono_Anna", "Dylan", "Eric"]

# Original-voice ducking under the dub: the separated original voice sits at
# ORIGINAL_BLEND_VOLUME, but is scaled down by up to this fraction of that level
# while the dub is active (sidechain-style, 50 ms windows with a smoothed release),
# so dubbed and original speech do not fight at the same moments. 0 disables.
ORIGINAL_DUCK_DEPTH = 0.5

# Phrase-join edge fade: each phrase clip gets a short linear fade-in/out before
# joining so seams do not click.
PHRASE_FADE_SECONDS = 0.015

# TTS rate calibration (--calibrate-tts-rate): a fixed probe line is synthesized
# once and its measured chars/sec replaces the static LANG_CHARS_PER_SECOND
# estimate when computing per-unit slot capacities.
TTS_RATE_PROBE_TEXT = ("Проверка скорости речи: это текст для калибровки темпа "
                       "озвучки, который синтезируется целиком и измеряется по "
                       "длительности получившегося файла.")

# Placement: units never overwrite each other. A unit still playing pushes the next one
# (drift); once drift exceeds PLACEMENT_MAX_DRIFT the next units may speed up to
# PLACEMENT_HARD_MAX_SPEEDUP to catch up. The catch-up cap must sit ABOVE the plain
# 1 + TEMPO_MAX_SHIFT cap for that to do anything (it was 1.25 - below 1.30 - which
# made catch-up dead code); it stays below x1.5, where the phase-vocoder stretch
# enters audible artifact territory.
PLACEMENT_GAP = 0.08
PLACEMENT_MAX_DRIFT = 0.6
PLACEMENT_HARD_MAX_SPEEDUP = 1.45
# No-drop ratchet ceiling: when the plain cap would push a unit past the end of the
# media (it would be dropped, or its tail truncated - its words never reach the
# listener), the placement cap is ratcheted up in 0.25 steps to this ceiling so
# every unit stays inside the media (on by default).
# The speech-rate benchmark's 500 wpm tier needs ~x3.6 to fit; above this a unit
# is dropped with a warning instead of being crushed past intelligibility.
PLACEMENT_TAIL_MAX_SPEEDUP = 3.6

TTS_BATCH_SIZE = 8                 # units synthesized per TTS call (batched codec generation;
                                   # 4 was ~2x faster than one-by-one, 8 scales that further)
PHRASE_SPLIT_CHARS = 200           # longer units are synthesized phrase by phrase

# QA round-trips: the speech/track QA and the final-track gate transcribe each unit's
# audio (or its placement window) back with the ASR model. qwen_asr.transcribe accepts
# a list of clips and runs one padded generate over the whole list, so the QA loops
# hand units over in batches of this size instead of one model call per unit.
ASR_VERIFY_BATCH_SIZE = 16

# Translation generation (vtlib.translate._generate_batch): prompts go over in
# sub-batches of this many instead of one generate() for the whole set (suspects,
# misheard units, glossary candidates). KV cache and prefill logits scale with
# batch x sequence length, so an unbounded batch OOMs on long videos even when
# the model itself fits: batch 4 keeps the KV/logits spike to a few GB on MPS.
TRANSLATE_BATCH_SIZE = 4

CONTEXT_WINDOW_CHUNKS = 2

GLOSSARY_MAX_SOURCE_CHARS = 60000

FINAL_QA_MAX_ATTEMPTS = 2          # total verification rounds for the assembled track

# Final-track verification (step_verify_final_track in vtlib/qa.py): the ASR pass
# over the finished dub stem must hear at least this fraction of the expected
# translation's words (coverage - the cut-off/dropped-dub detector) and reach this
# overall similarity (garbling that keeps the words). Below either, the run is
# flagged in the quality sidecar.
FINAL_TRACK_MIN_COVERAGE = 0.75
FINAL_TRACK_MIN_SIMILARITY = 0.55
# Per-unit word coverage below this marks a unit window failed even when its
# WER/CER pass: a whole-track pass can hide units whose words were partly
# lost (e.g. squeezed between neighbours), and repair needs the localization.
FINAL_TRACK_UNIT_MIN_COVERAGE = 0.6

# Demucs vocal separation
DEMUCS_MODEL = "mdx_extra"  # default model: MDX Extra challenge winner, great quality
# Wall-clock cap on the Demucs subprocess; a hung separation falls back to the
# original audio instead of blocking the run indefinitely.
DEMUCS_TIMEOUT_SECONDS = 3600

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


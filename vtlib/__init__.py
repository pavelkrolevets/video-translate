"""Voice-translate package: modules for ASR → translation → TTS → mux pipeline.

Main entry points:
    from vtlib import (
        step_transcribe, step_translate, step_synthesize,
        step_speech_qa, step_track_qa,
        build_full_track, blend_original_track,
        step_extract_audio, step_write_audio, step_write_timestamps,
        step_write_translated, step_write_subtitles, step_mux,
        probe_duration, probe_audio_stream_count,
        measure_audio_quality, normalize_loudness,
        log, run_cmd
    )
"""

# Import public API from submodules
from .config import *
from .util import log, run_cmd, model_dir_missing_files
from .text import *
from .chunking import (
    get_lang_chars_per_second,
    estimate_text_speech_rate,
    calculate_optimal_chunk_size,
    chunk_text,
)
from .media import step_extract_audio, probe_duration, probe_audio_stream_count, _measure_loudness, normalize_loudness, step_write_audio
from .metrics import measure_audio_quality
from .separate import separate_vocals, separate_vocals_fallback, get_demucs_model_info
from .diarize import (step_diarize, segments_to_speaker_map, assign_speaker_to_text,
                      start_diarization, finish_diarization, cancel_diarization, diarization_timeout)
from .translate import (step_translate, translate_full_context, classify_unit_fit,
                        _parse_numbered_translation, _generate, _backtranslate,
                        _retry_translation, _qa_gate, _load_translation_model, check_terminology)
from .tts import step_synthesize, _tts_generate, _synthesize_text, _load_tts_model, synthesize_units, trim_edges, calibrate_chars_per_second
from .asr import (step_transcribe, normalize_source_language, _transcribe_audio,
                  _word_timings_from_asr, _load_asr_model)
from .track import (build_full_track, _assemble_track, blend_original_track, _stretch_wav,
                    mix_dub_over_original, place_dub_units)
from .output import (step_write_timestamps, step_write_translated, step_write_subtitles,
                     step_write_unit_subtitles)
from .units import (Word, DubUnit, restore_punctuation, repair_word_timings, build_dub_units,
                    subtitle_cues, wrap_cue_lines)
from .mux import step_mux
from .qa import step_speech_qa, step_track_qa, step_verify_final_track

__all__ = [
    # Config and constants
    "PROJECT_ROOT", "MODELS_DIR", "ASR_MODEL_PATH", "TTS_MODEL_PATH", "TRANSLATE_MODEL_PATH",
    "FORCED_ALIGNER_MODEL_PATH", "BASE_TTS_MODEL_PATH",
    "DEFAULT_CHUNK_SIZE", "DEFAULT_SPEAKER", "DEFAULT_LANGUAGE", "DEFAULT_AUDIO_SR", "DEFAULT_TTS_SR",
    "DEFAULT_AAC_BITRATE", "ORIGINAL_BLEND_VOLUME", "SUBTITLE_LINE_MAX_CHARS", "SUBTITLE_LINES_PER_CUE",
    "BACKTRANSLATE_SIMILARITY_THRESHOLD", "FALLBACK_CHARS_PER_SECOND",
    "LANG_CHARS_PER_SECOND", "BUDGET_SAFETY_FACTOR",
    "FULL_CONTEXT_WINDOW_CHARS", "FULL_CONTEXT_MAX_NEW_TOKENS", "FULL_CONTEXT_TAIL_UNITS",
    "ALIGN_OVER_MARGIN",
    "EMBEDDING_MODEL_ID", "SPEECH_QA_MAX_ATTEMPTS", "SPEECH_QA_MIN_SIMILARITY",
    "LOUDNORM_TARGET_RANGE", "TEMPO_TOLERANCE", "TEMPO_MAX_SHIFT",
    "SEMANTIC_QA_THRESHOLD", "GLOSSARY_MAX_TERMS", "ASR_MAX_NEW_TOKENS", "LOUDNORM_PEAK_LIMIT_DBFS",
    "DIARIZATION_MIN_TIMEOUT", "DIARIZATION_TIMEOUT_PER_AUDIO_SECOND",
    "CONTEXT_WINDOW_CHUNKS", "GLOSSARY_MAX_SOURCE_CHARS", "FINAL_QA_MAX_ATTEMPTS",
    "DEMUCS_MODEL", "DIARIZATION_MODEL", "DIARIZATION_MODEL_DIARIZEN", "DIARIZATION_BACKEND",
    
    # Utilities
    "log", "run_cmd", "model_dir_missing_files",
    
    # Adaptive chunking
    "get_lang_chars_per_second", "estimate_text_speech_rate", "calculate_optimal_chunk_size", "chunk_text",
    
    # Media I/O
    "step_extract_audio", "probe_duration", "probe_audio_stream_count",
    "_measure_loudness", "normalize_loudness", "step_write_audio",
    
    # Vocal separation
    "separate_vocals", "separate_vocals_fallback", "get_demucs_model_info",
    
    # Speaker diarization
    "step_diarize", "segments_to_speaker_map", "assign_speaker_to_text",
    "start_diarization", "finish_diarization", "cancel_diarization", "diarization_timeout",
    
    # Audio quality metrics
    "measure_audio_quality",
    
    # Translation
    "step_translate", "translate_full_context", "classify_unit_fit",
    "_parse_numbered_translation", "_generate", "_backtranslate", "_retry_translation",
    "_qa_gate", "_load_translation_model", "check_terminology",
    
    # TTS synthesis
    "step_synthesize", "_tts_generate", "_synthesize_text", "_load_tts_model", "synthesize_units", "trim_edges",
    "calibrate_chars_per_second",
    
    # ASR transcription
    "step_transcribe", "normalize_source_language", "_transcribe_audio",
    "_word_timings_from_asr", "_load_asr_model",
    
    # Track assembly
    "build_full_track", "blend_original_track", "_assemble_track", "_stretch_wav",
    "mix_dub_over_original", "place_dub_units",
    
    # Output sidecars
    "step_write_timestamps", "step_write_translated", "step_write_subtitles", "step_write_unit_subtitles",

    # Dubbing units
    "Word", "DubUnit", "restore_punctuation", "repair_word_timings", "build_dub_units",
    "subtitle_cues", "wrap_cue_lines",
    
    # Muxing
    "step_mux",
    
    # QA loops
    "step_speech_qa", "step_track_qa", "step_verify_final_track",
]
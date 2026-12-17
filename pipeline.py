#!/usr/bin/env python3
"""Voice-translate an MKV video.

Pipeline: extract audio -> transcribe (Qwen3-ASR + forced aligner for word-level
timestamps) -> translate (Qwen3-4B) -> synthesize translated speech (Qwen3-TTS
CustomVoice) -> verify the synthesized audio with an ASR round-trip (re-translate
with feedback for chunks that don't match) -> place each chunk at its source segment
timing, blending the original audio underneath at 30% volume (full Russian voice
track) -> mux the translated track into a NEW file and make it the primary audio
track (original audio kept as a secondary, non-default track). The input file is
never modified.

Usage:
    python pipeline.py input.mkv [--output out.mkv] [--in-place] [--keep-temp]
                                  [--chunk-size 1200] [--speaker Uncle_Fu]
                                  [--language Russian] [--quiet]

By default the result is written to <input stem>.translated.mkv next to the input
file, which is left untouched. --output picks a different path; --in-place rewrites
the input file itself instead.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from vtlib import (
    # Config and constants
    ASR_MODEL_PATH, TTS_MODEL_PATH, TRANSLATE_MODEL_PATH, MODELS_DIR,
    FORCED_ALIGNER_MODEL_PATH, BASE_TTS_MODEL_PATH,
    DEFAULT_SPEAKER, DEFAULT_LANGUAGE,
    DEFAULT_AUDIO_SR, DEFAULT_TTS_SR, DEFAULT_AAC_BITRATE,
    ORIGINAL_BLEND_VOLUME, BACKTRANSLATE_SIMILARITY_THRESHOLD,
    FALLBACK_CHARS_PER_SECOND, LANG_CHARS_PER_SECOND,
    BUDGET_SAFETY_FACTOR, DEFAULT_MAX_BUDGET_RETRIES,
    EMBEDDING_MODEL_ID, SPEECH_QA_MAX_ATTEMPTS, SPEECH_QA_MIN_SIMILARITY,
    LOUDNORM_TARGET_RANGE, TEMPO_TOLERANCE, TEMPO_MAX_SHIFT,
    CONTEXT_WINDOW_CHUNKS, GLOSSARY_MAX_SOURCE_CHARS, FINAL_QA_MAX_ATTEMPTS,
    DEMUCS_MODEL, DIARIZATION_MODEL, DIARIZATION_BACKEND,
    
    # Utilities
    log, run_cmd,
    
    # Text processing
    split_text,
    
    # Adaptive chunking
    calculate_optimal_chunk_size,
    
    # Media I/O
    step_extract_audio, probe_duration, probe_audio_stream_count,
    _measure_loudness, normalize_loudness, step_write_audio,
    
    # Vocal separation
    separate_vocals,
    
    # Speaker diarization
    step_diarize,
    
    # Audio quality metrics
    measure_audio_quality,
    
    # Translation
    step_translate,
    
    # TTS synthesis
    step_synthesize,
    
    # ASR transcription
    step_transcribe,
    
    # Track assembly
    build_full_track, blend_original_track,
    
    # Output sidecars
    step_write_timestamps, step_write_translated, step_write_subtitles,
    
    # Muxing
    step_mux,
    
    # QA loops
    step_speech_qa, step_track_qa,
)

from qwen_asr import Qwen3ASRModel
from transformers import AutoTokenizer, AutoModelForCausalLM
from vtlib.text import split_text, chunk_time_ranges
from vtlib.translate import _load_translation_model, _generate, _free_embedding_model
from vtlib.asr import _load_asr_model, _word_timings_from_asr
from vtlib.tts import _load_tts_model, _synthesize_text
from vtlib.track import _assemble_track, _stretch_wav


def device_and_dtype(prefer: str = "auto"):
    """Pick the compute device and model dtype.

    `prefer` is one of "auto" | "mps" | "cuda" | "cpu".

    "auto" prefers the Apple GPU (the MPS backend, i.e. Metal-accelerated
    compute on Apple Silicon such as M-series Pro chips), then CUDA, then CPU.
    An explicit choice is validated against what this machine supports.
    """
    import torch
    if prefer != "auto":
        if prefer == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("--device mps was requested, but the MPS (Apple GPU) backend is not available")
        if prefer == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but no CUDA GPU was found")
        device = prefer
    elif torch.backends.mps.is_available():
        device = "mps"  # Apple Silicon GPU via Metal acceleration
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    return device, dtype


def _free_model(model):
    """Free a model from memory and clear the device cache."""
    if model is None:
        return
    del model
    import torch
    gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and torch.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def parse_args():
    p = argparse.ArgumentParser(
        description="Voice-translate an MKV video (ASR -> translate -> TTS -> mux)."
    )
    p.add_argument("input", type=Path, help="Input MKV video file")
    p.add_argument("--output", type=Path, default=None,
                   help="Output MKV path (default: <input stem>.translated.mkv next to the input, "
                        "leaving the input file untouched)")
    p.add_argument("--in-place", action="store_true",
                   help="Replace the input file with the muxed result (it is NOT modified by default)")
    p.add_argument("--keep-temp", action="store_true",
                   help="Keep the temp directory (do not delete on exit)")
    p.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE,
                   help=f"Max chars per translation chunk (default: {DEFAULT_CHUNK_SIZE})")
    p.add_argument("--no-qa", action="store_true",
                   help="Skip the QA gates (back-translation verification and the "
                         "ASR round-trip check of the synthesized audio) for faster runs")
    p.add_argument("--no-phrase-level", action="store_true",
                   help="Disable phrase-level synthesis (synthesize each chunk as one block)")
    p.add_argument("--no-tempo-match", action="store_true",
                   help="Do not adjust chunk tempo to follow the source segment timing "
                        "(play each chunk at its natural duration)")
    p.add_argument("--max-tempo-shift", type=float, default=TEMPO_MAX_SHIFT, metavar="FRACTION",
                   help=f"Max tempo shift (either direction) when matching source timing, "
                        f"as a fraction of natural speed (0.30 = at most 30%% faster or "
                        f"slower; 0 disables any stretch; default: {TEMPO_MAX_SHIFT})")
    p.add_argument("--speaker", type=str, default=DEFAULT_SPEAKER,
                   help=f"TTS speaker (default: {DEFAULT_SPEAKER}). Use 'Clone' to clone the voice "
                        "tone from the original track (requires the Base model).")
    p.add_argument("--language", type=str, default=DEFAULT_LANGUAGE,
                   help=f"TTS output language (default: {DEFAULT_LANGUAGE})")
    p.add_argument("--original-volume", type=float, default=ORIGINAL_BLEND_VOLUME * 100,
                   metavar="PERCENT",
                   help=f"Volume of the original audio mixed under the translation, in percent "
                        f"(0-100, 0 disables the blend; default: {ORIGINAL_BLEND_VOLUME * 100:.0f})")
    p.add_argument("--target-lufs", type=float, default=None, metavar="LUFS",
                   help="Target integrated loudness (LUFS) for the translated track. "
                        f"Default: auto-match the measured loudness of the original track "
                        f"(clamped to {LOUDNORM_TARGET_RANGE[0]:.0f}..{LOUDNORM_TARGET_RANGE[1]:.0f} LUFS)")
    p.add_argument("--translate-model", type=str, default=None,
                   help="Translation model: a subdirectory name under models/ or an absolute path. "
                        "Default: Qwen3-4B-Instruct-2507")
    p.add_argument("--embed-subtitles", action="store_true",
                   help="Embed translated subtitles (SRT) into the output video file")
    p.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto",
                   help="Compute device for the models: auto (default) prefers the Apple GPU "
                        "via the MPS/Metal backend; also accepts mps, cuda, or cpu")
    p.add_argument("--no-separate-vocals", action="store_true",
                   help="Disable vocal separation (use mixed audio directly for ASR). "
                        "By default, vocals are separated using Demucs for better accuracy.")
    p.add_argument("--demucs-model", type=str, default=DEMUCS_MODEL,
                   help=f"Demucs model for vocal separation (default: {DEMUCS_MODEL}). "
                        "Available: htdemucs, htdemucs_ft, htdemucs_6s, mdx_extra, mdx")
    p.add_argument("--no-diarize", action="store_true",
                   help="Disable speaker diarization (skip DiariZen; single-speaker output). "
                        "By default, speakers are detected using DiariZen for multi-speaker content.")
    p.add_argument("--num-speakers", type=int, default=None, metavar="N",
                   help="Number of speakers for diarization (default: auto-detect). "
                        "Only used when diarization is enabled.")
    p.add_argument("--diarization-backend", type=str, default=None,
                   choices=["diarizen"],
                   help="Diarization backend to use (default: diarizen). "
                        "diarizen: BUT Speech@FIT DiariZen toolkit (WavLM Large).")
    p.add_argument("--quiet", action="store_true",
                   help="Suppress progress output")
    args = p.parse_args()
    args.verbose = not args.quiet
    if args.max_tempo_shift < 0:
        p.error("--max-tempo-shift must be >= 0")
    if args.max_tempo_shift > 1.0:
        p.error("--max-tempo-shift must be <= 1.0 (100% tempo shift is never useful)")
    return args


def main() -> int:
    args = parse_args()
    verbose = args.verbose

    input_path: Path = args.input.resolve()
    if not input_path.exists():
        print(f"ERROR: input file not found: {input_path}", file=sys.stderr)
        return 2
    if not shutil.which("ffmpeg"):
        print("ERROR: ffmpeg not found on PATH", file=sys.stderr)
        return 2

    if args.output:
        output_path = args.output.expanduser()
        if not output_path.is_absolute():
            # Relative --output resolves against the input file's directory.
            output_path = (input_path.parent / output_path).resolve()
        # Ensure the output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)
    elif args.in_place:
        # Explicit opt-in: replace the input file with the muxed result.
        output_path = input_path
    else:
        # Default: write next to the input, leaving the input file untouched.
        output_path = input_path.with_name(input_path.stem + ".translated.mkv")

    try:
        device, dtype = device_and_dtype(args.device)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    log(f"Device: {device} | dtype: {dtype}", verbose)
    log(f"Input: {input_path}", verbose)
    log(f"Output: {output_path}", verbose)

    # Resolve the translation model: --translate-model can be a subdirectory name
    # under models/ or an absolute/relative path. Default: Qwen3-4B-Instruct-2507.
    if args.translate_model:
        tm = Path(args.translate_model).expanduser()
        if not tm.is_absolute():
            tm = (MODELS_DIR / tm).resolve()
        if not (tm / "config.json").exists():
            print(f"ERROR: translation model not found at: {tm}", file=sys.stderr)
            return 2
        translate_model_path = tm
    else:
        translate_model_path = TRANSLATE_MODEL_PATH
    log(f"Translation model: {translate_model_path.name}", verbose)

    # --- temp dir ---------------------------------------------------------
    temp_dir = Path(tempfile.mkdtemp(prefix="qwen3_asr_tss_"))
    log(f"Temp dir: {temp_dir}", verbose)

    try:
        # --- Stage 1: Audio extraction + vocal separation + diarization + ASR ---
        log("Stage 1: Extracting audio and transcribing ...", verbose)
        audio_path = step_extract_audio(input_path, temp_dir, verbose)
        
        # Separate vocals from accompaniment for better ASR accuracy (unless disabled)
        if not args.no_separate_vocals:
            log("  Separating vocals using Demucs...", verbose)
            try:
                vocals_path, accompaniment_path = separate_vocals(
                    audio_path, temp_dir / "separated",
                    model=args.demucs_model,
                    verbose=verbose
                )
                # Use the separated vocals for ASR
                audio_path = vocals_path
                log(f"  Using vocals file for transcription", verbose)
            except Exception as e:
                log(f"  WARNING: Vocal separation failed: {e}", verbose)
                log(f"  Falling back to original audio", verbose)
        
        # Speaker diarization (unless disabled)
        speaker_segments: list[tuple[float, float, str]] = []
        if not args.no_diarize:
            backend = args.diarization_backend or DIARIZATION_BACKEND
            log(f"  Performing speaker diarization ({backend})...", verbose)
            try:
                speaker_segments = step_diarize(audio_path, verbose=verbose, num_speakers=args.num_speakers, backend=backend)
                log(f"  Diarization identified {len(set(s for _, _, s in speaker_segments))} speaker(s)", verbose)
                # If no segments found, it's a single speaker (or monologue)
                if not speaker_segments:
                    log("  No speaker segments found, using single speaker mode", verbose)
            except Exception as e:
                log(f"  WARNING: Diarization failed: {e}", verbose)
                log(f"  Falling back to single speaker mode", verbose)
                speaker_segments = []
        
        # Load ASR model
        asr_model = Qwen3ASRModel.from_pretrained(
            str(ASR_MODEL_PATH),
            forced_aligner=str(FORCED_ALIGNER_MODEL_PATH),
            forced_aligner_kwargs={"device_map": device, "dtype": dtype},
            device_map=device,
            dtype=dtype,
        )
        log(f"  ASR model on: {asr_model.device}", verbose)
        
        # Transcribe
        asr_result = step_transcribe(asr_model, audio_path, verbose)
        source_text = asr_result.text
        source_language = asr_result.language or "en"
        if not source_text.strip():
            log("ASR produced empty text — nothing to translate.", verbose)
            return 1
        
        # Free the ASR model before loading the translation model.
        log("  Freeing ASR model ...", verbose)
        _free_model(asr_model)
        del asr_model
        
        # --- Stage 2: Translation ---------------------------------------------
        log("Stage 2: Chunking and translating ...", verbose)
        
        # Extract word-level timings from ASR result for pause-aware chunking
        word_timings = _word_timings_from_asr(asr_result)
        
        # Calculate optimal chunk size based on language and timing
        # Use adaptive chunking to maximize chunk size while ensuring timing constraints
        target_lang = args.language
        optimal_chunk_size = calculate_optimal_chunk_size(
            source_text,
            target_lang,
            max_time=0.0,  # No time constraint, use base size
            base_chunk_size=1200,  # Default base chunk size
            security_factor=0.9
        )
        log(f"  Using adaptive chunk size: {optimal_chunk_size} chars", verbose)
        
        chunks = split_text(source_text, optimal_chunk_size, word_timings if word_timings else None)
        log(f"  Split into {len(chunks)} chunk(s)", verbose)
        
        # Map each chunk to its source time range (word-level timestamps)
        chunk_ranges = chunk_time_ranges(source_text, word_timings, chunks)
        for i, (start, end) in enumerate(chunk_ranges):
            log(f"  [{i+1}/{len(chunk_ranges)}] source segment {start:.2f}s -> {end:.2f}s", verbose)
        
        # Load translation model
        trans_tok = AutoTokenizer.from_pretrained(str(translate_model_path))
        trans_model = AutoModelForCausalLM.from_pretrained(
            str(translate_model_path), dtype=dtype, device_map=device
        )
        log(f"  Translation model on: {trans_model.device}", verbose)
        
        # Translate chunks
        translated, brief = step_translate(trans_model, trans_tok, chunks, device, verbose, skip_qa=args.no_qa,
                                    source_lang=source_language, target_lang=args.language,
                                    chunk_ranges=chunk_ranges)
        
        # Free the translation model and embedding model before Stage 3 (speech QA loads models
        # itself, one at a time, to stay within the MPS memory budget).
        log("  Freeing translation model ...", verbose)
        _free_model(trans_model)
        del trans_tok
        _free_embedding_model()
        
        # --- Stage 3: TTS synthesis + speech QA ----------------------------------
        log("Stage 3: Synthesizing translated speech ...", verbose)
        is_clone = str(args.speaker).strip().lower() == "clone"
        ref_audio = str(audio_path) if is_clone else None
        
        if args.no_qa:
            # Load TTS model and synthesize per chunk (phrase-level or chunk-level).
            tts_model = _load_tts_model(TTS_MODEL_PATH, BASE_TTS_MODEL_PATH, args.speaker,
                                        device, dtype, verbose)
            if tts_model is None:
                raise RuntimeError("could not load TTS model")
            if is_clone:
                log("  Voice-clone mode: using Qwen3-TTS Base model.", verbose)
            log(f"  TTS model on: {tts_model.device}", verbose)
            chunk_audios = step_synthesize(tts_model, translated, args.speaker, args.language, verbose,
                                           ref_audio=ref_audio,
                                           use_phrase_level=not args.no_phrase_level)
            log("  Freeing TTS model ...", verbose)
            _free_model(tts_model)
            del tts_model
        else:
            # Synthesize + verify each chunk with an ASR round-trip; chunks that are
            # misheard are re-translated with feedback and re-synthesized. Models are
            # loaded and freed one at a time inside the QA loop.
            translated, chunk_audios, kept_idx = step_speech_qa(
                translated, chunks, (source_language, args.language),
                args.speaker, ref_audio,
                translate_model_path, ASR_MODEL_PATH,
                (TTS_MODEL_PATH, BASE_TTS_MODEL_PATH),
                device, dtype, verbose,
                brief=brief,
            )
            # QA may drop chunks that produced no audio; keep the source chunks,
            # timings, and sidecars aligned with the surviving chunks.
            chunks = [chunks[i] for i in kept_idx]
            chunk_ranges = [chunk_ranges[i] for i in kept_idx]
        
        # --- Stage 4: Assemble and mux -----------------------------------------
        log("Stage 4: Assembling final track ...", verbose)

        video_duration = probe_duration(input_path)
        total_duration = max(video_duration, (chunk_ranges[-1][1] if chunk_ranges else 0.0))
        log(f"  video duration: {video_duration:.2f}s | total track: {total_duration:.2f}s", verbose)
        
        # Place the synthesized chunks on the timeline, following the source segment
        # timing with a clamped tempo shift (disable with --no-tempo-match).
        tempo_match = not args.no_tempo_match
        full_wav, sr = _assemble_track(chunk_audios, translated, chunk_ranges,
                                        total_duration, verbose,
                                        tempo_match=tempo_match,
                                        max_tempo_shift=args.max_tempo_shift)

        # Verify the assembled track with an ASR round-trip before it is mixed under
        # the original audio: chunks that don't match are re-translated with
        # feedback, re-synthesized, and the track is rebuilt. This is the last
        # chance to fix the translation before it goes out.
        if not args.no_qa:
            (full_wav, sr, translated, chunk_ranges, all_passed) = step_track_qa(
                full_wav, sr, chunk_audios, translated, chunks, chunk_ranges,
                (source_language, args.language), args.speaker, ref_audio,
                total_duration,
                not args.no_phrase_level, translate_model_path, ASR_MODEL_PATH,
                (TTS_MODEL_PATH, BASE_TTS_MODEL_PATH), device, dtype, verbose, brief,
                tempo_match=tempo_match, max_tempo_shift=args.max_tempo_shift,
            )
            if not all_passed:
                log("  WARNING: track QA could not verify all chunks; using best effort",
                    verbose)

        # Blend the original audio underneath the translated track
        full_wav = blend_original_track(full_wav, sr, audio_path,
                                        volume=max(0.0, args.original_volume) / 100.0,
                                        verbose=verbose)
        
        # Measure audio quality metrics (peak, RMS, clipping, etc.) and warn if suspicious.
        quality_metrics = measure_audio_quality(full_wav, sr, verbose)
        log(f"  Audio quality: peak={quality_metrics['peak_dbfs']:.1f} dBFS, "
            f"RMS={quality_metrics['rms_dbfs']:.1f} dBFS, "
            f"crest={quality_metrics['crest_factor_db']:.1f} dB, "
            f"clipping={quality_metrics['clipping_rate']:.2%}", verbose)

        # Write audio
        translated_wav = temp_dir / "translated.wav"
        step_write_audio(full_wav, sr, translated_wav, verbose)
        
        # Loudness normalization: match the source dialogue loudness (EBU R128).
        # Target is the measured integrated loudness of the original track, clamped
        # to a sane range; override with --target-lufs.
        target_lufs = args.target_lufs
        if target_lufs is None:
            measured_orig = _measure_loudness(audio_path)
            if measured_orig and "input_i" in measured_orig:
                target_lufs = float(measured_orig["input_i"])
        if target_lufs is not None:
            target_lufs = max(LOUDNORM_TARGET_RANGE[0], min(LOUDNORM_TARGET_RANGE[1], target_lufs))
            log(f"Normalizing loudness to {target_lufs:.1f} LUFS (source dialogue level) ...", verbose)
            if normalize_loudness(translated_wav, target_lufs, sr, verbose):
                log(f"  loudness normalization applied", verbose)

        # Write quality metrics sidecar (JSON) next to the output.
        quality_path = output_path.parent / (output_path.stem + ".quality.json")
        quality_path.write_text(json.dumps(quality_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"Wrote quality metrics: {quality_path}", verbose)
        
        # Write timestamps sidecar
        step_write_timestamps(asr_result, output_path, verbose, speaker_segments=speaker_segments)
        
        # Write translated-text sidecar (for subtitles)
        step_write_translated(translated, chunk_ranges, output_path, args.language, verbose)
        
        # Write SRT subtitles if requested
        subtitle_path = None
        if args.embed_subtitles:
            subtitle_path = step_write_subtitles(translated, chunk_ranges, output_path, args.language, verbose)
        
        # Mux
        step_mux(input_path, translated_wav, output_path, temp_dir, source_language, args.language, verbose, subtitle_path)
        
        # Final cleanup
        log("Done.", verbose)
        return 0
    finally:
        if args.keep_temp:
            log(f"Keeping temp dir: {temp_dir}", verbose)
        else:
            shutil.rmtree(temp_dir, ignore_errors=True)
            log("Temp dir removed.", verbose)


if __name__ == "__main__":
    sys.exit(main())

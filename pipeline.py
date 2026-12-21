#!/usr/bin/env python3
"""Voice-translate an MKV video.

Pipeline: extract audio -> transcribe (Qwen3-ASR + forced aligner for word-level
timestamps) -> translate (Qwen3-4B) -> synthesize translated speech (Qwen3-TTS
CustomVoice) -> verify the synthesized audio with an ASR round-trip (re-translate
with feedback for chunks that don't match) -> place each chunk at its source segment
timing and mix it over the original soundtrack (dub loudness-matched to the original
dialogue, separated music/effects kept at full level, original voice ~10 dB under the
dub by default) -> mux the translated track into a NEW file and make it the primary audio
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
import shutil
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
    DEFAULT_AUDIO_SR, ORIGINAL_BLEND_VOLUME, BUDGET_SAFETY_FACTOR,
    LOUDNORM_TARGET_RANGE, TEMPO_MAX_SHIFT,
    DEMUCS_MODEL, DIARIZATION_BACKEND, ASR_MAX_NEW_TOKENS,
    PER_SPEAKER_VOICES, ORIGINAL_DUCK_DEPTH,

    # Utilities
    log,

    # Media I/O
    step_extract_audio, probe_duration,
    _measure_loudness, normalize_loudness, step_write_audio,

    # Vocal separation
    separate_vocals,

    # Speaker diarization (runs in the background)
    start_diarization, finish_diarization, cancel_diarization, diarization_timeout,

    # Audio quality metrics
    measure_audio_quality,

    # Translation
    step_translate,

    # ASR transcription
    step_transcribe,

    # Track assembly
    mix_dub_over_original,

    # Output sidecars
    step_write_timestamps, step_write_translated,

    # Muxing
    step_mux,

    # QA loops
    step_speech_qa, step_track_qa, step_verify_final_track,

    # TTS helpers (rate calibration for slot capacities)
    _load_tts_model, calibrate_chars_per_second,
)

from qwen_asr import Qwen3ASRModel
from transformers import AutoTokenizer, AutoModelForCausalLM
from vtlib.translate import _free_embedding_model
from vtlib.track import place_dub_units, _read_mono
from vtlib.text import _chars_per_second
from vtlib.units import restore_punctuation, repair_word_timings, build_dub_units
from vtlib.output import step_write_unit_subtitles
from vtlib.config import PLACEMENT_GAP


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


def _free_model():
    """Release device memory after the caller dropped its model references.

    `del model` inside a function only removes the function's own reference, so
    callers `del` their variables first; this then collects them and empties the
    device cache, so the next stage's model has the memory.
    """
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
    p.add_argument("--no-qa", action="store_true",
                   help="Skip the QA gates (back-translation verification, the ASR "
                        "round-trip checks of the synthesized audio, and the final "
                        "translated-track verification) for faster runs")
    p.add_argument("--no-phrase-level", action="store_true",
                   help="Disable phrase-level synthesis (synthesize each chunk as one block)")
    p.add_argument("--no-full-context", action="store_true",
                   help="Translate chunk by chunk (legacy path) instead of translating the "
                        "whole transcript in context windows and splitting it back per chunk")
    p.add_argument("--no-tempo-match", action="store_true",
                   help="Do not time-stretch the dub to follow the source timing. Default: "
                        "tempo matching - a unit that does not fit its slot is stretched "
                        "(pitch-preserved, up to --max-tempo-shift) instead of pushing later "
                        "units off their source timing.")
    p.add_argument("--max-tempo-shift", type=float, default=TEMPO_MAX_SHIFT, metavar="FRACTION",
                   help=f"Max speed-up of a dub unit to fit its time slot, as a fraction of "
                        f"natural speed (0.30 = at most 30%% faster; a unit shorter than its "
                        f"slot is never slowed down - the silence in the slot is the pause; "
                        f"default: {TEMPO_MAX_SHIFT})")
    p.add_argument("--speaker", type=str, default=DEFAULT_SPEAKER,
                   help=f"TTS speaker (default: {DEFAULT_SPEAKER}). Use 'Clone' to clone the voice "
                        "tone from the original track (requires the Base model).")
    p.add_argument("--language", type=str, default=DEFAULT_LANGUAGE,
                   help=f"TTS output language (default: {DEFAULT_LANGUAGE})")
    p.add_argument("--original-volume", type=float, default=ORIGINAL_BLEND_VOLUME * 100,
                   metavar="PERCENT",
                   help=f"Level of the original voice under the dub, in percent of its own level "
                        f"once the dub is loudness-matched to it (30 = ~10 dB under the dub; 0 "
                        f"removes it; default: {ORIGINAL_BLEND_VOLUME * 100:.0f}). The separated "
                        f"background (music/effects) always stays at its original level.")
    p.add_argument("--glossary", type=Path, default=None, metavar="FILE",
                   help="JSON object of terms to pin in every translation prompt, e.g. "
                        "{\"lighthouse\": \"маяк\"}; overrides the auto-built glossary")
    p.add_argument("--target-lufs", type=float, default=None, metavar="LUFS",
                   help="Target integrated loudness (LUFS) for the translated track. "
                        f"Default: auto-match the measured loudness of the original track "
                        f"(clamped to {LOUDNORM_TARGET_RANGE[0]:.0f}..{LOUDNORM_TARGET_RANGE[1]:.0f} LUFS)")
    p.add_argument("--translate-model", type=str, default=None,
                    help="Translation model: a subdirectory name under models/ or an absolute path. "
                         "Default: Qwen3-8B")
    p.add_argument("--no-subtitles", action="store_true",
                   help="Do not embed translated subtitles (SRT) into the output video "
                        "file. Subtitles are embedded by default.")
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
    p.add_argument("--per-speaker-voices", action="store_true",
                    help="Assign a different TTS voice to each diarized speaker (named-speaker "
                         "mode only). Waits for the background diarization before synthesis, "
                         "which adds its remaining wall-clock time to the run.")
    p.add_argument("--calibrate-tts-rate", action="store_true",
                   help="Measure the TTS speaker's actual chars/sec on a probe line before "
                        "translating, and use it for the per-unit slot capacities instead "
                        "of the static per-language estimate. Adds one model load/synthesis "
                        "cycle.")
    p.add_argument("--no-duck", action="store_true",
                    help="Do not duck the original voice under the dub (by default the "
                         "separated original voice is scaled down while the dub plays, so the "
                         "two voices do not stack at the same moments).")
    p.add_argument("--quiet", action="store_true",
                    help="Suppress progress output")
    args = p.parse_args()
    args.verbose = not args.quiet
    if args.max_tempo_shift < 0:
        p.error("--max-tempo-shift must be >= 0")
    if args.max_tempo_shift > 1.0:
        p.error("--max-tempo-shift must be <= 1.0 (100% tempo shift is never useful)")
    return args


def _silence_noisy_loggers():
    """Keep transformers' per-call warnings (pad_token_id, generation flags, model
    config notices) out of the pipeline log; they are noise, not signal."""
    import logging
    import os
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    for name in ("transformers", "transformers.modeling_utils", "transformers.generation.utils"):
        logging.getLogger(name).setLevel(logging.ERROR)


def _assign_voices_to_units(units, speaker_segments: list[tuple[float, float, str]],
                            default_speaker: str, verbose: bool) -> list[str]:
    """Map each dubbing unit to a TTS voice based on which diarized speaker covers it.

    Each unit gets the speaker of the diarization segment it overlaps most; speaker
    clusters are assigned distinct voices from config.PER_SPEAKER_VOICES (the run's
    --speaker first). Units with no overlapping segment keep the default voice.
    """
    voices = [default_speaker] + [v for v in PER_SPEAKER_VOICES if v != default_speaker]
    cluster_voice: dict[str, str] = {}
    out: list[str] = []
    for u in units:
        best_spk, best_overlap = None, 0.0
        for s, e, spk in speaker_segments:
            ov = min(u.end, e) - max(u.start, s)
            if ov > best_overlap:
                best_overlap, best_spk = ov, spk
        if best_spk is None or best_overlap <= 0:
            out.append(default_speaker)
            continue
        if best_spk not in cluster_voice:
            cluster_voice[best_spk] = voices[len(cluster_voice) % len(voices)]
        out.append(cluster_voice[best_spk])
    log(f"  Per-speaker voices: " + ", ".join(
        f"{spk} -> {v}" for spk, v in sorted(cluster_voice.items())), verbose)
    return out


def main() -> int:
    args = parse_args()
    verbose = args.verbose
    _silence_noisy_loggers()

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
    # under models/ or an absolute/relative path. Default: Qwen3-8B.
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

    # Optional user glossary (--glossary FILE): {"source term": "target term", ...}
    user_glossary: dict[str, str] = {}
    if args.glossary:
        try:
            data = json.loads(args.glossary.expanduser().read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("expected a JSON object of {\"source term\": \"translation\"}")
            user_glossary = {str(k): str(v) for k, v in data.items() if str(k).strip() and str(v).strip()}
        except (OSError, ValueError) as exc:
            print(f"ERROR: could not read --glossary {args.glossary}: {exc}", file=sys.stderr)
            return 2
        log(f"User glossary: {len(user_glossary)} term(s) from {args.glossary}", verbose)

    # --- temp dir ---------------------------------------------------------
    temp_dir = Path(tempfile.mkdtemp(prefix="qwen3_asr_tss_"))
    log(f"Temp dir: {temp_dir}", verbose)
    diar_job = None  # background speaker diarization (collected before the sidecars)

    try:
        # --- Stage 1: Audio extraction + vocal separation + diarization + ASR ---
        log("Stage 1: Extracting audio and transcribing ...", verbose)
        original_audio_path = step_extract_audio(input_path, temp_dir, verbose)
        audio_path = original_audio_path     # voice track: ASR, diarization, clone reference
        background_path: Path | None = None  # music/effects stem kept under the dub

        # Separate vocals from accompaniment for better ASR accuracy (unless disabled)
        if not args.no_separate_vocals:
            log("  Separating vocals using Demucs...", verbose)
            try:
                vocals_path, accompaniment_path = separate_vocals(
                    audio_path, temp_dir / "separated",
                    model=args.demucs_model,
                    verbose=verbose
                )
                # Use the separated vocals for ASR; keep the accompaniment for the final mix
                audio_path = vocals_path
                background_path = accompaniment_path
                log(f"  Using vocals file for transcription", verbose)
            except Exception as e:
                log(f"  WARNING: Vocal separation failed: {e}", verbose)
                log(f"  Falling back to original audio", verbose)

        # Speaker diarization (unless disabled). DiariZen runs on CPU and its result only
        # feeds the timestamps sidecar, so it runs in the background while ASR, translation
        # and TTS use the GPU; it is collected before the sidecars are written.
        if not args.no_diarize:
            backend = args.diarization_backend or DIARIZATION_BACKEND
            log(f"  Performing speaker diarization ({backend}) in the background ...", verbose)
            try:
                diar_job = start_diarization(
                    audio_path, num_speakers=args.num_speakers, backend=backend,
                    work_dir=temp_dir / "diarize",
                    timeout=diarization_timeout(probe_duration(input_path)), verbose=verbose)
            except Exception as e:
                log(f"  WARNING: Diarization failed to start: {e}", verbose)
                log(f"  Falling back to single speaker mode", verbose)
                diar_job = None

        # Load ASR model. max_new_tokens caps the transcript of each <=180 s chunk; the
        # library default (512) silently drops the end of a chunk of continuous speech.
        asr_model = Qwen3ASRModel.from_pretrained(
            str(ASR_MODEL_PATH),
            forced_aligner=str(FORCED_ALIGNER_MODEL_PATH),
            forced_aligner_kwargs={"device_map": device, "dtype": dtype},
            device_map=device,
            dtype=dtype,
            max_new_tokens=ASR_MAX_NEW_TOKENS,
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
        del asr_model
        _free_model()
        
        # --- Stage 2: Dubbing units + translation --------------------------------
        log("Stage 2: Chunking and translating ...", verbose)
        video_duration = probe_duration(input_path)

        # Dubbing units are whole sentences. The aligner drops punctuation, so it is
        # restored from the ASR text; collapsed word timings (zero-length runs) are
        # repaired against the voice track; then words are grouped into sentences,
        # long ones split at a clause/pause and tiny ones merged into a neighbour.
        items = asr_result.time_stamps.items if asr_result.time_stamps is not None else []
        words = restore_punctuation(source_text, items)
        try:
            voice_16k = _read_mono(Path(audio_path), DEFAULT_AUDIO_SR)
        except Exception as e:
            log(f"  WARNING: could not read the voice track for timing repair ({e})", verbose)
            voice_16k = None
        words, n_repaired = repair_word_timings(words, voice_16k, DEFAULT_AUDIO_SR)
        del voice_16k
        units = build_dub_units(words, source_text, video_duration)
        if not units:
            log("ASR produced no aligned words — nothing to translate.", verbose)
            return 1
        log(f"  {len(words)} aligned word(s), "
            f"{sum(1 for w in words if w.boundary != 'none')} punctuation mark(s) restored, "
            f"{n_repaired} collapsed timing run(s) repaired", verbose)
        log(f"  Split into {len(units)} dubbing unit(s) (sentences; mean "
            f"{np.mean([u.window for u in units]):.1f}s)", verbose)
        for i, u in enumerate(units):
            log(f"  [{i+1}/{len(units)}] source segment {u.start:.2f}s -> {u.end:.2f}s "
                f"(slot {u.next_start - u.start:.2f}s)", verbose)

        chunks = [u.text for u in units]
        chunk_ranges = [(u.start, u.end) for u in units]
        # Each unit's dub may play until the next unit starts.
        slots = [max(0.3, u.next_start - u.start - PLACEMENT_GAP) for u in units]
        max_shift = args.max_tempo_shift if not args.no_tempo_match else 0.0
        is_clone = str(args.speaker).strip().lower() == "clone"

        # Optional: measure the TTS speaker's real chars/sec on a probe line so the slot
        # capacities reflect the voice that will speak the lines (adds one TTS load/
        # synthesis cycle).
        measured_rate: float | None = None
        if args.calibrate_tts_rate and not is_clone:
            log("  Calibrating TTS speaking rate ...", verbose)
            cal_model = _load_tts_model(TTS_MODEL_PATH, BASE_TTS_MODEL_PATH, args.speaker,
                                        device, dtype, verbose)
            if cal_model is not None:
                measured_rate = calibrate_chars_per_second(cal_model, args.speaker,
                                                           args.language, verbose)
                del cal_model
                _free_model()

        # Per-unit slot capacity: the chars the voice can say in the slot at its natural
        # pace. Translations longer than the capacity are never rewritten - placement
        # speeds them up (up to 1 + max_shift) and pushes if needed; units beyond the
        # ceiling (classify_unit_fit: "suspect") are re-translated on their own as a
        # window-bleed check.
        rate_base = measured_rate if measured_rate else _chars_per_second(args.language)
        capacities = [max(20.0, s * rate_base * BUDGET_SAFETY_FACTOR) for s in slots]

        # Load translation model
        trans_tok = AutoTokenizer.from_pretrained(str(translate_model_path))
        trans_model = AutoModelForCausalLM.from_pretrained(
            str(translate_model_path), dtype=dtype, device_map=device
        )
        log(f"  Translation model on: {trans_model.device}", verbose)
        
        # Translate chunks (full-context by default; --no-full-context for the legacy
        # per-chunk path)
        translated, brief, translate_info = step_translate(
            trans_model, trans_tok, chunks, device, verbose, skip_qa=args.no_qa,
            source_lang=source_language, target_lang=args.language,
            user_glossary=user_glossary, capacities=capacities,
            max_tempo_shift=max_shift,
            mode="per_chunk" if args.no_full_context else "full_context")
        
        # Free the translation model and embedding model before Stage 3 (speech QA loads models
        # itself, one at a time, to stay within the MPS memory budget).
        log("  Freeing translation model ...", verbose)
        del trans_model, trans_tok
        _free_embedding_model()
        _free_model()
        
        # --- Stage 3: TTS synthesis + speech QA ----------------------------------
        log("Stage 3: Synthesizing translated speech ...", verbose)
        ref_audio = str(audio_path) if is_clone else None
        
        if is_clone:
            log("  Voice-clone mode: using Qwen3-TTS Base model.", verbose)

        # Per-speaker voices: wait for the background diarization and map each detected
        # speaker onto a distinct TTS voice. Only named-speaker mode; the diarization
        # result is reused for the timestamps sidecar later.
        speaker_segments: list[tuple[float, float, str]] = []
        unit_speakers: list[str] | None = None
        if args.per_speaker_voices and not is_clone:
            if diar_job is not None:
                log("  Waiting for diarization to assign per-speaker voices ...", verbose)
                try:
                    speaker_segments = finish_diarization(diar_job, verbose)
                except Exception as e:
                    log(f"  WARNING: diarization failed ({e}); using a single voice", verbose)
                    speaker_segments = []
                diar_job = None
            else:
                log("  --per-speaker-voices: diarization unavailable; using a single voice", verbose)
            cluster_count = len({s for _, _, s in speaker_segments})
            if cluster_count > 1:
                unit_speakers = _assign_voices_to_units(units, speaker_segments, args.speaker, verbose)
            else:
                log("  Fewer than 2 speaker clusters detected; using a single voice", verbose)

        # Synthesize every unit and measure it against its slot: a unit that does not fit
        # is re-synthesized at a fast pace and, if still too long, gets one more rendition;
        # residual overflow is left to placement tempo/push (the text is never rewritten).
        # Unless --no-qa, each unit is also verified with an ASR round-trip
        # (misheard units are re-translated with feedback). Models are loaded and freed
        # one at a time inside the loop.
        translated, chunk_audios, kept_idx, unit_meta = step_speech_qa(
            translated, chunks, (source_language, args.language),
            args.speaker, ref_audio,
            translate_model_path, ASR_MODEL_PATH,
            (TTS_MODEL_PATH, BASE_TTS_MODEL_PATH),
            device, dtype, verbose,
            brief=brief,
            slots=slots,
            verify=not args.no_qa,
            phrase_level=not args.no_phrase_level,
            max_tempo_shift=max_shift,
            unit_speakers=unit_speakers,
        )
        # Units that produced no audio are dropped; keep everything else aligned.
        units = [units[i] for i in kept_idx]
        chunks = [chunks[i] for i in kept_idx]
        chunk_ranges = [chunk_ranges[i] for i in kept_idx]
        slots = [slots[i] for i in kept_idx]
        if unit_speakers:
            unit_speakers = [unit_speakers[i] for i in kept_idx]

        # --- Stage 4: Assemble and mux -----------------------------------------
        log("Stage 4: Assembling final track ...", verbose)

        total_duration = max(video_duration, (chunk_ranges[-1][1] if chunk_ranges else 0.0))
        log(f"  video duration: {video_duration:.2f}s | total track: {total_duration:.2f}s", verbose)

        # Place the units on the timeline at their source start; a unit never
        # overwrites another (a late one pushes the next). Tempo matching is on by
        # default: a unit that does not fit its slot is stretched (pitch-preserved)
        # to follow the source pacing; --no-tempo-match plays natural speed.
        tempo_match = not args.no_tempo_match
        unit_starts = [u.start for u in units]
        unit_ends = [u.end for u in units]
        unit_next = [units[k + 1].start if k + 1 < len(units) else total_duration
                     for k in range(len(units))]

        def assemble(audios):
            return place_dub_units(audios, unit_starts, unit_ends, unit_next, total_duration,
                                   verbose, tempo_match=tempo_match,
                                   max_tempo_shift=args.max_tempo_shift)

        full_wav, sr, placements = assemble(chunk_audios)

        # Verify the assembled track with an ASR round-trip where each unit actually
        # plays: units that don't match are re-translated with feedback (no longer than
        # before), re-synthesized, and the track is rebuilt. This is the last chance to
        # fix the translation before it goes out.
        if not args.no_qa:
            (full_wav, sr, translated, placements, all_passed) = step_track_qa(
                full_wav, sr, chunk_audios, translated, chunks, placements,
                (source_language, args.language), args.speaker, ref_audio, assemble,
                translate_model_path, ASR_MODEL_PATH,
                (TTS_MODEL_PATH, BASE_TTS_MODEL_PATH), device, dtype, verbose, brief,
                fast_flags=[bool(m and m.get("fast")) for m in unit_meta],
                phrase_level=not args.no_phrase_level,
                slots=slots, max_tempo_shift=max_shift,
                unit_speakers=unit_speakers,
            )
            if not all_passed:
                log("  WARNING: track QA could not verify all chunks; using best effort",
                    verbose)

        # Mix the dub over the original soundtrack: the dub is loudness-matched to the
        # original dialogue, the separated background (music/effects) stays at full
        # level, and the original voice sits --original-volume under the dub (ducked
        # while the dub plays unless --no-duck).
        full_wav, dub_wav, bed_wav = mix_dub_over_original(
            full_wav, sr, audio_path, background_path,
            voice_volume=max(0.0, args.original_volume) / 100.0,
            work_dir=temp_dir, verbose=verbose,
            duck_depth=0.0 if args.no_duck else ORIGINAL_DUCK_DEPTH)

        # Final ASR gate over the finished translated track (the dry, level-matched
        # dub stem - no original-voice bed underneath to confuse the ASR): whole-
        # track coverage catches cut-off/dropped dubbing (fast source speech), and
        # per-unit windows localize a failure. Read-only - repairs already happened
        # in the QA loops above; the report goes into the quality sidecar.
        final_verification = None
        if not args.no_qa:
            final_verification = step_verify_final_track(
                dub_wav, sr, translated, placements,
                (source_language, args.language), ASR_MODEL_PATH, device, dtype, verbose)

        if args.keep_temp:
            # Stems for inspection / tests/eval_speech_rate.py --temp-dir (same scale as the mix).
            step_write_audio(dub_wav, sr, temp_dir / "dub.wav", False, subtype="FLOAT")
            step_write_audio(bed_wav, sr, temp_dir / "bed.wav", False, subtype="FLOAT")
        del dub_wav, bed_wav

        # Write audio as float: peaks above full scale must survive until the limiter.
        translated_wav = temp_dir / "translated.wav"
        step_write_audio(full_wav, sr, translated_wav, verbose, subtype="FLOAT")

        # Loudness normalization: match the original soundtrack's loudness (EBU R128),
        # clamped to a sane range; override with --target-lufs. The limiter inside
        # normalize_loudness keeps peaks below full scale, so it also runs (at the mix's
        # own loudness) when the original cannot be measured.
        target_lufs = args.target_lufs
        if target_lufs is None:
            measured_orig = _measure_loudness(original_audio_path)
            if measured_orig and "input_i" in measured_orig:
                target_lufs = float(measured_orig["input_i"])
        if target_lufs is None:
            measured_mix = _measure_loudness(translated_wav)
            if measured_mix and "input_i" in measured_mix:
                target_lufs = float(measured_mix["input_i"])
        if target_lufs is not None:
            target_lufs = max(LOUDNORM_TARGET_RANGE[0], min(LOUDNORM_TARGET_RANGE[1], target_lufs))
            log(f"Normalizing loudness to {target_lufs:.1f} LUFS (original soundtrack level) ...", verbose)
            if normalize_loudness(translated_wav, target_lufs, sr, verbose):
                log(f"  loudness normalization applied", verbose)
        else:
            log("  WARNING: loudness could not be measured; track left unnormalized", verbose)

        # Measure audio quality on the final track (what goes into the MKV) and warn if suspicious.
        final_wav, final_sr = sf.read(str(translated_wav), dtype="float32", always_2d=False)
        quality_metrics = measure_audio_quality(np.asarray(final_wav, dtype=np.float32), final_sr, verbose)
        del final_wav
        if final_verification is not None:
            quality_metrics["final_track_verification"] = final_verification
        log(f"  Audio quality: peak={quality_metrics['peak_dbfs']:.1f} dBFS, "
            f"RMS={quality_metrics['rms_dbfs']:.1f} dBFS, "
            f"crest={quality_metrics['crest_factor_db']:.1f} dB, "
            f"clipping={quality_metrics['clipping_rate']:.2%}", verbose)

        # Write quality metrics sidecar (JSON) next to the output.
        quality_path = output_path.parent / (output_path.stem + ".quality.json")
        quality_path.write_text(json.dumps(quality_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"Wrote quality metrics: {quality_path}", verbose)

        # Collect the background speaker diarization (single-speaker fallback on failure).
        # Already collected in Stage 3 when --per-speaker-voices waited for it.
        if diar_job is not None:
            speaker_segments = finish_diarization(diar_job, verbose)
            diar_job = None
            if not speaker_segments:
                log("  No speaker segments found, using single speaker mode", verbose)

        # Write timestamps sidecar
        step_write_timestamps(asr_result, output_path, verbose, speaker_segments=speaker_segments)
        
        # Write translated-text sidecar (for subtitles). kept_idx maps the kept units
        # back to their pre-filter positions, so translation-QA failures and terminology
        # flags (indexed before filtering) can be attached per unit for human review.
        qa_failed_set = set(translate_info.get("qa_failed_indices", []))
        term_flags = translate_info.get("terminology_flags", [])
        term_by_chunk: dict[int, list[str]] = {}
        for flag in term_flags:
            head = flag.split(":", 1)[0]          # "chunk 12"
            if head.startswith("chunk "):
                try:
                    term_by_chunk.setdefault(int(head.split()[1]), []).append(flag.split(":", 1)[1].strip())
                except (ValueError, IndexError):
                    pass
        unit_info = [{
            "source": u.text, "words": [u.first, u.last],
            "dub_start": round(p["start"], 3), "dub_end": round(p["end"], 3),
            "speed": round(p["speed"], 3), "natural_s": round(p["natural"], 3),
            "drift_s": round(p["drift"], 3), "fast_pace": bool(m and m.get("fast")),
            "condensed": int(m.get("condensed", 0)) if m else 0,
            "translation_qa_failed": orig_i in qa_failed_set,
            "terminology": term_by_chunk.get(orig_i, []),
            "speaker": unit_speakers[k] if unit_speakers and k < len(unit_speakers) else args.speaker,
            "translation_mode": translate_info.get("mode", ""),
        } for k, (orig_i, u, p, m) in enumerate(zip(kept_idx, units, placements, unit_meta))]
        step_write_translated(translated, chunk_ranges, output_path, args.language, verbose,
                              extra=unit_info)
        
        # Write subtitles (on by default; --no-subtitles skips them)
        subtitle_path = None
        
        # Default: traditional chunk-level subtitles
        # Word-by-word subtitles are available as an option
        if not args.no_subtitles:
            # Subtitles follow the dub: each unit's translation split into readable cues
            # over the span where that unit plays. Phrase-level synthesis records the
            # measured phrase boundaries per unit; those real spans are used as cue
            # boundaries when available.
            subtitle_path = step_write_unit_subtitles(
                translated, [(p["start"], p["end"]) for p in placements],
                output_path, args.language, verbose,
                phrase_timings=[m.get("phrases") if m else None for m in unit_meta])
        
        # Mux
        step_mux(input_path, translated_wav, output_path, temp_dir, source_language, args.language, verbose, subtitle_path)
        
        # Final cleanup
        log("Done.", verbose)
        return 0
    finally:
        # Never leave a background diarization worker running (e.g. after an error).
        cancel_diarization(diar_job)
        if args.keep_temp:
            log(f"Keeping temp dir: {temp_dir}", verbose)
        else:
            shutil.rmtree(temp_dir, ignore_errors=True)
            log("Temp dir removed.", verbose)


if __name__ == "__main__":
    sys.exit(main())

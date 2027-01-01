#!/usr/bin/env python3
"""Voice-translate an MKV video.

Pipeline: extract audio -> transcribe (Qwen3-ASR + forced aligner for word-level
timestamps) -> translate (Hy-MT3-7B) -> synthesize translated speech (Qwen3-TTS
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
    python pipeline.py --folder DIR      # batch: every media file in DIR

By default the result is written to <input stem>.translated.mkv next to the input
file, which is left untouched. --output picks a different path; --in-place rewrites
the input file itself instead. --folder translates every media file in a directory,
each result landing next to its original.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import tempfile
import time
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
    DEMUCS_MODEL, DIARIZATION_BACKEND, ASR_MAX_NEW_TOKENS, ASR_ALIGN_BATCH_SIZE,
    PER_SPEAKER_VOICES, ORIGINAL_DUCK_DEPTH,

    # Utilities
    log, model_dir_missing_files,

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
    step_translate, _load_translation_model,

    # ASR transcription
    step_transcribe, normalize_source_language,

    # Track assembly
    mix_dub_over_original,

    # Output sidecars
    step_write_timestamps, step_write_translated,

    # Muxing
    step_mux,

    # QA loops
    step_speech_qa, step_track_qa, step_repair_final_track,

    # TTS helpers (rate calibration for slot capacities)
    _load_tts_model, calibrate_chars_per_second,
)

from qwen_asr import Qwen3ASRModel
from vtlib.asr import _load_asr_model
from vtlib.translate import _free_embedding_model
from vtlib.track import place_dub_units, _read_mono
from vtlib.text import _chars_per_second
from vtlib.units import restore_punctuation, repair_word_timings, build_dub_units
from vtlib.output import step_write_unit_subtitles
from vtlib.cache import write_dub_cache, unit_cache_refs
from vtlib.config import (PLACEMENT_GAP, PLACEMENT_TAIL_MAX_SPEEDUP,
                          FAST_PACE_INSTRUCT, QUESTION_INSTRUCT)
from vtlib.tts import synthesize_units
from vtlib.update import (plan_update, assemble_update_audios, UpdateError, RESYNTH,
                          auto_update_decision)
from vtlib import workspace as _ws
from vtlib.workspace import (
    deserialize_asr, deserialize_synthesis, load_file_checkpoint, serialize_asr,
    serialize_synthesis, serialize_translation, write_file_checkpoint, write_json_atomic,
)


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


def _resident_qa_asr_fits() -> bool:
    """Whether an extra resident ASR model can be kept across the QA stages.

    The QA loops load models one at a time to stay within the memory budget.
    Keeping the aligner-free ASR model resident across speech QA, track QA and
    the final-track gate saves two load/free cycles, but raises the peak when a
    QA retry loads the translation model beside it (~15 GB for a 7B-class
    model in bf16 + ~3.4 GB for the ASR + activations/headroom). Only opt in
    when the system clearly has that headroom; otherwise the QA steps load
    and free the ASR
    model themselves, exactly as before.
    """
    try:
        import psutil
        available_gb = psutil.virtual_memory().available / 2**30
    except Exception:  # noqa: BLE001
        return False
    # Translation model (~16 GB) + resident ASR (~3.4 GB) + activation and
    # system headroom (~4 GB).
    return available_gb >= 24.0


def _resolve_translate_model(args):
    """Resolve --translate-model to a model directory (None + a printed error on a miss).

    --translate-model is a subdirectory name under models/ or an absolute/relative
    path; the default is the configured Qwen3 model. Shared by a normal run and
    --update-qa (whose speech-QA loop may re-translate misheard units).

    The snapshot is validated up front (config, full weights and tokenizer
    files): a partially downloaded model - e.g. weights present but
    tokenizer.json still missing - must fail here, before the ASR and TTS
    calibration stages, instead of crashing inside AutoTokenizer at load time.
    """
    if not args.translate_model:
        tm = TRANSLATE_MODEL_PATH
    else:
        tm = Path(args.translate_model).expanduser()
        if not tm.is_absolute():
            tm = (MODELS_DIR / tm).resolve()
    missing = model_dir_missing_files(tm)
    if missing:
        if not (tm / "config.json").exists():
            print(f"ERROR: translation model not found at: {tm}", file=sys.stderr)
        else:
            print(f"ERROR: translation model at {tm} is incomplete - missing: "
                  f"{', '.join(missing)}. Resume or re-download it "
                  f"(web UI: 'Resume download', or huggingface-cli download into {tm}) "
                  f"before running.", file=sys.stderr)
        return None
    return tm


def _patch_manifest_separated(cache_dir: Path, verbose: bool) -> None:
    """Best-effort: mark a regenerated-stem cache as separated in manifest.json.

    --allow-reseparate recreates vocals.wav/background.wav after the fact; without
    this the manifest would still claim the run was not separated, so a later
    --update would keep asking for regeneration. A failure here only means the next
    update may re-separate again, so it is logged and swallowed.
    """
    manifest_path = Path(cache_dir) / "manifest.json"
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        data["separated"] = True
        data["vocals"] = "vocals.wav"
        data["background"] = "background.wav"
        manifest_path.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
    except (OSError, json.JSONDecodeError) as e:
        log(f"  WARNING: could not update manifest after re-separation ({e})", verbose)


def parse_args():
    p = argparse.ArgumentParser(
        description="Voice-translate an MKV video (ASR -> translate -> TTS -> mux)."
    )
    p.add_argument("input", type=Path, nargs="?", default=None,
                   help="Input MKV video file (or use --folder to translate every video in a directory)")
    p.add_argument("--folder", type=Path, default=None, metavar="DIR",
                   help="Batch mode: translate every media file in DIR; each result is written "
                        "next to its original (<stem>.translated.mkv). Cannot be combined with "
                        "an input file, --output, --in-place or --update")
    p.add_argument("--resume", action="store_true",
                   help="With --folder: continue a stopped batch from its checkpoint "
                        "(.translate_checkpoint.json in the folder), skipping files that are "
                        "already translated")
    p.add_argument("--output", type=Path, default=None,
                   help="Output MKV path (default: <input stem>.translated.mkv next to the input, "
                        "leaving the input file untouched)")
    p.add_argument("--in-place", action="store_true",
                   help="Replace the input file with the muxed result (it is NOT modified by default)")
    p.add_argument("--update", action="store_true",
                   help="Rebuild an existing dub from an edited .translated.json sidecar, reusing "
                        "the <output stem>.dubcache/ cache: only units whose text or voice changed "
                        "are re-synthesized (ASR, translation, diarization and Demucs are skipped). "
                        "A repeat run picks this automatically when the previous sidecar + cache "
                        "still match; --full forces a full re-render instead")
    p.add_argument("--full", action="store_true",
                   help="Force a full re-render even when a previous run left a sidecar + dub "
                        "cache that an incremental update could reuse")
    p.add_argument("--update-sidecar", type=Path, default=None, metavar="FILE",
                   help="Sidecar to read in --update mode (default: <output stem>.translated.json "
                        "next to the output)")
    p.add_argument("--update-qa", action="store_true",
                   help="With --update: run the QA gates on the rebuild - the speech-QA loop "
                        "(slot fitting + ASR round-trip verification, re-translating misheard "
                        "units) on the re-synthesized units, and the final-track verification "
                        "report merged into the quality sidecar. Suppressed by --no-qa")
    p.add_argument("--allow-reseparate", action="store_true",
                   help="With --update: regenerate the cached Demucs stems from the input when "
                        "the cache is missing them (or when the manifest says the run was "
                        "separated but the background stem is gone), instead of failing; the "
                        "regenerated stems repair the cache for future updates")
    p.add_argument("--keep-temp", action="store_true",
                   help="Keep the temp directory (do not delete on exit)")
    p.add_argument("--no-unit-cache", action="store_true",
                   help="Do not write the per-run dubbing cache (<output stem>.dubcache/: "
                        "per-unit audio + stems + a manifest with content hashes) that --update "
                        "reuses to re-render only the units whose editable fields changed")
    p.add_argument("--no-qa", action="store_true",
                   help="Skip the QA gates (back-translation verification, the ASR "
                        "round-trip checks of the synthesized audio, and the final "
                        "translated-track verification) for faster runs")
    p.add_argument("--strict-qa", action="store_true",
                   help="Fail the run (exit 1, after writing the output and sidecars) "
                        "when the final-track ASR verification does not pass. "
                        "Without it a failed final gate is only recorded as "
                        "quality_status: failed in the quality sidecar")
    p.add_argument("--no-phrase-level", action="store_true",
                   help="Disable phrase-level synthesis (synthesize each chunk as one block)")
    p.add_argument("--no-steady-delivery", action="store_true",
                   help="Disable steady delivery (default on): one neutral delivery "
                        "instruction for all non-fast units and pitch-level "
                        "normalization toward the track's median pitch, so the "
                        "dub's intonation stays as calm and steady as the source")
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
                        f"default: {TEMPO_MAX_SHIFT}). Raise it (up to 4.0 = 5x) to match very "
                        f"fast source speech; large shifts stay intelligible but sound less "
                        f"natural.")
    p.add_argument("--tail-max-speedup", type=float, default=PLACEMENT_TAIL_MAX_SPEEDUP,
                   metavar="SPEEDUP",
                   help=f"Ceiling for the placement tail ratchet (default: "
                        f"{PLACEMENT_TAIL_MAX_SPEEDUP}x). When the --max-tempo-shift cap "
                        "would drop or truncate a unit at the end of the media, the cap "
                        "is ratcheted up in 0.25 steps to this ceiling. Lower values "
                        "trade a little truncation/drift for intelligibility on very "
                        "fast sources.")
    p.add_argument("--speaker", type=str, default=DEFAULT_SPEAKER,
                   help=f"TTS speaker (default: {DEFAULT_SPEAKER}). Use 'Clone' to clone the voice "
                        "tone from the original track (requires the Base model).")
    p.add_argument("--language", type=str, default=DEFAULT_LANGUAGE,
                   help=f"TTS output language (default: {DEFAULT_LANGUAGE})")
    p.add_argument("--source-language", type=str, default=None, metavar="NAME",
                   help="Force the spoken (source) language instead of auto-detecting it, "
                        "e.g. --source-language English. Must be one of the languages "
                        "Qwen3-ASR supports; the name is also used in the translation prompts")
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
                         "Default: Hy-MT3-7B")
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
                   help="Accepted for compatibility: rate calibration is on by default "
                        "(use --no-calibrate-tts-rate to skip it)")
    p.add_argument("--no-calibrate-tts-rate", action="store_true",
                   help="Skip measuring the TTS speaker's actual chars/sec on a probe "
                        "line and use the static per-language estimate for the per-unit "
                        "slot capacities instead. Calibration is on by default and adds "
                        "one model load/synthesis cycle.")
    p.add_argument("--allow-extreme-tempo", action="store_true",
                   help="Unclamp the x1.45 drift catch-up cap. The placement "
                        "ratchet (up to x3.6, when a unit would be dropped or "
                        "truncated at the end of the media) runs by default; "
                        "without this flag mid-media drift recovery stays at "
                        "the --max-tempo-shift cap.")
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
    if args.max_tempo_shift > 4.0:
        p.error("--max-tempo-shift must be <= 4.0 (400% tempo shift is never useful)")
    if args.update_qa and not args.update:
        p.error("--update-qa applies to --update mode only")
    if args.update and args.full:
        p.error("--update and --full are mutually exclusive")
    if args.allow_reseparate and not args.update:
        p.error("--allow-reseparate applies to --update mode only")
    if args.source_language:
        try:
            args.source_language = normalize_source_language(args.source_language)
        except ValueError as e:
            p.error(str(e))
    if args.folder is not None and args.input is not None:
        p.error("provide either an input file or --folder, not both")
    if args.input is None and args.folder is None:
        p.error("provide an input file or --folder DIR")
    if args.resume and args.folder is None:
        p.error("--resume applies to --folder mode only")
    if args.folder is not None:
        if args.output is not None:
            p.error("--output cannot be combined with --folder (each result goes next to its original)")
        if args.in_place:
            p.error("--in-place cannot be combined with --folder")
        if args.update or args.update_sidecar is not None:
            p.error("--update cannot be combined with --folder")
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


def _batch_folder_for(args, input_path: Path) -> Path | None:
    """The picked folder when this run is a batch member, else None.

    run_batch sets `args._batch_folder`; single-file runs never do. Only
    batch members get the `.translate/` workspace - a single-file run keeps
    writing sidecars and dub caches next to its input, as before.
    """
    folder = getattr(args, "_batch_folder", None)
    if folder is not None and Path(folder).resolve() == input_path.parent.resolve():
        return Path(folder).resolve()
    return None


def _resolve_run_paths(args, input_path: Path) -> tuple[Path, Path, Path, Path]:
    """Resolve (output, sidecar, dub cache, sidecar dir) with the run's rules.

    Shared by run_one, run_update and the automatic update check so all three
    agree on where a run's artifacts live. Does not create directories.

    Batch runs put the sidecars and dub cache in
    `<folder>/.translate/files/<stem>/` (so the picked folder only gains the
    finished `.translated.mkv`); single-file runs keep them next to the
    output, which is then also the sidecar dir.
    """
    if args.output:
        output_path = args.output.expanduser()
        if not output_path.is_absolute():
            # Relative --output resolves against the input file's directory.
            output_path = (input_path.parent / output_path).resolve()
    elif args.in_place:
        output_path = input_path
    else:
        # Default: write next to the input, leaving the input file untouched.
        output_path = input_path.with_name(input_path.stem + ".translated.mkv")

    folder = _batch_folder_for(args, input_path)
    if folder is not None:
        sidecar_dir = _ws.files_dir(folder, input_path)
        cache_dir = sidecar_dir / (output_path.stem + ".dubcache")
    else:
        sidecar_dir = output_path.parent
        cache_dir = output_path.parent / (output_path.stem + ".dubcache")
    sidecar_path = (args.update_sidecar.expanduser().resolve() if args.update_sidecar
                    else sidecar_dir / (output_path.stem + ".translated.json"))
    return output_path, sidecar_path, cache_dir, sidecar_dir


def _capture_dub_stem(dub_wav: np.ndarray, sr: int, temp_dir: Path, verbose: bool):
    """Write the dry dub stem (the level-matched dub, no original-voice bed) to a temp wav.

    Returns the path, or None on failure. It is the source of the `<output>.dub.wav`
    sidecar that tests/test_dubbing_quality.py measures dub fidelity (alignment /
    coverage / tempo / energy) against, so the ducked original-voice bed does not
    inflate alignment or mask gaps in the dub.
    """
    try:
        wav = np.asarray(dub_wav, dtype=np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        out = temp_dir / "dub_stem.wav"
        step_write_audio(wav, sr, out, verbose=False, subtype="FLOAT")
        return out
    except Exception as e:  # noqa: BLE001
        log(f"  WARNING: dub-stem source write failed ({e})", verbose)
        return None


def _finalize_dub_stem(stem_path, output_path: Path, target_lufs, sr: int, verbose: bool,
                       sidecar_dir: Path | None = None):
    """Loudness-match the dub stem to the product and park it beside the output.

    Normalizes to the product's final target loudness so its level matches the source
    for the energy check, then moves it to `<output>.dub.wav`. Best effort: a failure
    here must never fail an otherwise good run.
    """
    if stem_path is None:
        return
    try:
        if target_lufs is not None:
            normalize_loudness(stem_path, target_lufs, sr, verbose)
        dest = (Path(sidecar_dir) if sidecar_dir else output_path.parent) / (output_path.stem + ".dub.wav")
        shutil.move(str(stem_path), str(dest))
        log(f"Wrote dub-stem sidecar: {dest}", verbose)
    except Exception as e:  # noqa: BLE001
        log(f"  WARNING: dub-stem sidecar write failed ({e})", verbose)


def _cleanup_temp_dir(temp_dir: Path, keep_temp: bool, verbose: bool) -> None:
    """Remove a run's temp dir on exit unless --keep-temp was given.

    Called from the `finally` of run_one / run_update, so a successful
    translation never leaves its intermediates (extracted audio, separated
    stems, translated WAV, mux staging file, ...) behind; a failed run is
    cleaned the same way rather than leaking disk, while --keep-temp keeps
    the directory for inspection / eval. The durable results (output MKV,
    sidecars, dub cache) live next to the output, never inside temp_dir.
    """
    if keep_temp:
        log(f"Keeping temp dir: {temp_dir}", verbose)
    else:
        shutil.rmtree(temp_dir, ignore_errors=True)
        log("Temp dir removed.", verbose)


class _StageTimer:
    """Sequential stage timings for one run, written as a sidecar JSON.

    begin() closes the previous stage, so foreground stages sum to the wall
    clock (minus the small un-timed tail). Overlapping work - the background
    diarization, which runs while translation/TTS proceed - is recorded with
    mark() instead, so its entry reports its own elapsed time without
    double-counting foreground stages.
    """

    def __init__(self):
        self.stages: dict[str, float] = {}
        self._t0 = time.monotonic()
        self._cur: str | None = None
        self._start = 0.0

    def begin(self, name: str) -> None:
        self._close()
        self._cur, self._start = name, time.monotonic()

    def mark(self, name: str, seconds: float) -> None:
        self.stages[name] = round(seconds, 3)

    def _close(self) -> None:
        if self._cur is not None:
            self.stages[self._cur] = round(time.monotonic() - self._start, 3)
            self._cur = None

    def finish(self) -> dict[str, float]:
        self._close()
        self.stages["total"] = round(time.monotonic() - self._t0, 3)
        return dict(self.stages)

    def write(self, path: Path) -> None:
        """Write {stages, total} as JSON next to the output (best effort)."""
        try:
            path.write_text(json.dumps({"stages": self.finish()}, ensure_ascii=False,
                                       indent=2), encoding="utf-8")
        except OSError:
            pass


def _record_diarize_elapsed(timer: _StageTimer, started_at: float | None) -> None:
    """Record background diarization's elapsed time once, when it is collected."""
    if started_at is not None and "diarize_elapsed" not in timer.stages:
        timer.mark("diarize_elapsed", time.monotonic() - started_at)


def _strict_qa_failed(args, final_verification) -> bool:
    """True when --strict-qa was given and the final-track gate did not pass."""
    # Strict mode with no verification gate at all (e.g. --no-qa) is a
    # failure, not a pass: the gate the user asked for never ran.
    return bool(getattr(args, "strict_qa", False)) and (not final_verification
        or not final_verification.get("passed", False))


def run_update(args) -> int:
    """Rebuild a dubbed video from an edited sidecar + dubcache, re-synthesizing only
    the units whose text or voice changed.

    This is the incremental counterpart of a normal run: ASR, translation,
    diarization and Demucs are skipped. The cached vocal/background stems and the
    per-unit audio of unchanged units are reused; only edited/new units go through
    TTS again. The rebuilt track is then mixed, loudness-normalized, muxed and its
    sidecars rewritten - the same stage-4 tail as a normal run, fed from the cache.
    A pure slot-timing or deletion edit needs no TTS at all. --allow-reseparate
    regenerates missing cached stems with Demucs; --update-qa runs the QA gates on
    the rebuild (speech QA on the re-synthesized units + final-track verification).
    """
    verbose = args.verbose
    _silence_noisy_loggers()

    input_path: Path = args.input.resolve()
    if not input_path.exists():
        print(f"ERROR: input file not found: {input_path}", file=sys.stderr)
        return 2
    if not shutil.which("ffmpeg"):
        print("ERROR: ffmpeg not found on PATH", file=sys.stderr)
        return 2

    # Resolve the output/sidecar/cache with the same rules as a normal run.
    output_path, sidecar_path, cache_dir, sidecar_dir = _resolve_run_paths(args, input_path)
    if args.output:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_dir.mkdir(parents=True, exist_ok=True)

    # Fail fast on a missing/incomplete cache, before any model or device work.
    try:
        plan = plan_update(sidecar_path, cache_dir)
    except UpdateError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    if not plan["units"]:
        print("ERROR: update plan is empty - every unit was deleted from the sidecar",
              file=sys.stderr)
        return 2

    log(f"Update: {len(plan['units'])} unit(s), {len(plan['resynth'])} to re-synthesize, "
        f"{len(plan['deleted'])} deleted", verbose)

    manifest = plan.get("manifest") or {}
    source_language = manifest.get("source_language", "und")

    # Fingerprint check: cached unit audio/stems were synthesized under the
    # original run's settings. Refuse when a synthesis-affecting field differs
    # (a full re-run rebuilds them); mix-time fields are re-applied below, so
    # they only warn. Legacy manifests without a fingerprint are accepted.
    cached_fp = manifest.get("fingerprint") or {}
    if cached_fp:
        from vtlib.cache import input_content_hash
        strict_fields = {
            "demucs_model": None if args.no_separate_vocals else args.demucs_model,
            "phrase_level": not args.no_phrase_level,
            "input_sha256": input_content_hash(input_path),
        }
        mismatched = [k for k, v in strict_fields.items()
                      if v is not None and cached_fp.get(k) is not None and cached_fp[k] != v]
        if mismatched:
            print(f"ERROR: dub cache fingerprint mismatch ({', '.join(mismatched)}); "
                  "cached audio was built under different settings - re-run the pipeline "
                  "once (without --update) to rebuild the cache", file=sys.stderr)
            return 2
        for k, v in {"ducking": not args.no_duck,
                     "original_volume": args.original_volume}.items():
            if cached_fp.get(k) is not None and cached_fp[k] != v:
                log(f"  Note: {k} differs from the cached run ({cached_fp[k]}); "
                    "re-applying the current value on rebuild", verbose)

    try:
        device, dtype = device_and_dtype(args.device)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    # --update-qa's speech-QA loop may re-translate misheard units, so resolve the
    # translation model up front (same rules as a normal run).
    translate_model_path = TRANSLATE_MODEL_PATH
    if args.update_qa:
        translate_model_path = _resolve_translate_model(args)
        if translate_model_path is None:
            return 2

    temp_dir = Path(tempfile.mkdtemp(prefix="qwen3_asr_upd_"))
    log(f"Temp dir: {temp_dir}", verbose)
    try:
        # The original run's Demucs stems, cached next to the output. --allow-reseparate
        # regenerates them from the input when the cache is missing them (the manifest
        # marks a run separated when Demucs produced a background stem), and repairs the
        # cache so future updates need no separation either.
        vocals_path = cache_dir / "vocals.wav"
        background_path = cache_dir / "background.wav"
        if ((not vocals_path.exists())
                or (manifest.get("separated") and not background_path.exists())) \
                and args.allow_reseparate:
            log("  Regenerating the cached Demucs stems from the input ...", verbose)
            try:
                audio_dir = temp_dir / "audio"
                audio_dir.mkdir(parents=True, exist_ok=True)
                audio_path = step_extract_audio(input_path, audio_dir, verbose)
                sep_vocals, sep_bg = separate_vocals(audio_path, temp_dir / "separated",
                                                     model=args.demucs_model, verbose=verbose)
                cache_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(sep_vocals, vocals_path)
                shutil.copy2(sep_bg, background_path)
                _patch_manifest_separated(cache_dir, verbose)
            except Exception as e:  # noqa: BLE001
                log(f"  WARNING: stem regeneration failed ({e})", verbose)
        if not vocals_path.exists():
            print(f"ERROR: cached vocal stem missing: {vocals_path} - re-run the pipeline "
                  "once (without --no-unit-cache) to build the cache, or pass "
                  "--allow-reseparate to regenerate the stems from the input",
                  file=sys.stderr)
            return 2
        if not background_path.exists():
            # Separation was off (or the stem is absent): mix the dub over the voice only.
            background_path = None
            log("  No cached background stem; dubbing over the vocal stem only", verbose)

        is_clone = str(args.speaker).strip().lower() == "clone"
        ref_audio = str(vocals_path) if is_clone else None

        # --update-qa runs the speech-QA loop on the re-synthesized subset instead of a
        # bare TTS pass: fast-pace slot fitting, an ASR round-trip, and re-translation of
        # misheard units, exactly as in a normal build. Its audio/text then feeds the same
        # assemble step. Without it, edited units go through TTS once, unverified.
        # --no-qa suppresses the QA gates even when --update-qa was passed.
        qa_on = bool(args.update_qa) and not args.no_qa
        resynth_subset = [u for u in plan["units"] if u["action"] == RESYNTH]
        use_qa_speech = qa_on and bool(resynth_subset)

        # One ASR model shared by the speech-QA loop and the final-track gate
        # (two consumers -> one load instead of two), when the system has the
        # headroom for it; otherwise each step loads and frees its own.
        qa_asr = None
        if use_qa_speech and _resident_qa_asr_fits():
            qa_asr = _load_asr_model(ASR_MODEL_PATH, device, dtype, verbose)

        total_duration = max(probe_duration(input_path), plan["units"][-1]["slot"][1])

        tts_model = None
        if use_qa_speech:
            try:
                log(f"  Speech QA on {len(resynth_subset)} edited unit(s) ...", verbose)
                # Slot capacity per edited unit: the gap until the next surviving unit
                # starts (end of the track for the last one), exactly as a normal run
                # measures it. Computed from the CURRENT plan slots, not the cached
                # slot_duration, so a unit whose text AND timing were edited together
                # is fitted against its new slot.
                slots_qa: list[float] = []
                for idx, u in enumerate(plan["units"]):
                    if u["action"] != RESYNTH:
                        continue
                    nxt = (plan["units"][idx + 1]["slot"][0]
                           if idx + 1 < len(plan["units"]) else total_duration)
                    slots_qa.append(max(0.3, nxt - u["slot"][0] - PLACEMENT_GAP))
                qa_texts, qa_audios, kept_idx, qa_meta = step_speech_qa(
                    [u["text"] for u in resynth_subset],
                    [(u.get("record") or {}).get("source", "") for u in resynth_subset],
                    (source_language, args.language), args.speaker, ref_audio,
                    translate_model_path, ASR_MODEL_PATH,
                    (TTS_MODEL_PATH, BASE_TTS_MODEL_PATH), device, dtype, verbose,
                    brief="", slots=slots_qa, verify=True,
                    phrase_level=not args.no_phrase_level,
                    max_tempo_shift=args.max_tempo_shift if not args.no_tempo_match else 0.0,
                    unit_speakers=None if is_clone else [u["speaker"] for u in resynth_subset],
                    asr_model=qa_asr,
                    steady_delivery=not args.no_steady_delivery)
                if len(kept_idx) != len(resynth_subset):
                    raise UpdateError(
                        f"speech QA produced no audio for "
                        f"{len(resynth_subset) - len(kept_idx)} edited unit(s); update mode "
                        "cannot silently drop units - fix their text and retry")
                for m, pos in enumerate(kept_idx):
                    u = resynth_subset[pos]
                    u["text"] = qa_texts[m]
                    u["_phrases"] = qa_meta[m].get("phrases")
                    u["_fast"] = bool(qa_meta[m].get("fast"))
                    u["_qa_audio"] = qa_audios[m]
            except UpdateError as e:
                print(f"ERROR: {e}", file=sys.stderr)
                return 2
        elif plan["resynth"]:
            # Only load TTS when something actually changed; a slot-timing or deletion
            # edit reuses every cached clip and needs no model at all.
            log(f"  Loading TTS model for {len(plan['resynth'])} edited unit(s) ...", verbose)
            tts_model = _load_tts_model(TTS_MODEL_PATH, BASE_TTS_MODEL_PATH, args.speaker,
                                        device, dtype, verbose)
            if tts_model is None:
                print("ERROR: TTS model failed to load", file=sys.stderr)
                return 2

        def synthesize(resynth_units):
            """Re-synthesize the edited units, matching the original run's delivery."""
            if use_qa_speech:
                # Speech QA already synthesized (and verified) every edited unit.
                out = []
                for u in resynth_units:
                    audio = u.get("_qa_audio")
                    if audio is None:
                        raise UpdateError(f"QA synthesis failed for unit {u['id']}")
                    out.append(audio)
                return out
            if tts_model is None:
                raise UpdateError("TTS model unavailable but units need re-synthesis")
            texts = [u["text"] for u in resynth_units]
            speakers = [u["speaker"] for u in resynth_units]
            instructs = []
            for u in resynth_units:
                rec = u.get("record") or {}
                src = rec.get("source", "")
                if rec.get("fast"):
                    instructs.append(FAST_PACE_INSTRUCT)
                elif src.rstrip().endswith(("?", "\uff1f")):
                    instructs.append(QUESTION_INSTRUCT)
                else:
                    instructs.append("")
            phrase_timings: list = [None] * len(texts)
            results = synthesize_units(tts_model, texts, args.speaker, args.language,
                                       ref_audio=ref_audio, instructs=instructs,
                                       phrase_level=not args.no_phrase_level,
                                       verbose=verbose,
                                       speakers=None if is_clone else speakers,
                                       phrase_timings=phrase_timings)
            for u, pt, res in zip(resynth_units, phrase_timings, results):
                if res is None:
                    raise UpdateError(f"TTS synthesis failed for unit {u['id']}")
                u["_phrases"] = pt
            return list(results)
        try:
            (chunk_audios, translated, unit_starts, unit_ends,
             unit_next) = assemble_update_audios(plan, cache_dir, synthesize,
                                                 total_duration=total_duration)
        except UpdateError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        del tts_model
        _free_model()

        # Place the units on the timeline exactly as a normal run does (tempo match
        # on by default; a unit never overwrites another).
        def assemble(audios):
            return place_dub_units(
                audios, unit_starts, unit_ends, unit_next, total_duration, verbose,
                tempo_match=not args.no_tempo_match, max_tempo_shift=args.max_tempo_shift,
                allow_extreme_tempo=args.allow_extreme_tempo,
                tail_max_speedup=args.tail_max_speedup,
                normalize_pitch=not args.no_steady_delivery)

        full_wav, sr, placements = assemble(chunk_audios)

        # --update-qa: track QA over the assembled track, as in a normal run. The
        # report lands in the quality sidecar; failing units are re-translated and
        # re-synthesized, then the track is rebuilt through the same assemble.
        track_qa_report = None
        if qa_on:
            upd_slots = [max(0.3, nxt - st - PLACEMENT_GAP)
                         for st, nxt in zip(unit_starts, unit_next)]
            (full_wav, sr, translated, placements, _all_passed,
             track_qa_report) = step_track_qa(
                full_wav, sr, chunk_audios, translated,
                [(u.get("record") or {}).get("source", "") for u in plan["units"]],
                placements, (source_language, args.language), args.speaker, ref_audio,
                assemble, translate_model_path, ASR_MODEL_PATH,
                (TTS_MODEL_PATH, BASE_TTS_MODEL_PATH), device, dtype, verbose,
                fast_flags=[bool(u.get("_fast") or (u.get("record") or {}).get("fast"))
                            for u in plan["units"]],
                phrase_level=not args.no_phrase_level, slots=upd_slots,
                max_tempo_shift=args.max_tempo_shift if not args.no_tempo_match else 0.0,
                unit_speakers=None if is_clone else [u["speaker"] for u in plan["units"]],
                asr_model=qa_asr,
                ref_text=None,
                steady_delivery=not args.no_steady_delivery)
            for u, text in zip(plan["units"], translated):
                u["text"] = text
            if not _all_passed:
                log("  WARNING: track QA could not verify all units; using best effort",
                    verbose)

        # --update-qa: mix, then an ASR gate over the finished, level-matched
        # dub stem. A failed gate triggers one repair pass over only the
        # failed unit windows (re-translate, re-synthesize, re-assemble,
        # re-mix, re-verify), merged into the quality sidecar below.
        final_verification = None
        if qa_on:
            def _mix_update(wav, sr_):
                return mix_dub_over_original(
                    wav, sr_, vocals_path, background_path,
                    voice_volume=max(0.0, args.original_volume) / 100.0,
                    work_dir=temp_dir, verbose=verbose,
                    duck_depth=0.0 if args.no_duck else ORIGINAL_DUCK_DEPTH)

            (full_wav, sr, dub_wav, bed_wav, chunk_audios, translated, placements,
             final_verification) = step_repair_final_track(
                full_wav, sr, chunk_audios, translated,
                [(u.get("record") or {}).get("source", "") for u in plan["units"]],
                placements, (source_language, args.language), args.speaker, ref_audio,
                assemble, _mix_update, translate_model_path, ASR_MODEL_PATH,
                (TTS_MODEL_PATH, BASE_TTS_MODEL_PATH), device, dtype, verbose,
                fast_flags=[bool(u.get("_fast") or (u.get("record") or {}).get("fast"))
                            for u in plan["units"]],
                phrase_level=not args.no_phrase_level, slots=upd_slots,
                max_tempo_shift=args.max_tempo_shift if not args.no_tempo_match else 0.0,
                unit_speakers=None if is_clone else [u["speaker"] for u in plan["units"]],
                asr_model=qa_asr, ref_text=None,
                steady_delivery=not args.no_steady_delivery)
            for u, text in zip(plan["units"], translated):
                u["text"] = text
        else:
            full_wav, dub_wav, bed_wav = mix_dub_over_original(
                full_wav, sr, vocals_path, background_path,
                voice_volume=max(0.0, args.original_volume) / 100.0,
                work_dir=temp_dir, verbose=verbose,
                duck_depth=0.0 if args.no_duck else ORIGINAL_DUCK_DEPTH)

        # The shared ASR model has served both QA gates; free it before the tail.
        if qa_asr is not None:
            del qa_asr
            _free_model()

        dub_stem_tmp = _capture_dub_stem(dub_wav, sr, temp_dir, verbose)
        del dub_wav, bed_wav

        translated_wav = temp_dir / "translated.wav"
        step_write_audio(full_wav, sr, translated_wav, verbose, subtype="FLOAT")

        # Loudness-normalize to the original soundtrack (EBU R128); --target-lufs
        # overrides. The input video stands in for the original soundtrack's loudness.
        target_lufs = args.target_lufs
        if target_lufs is None:
            measured = _measure_loudness(input_path)
            if measured and "input_i" in measured:
                target_lufs = float(measured["input_i"])
        if target_lufs is None:
            measured_mix = _measure_loudness(translated_wav)
            if measured_mix and "input_i" in measured_mix:
                target_lufs = float(measured_mix["input_i"])
        if target_lufs is not None:
            target_lufs = max(LOUDNORM_TARGET_RANGE[0], min(LOUDNORM_TARGET_RANGE[1], target_lufs))
            normalize_loudness(translated_wav, target_lufs, sr, verbose)

        _finalize_dub_stem(dub_stem_tmp, output_path, target_lufs, sr, verbose,
                           sidecar_dir=sidecar_dir)

        final_wav, final_sr = sf.read(str(translated_wav), dtype="float32", always_2d=False)
        quality_metrics = measure_audio_quality(np.asarray(final_wav, dtype=np.float32),
                                                final_sr, verbose)
        del final_wav
        if track_qa_report is not None:
            quality_metrics["track_qa"] = track_qa_report
        if final_verification is not None:
            quality_metrics["final_track_verification"] = final_verification
        quality_metrics["quality_status"] = (
            "not_checked" if final_verification is None
            else "passed" if final_verification.get("passed") else "failed")
        quality_path = sidecar_dir / (output_path.stem + ".quality.json")
        quality_path.write_text(json.dumps(quality_metrics, ensure_ascii=False, indent=2),
                                encoding="utf-8")
        log(f"  Audio quality: peak={quality_metrics['peak_dbfs']:.1f} dBFS, "
            f"RMS={quality_metrics['rms_dbfs']:.1f} dBFS", verbose)

        # Rewrite the translated sidecar + subtitles to match the rebuilt track. The
        # sidecar's start/end stay the source slot so a later --update can diff it.
        chunk_ranges = [tuple(u["slot"]) for u in plan["units"]]
        failed_units = set((final_verification or {}).get("failed_units") or [])
        unit_info = []
        for k, u in enumerate(plan["units"]):
            rec = u.get("record") or {}
            p = placements[k]
            unit_info.append({
                # Pin the manifest id (not a fresh positional index) so a later --update
                # diffs this sidecar against the cache correctly after deletions/inserts.
                "id": u["id"],
                "source": rec.get("source", ""), "words": rec.get("words", [-1, -1]),
                "dub_start": round(p["start"], 3), "dub_end": round(p["end"], 3),
                "speed": round(p["speed"], 3), "natural_s": round(p["natural"], 3),
                "drift_s": round(p["drift"], 3),
                "fast_pace": bool(u.get("_fast", rec.get("fast", False))),
                "condensed": int(rec.get("condensed", 0)),
                # Only meaningful when --update-qa ran the final gate; without it
                # there is no verification evidence, so this stays False.
                "translation_qa_failed": (k + 1) in failed_units, "terminology": [],
                "speaker": u["speaker"], "translation_mode": "update",
                **unit_cache_refs(k, u["text"], u["speaker"], u["slot"], None),
            })
        step_write_translated(translated, chunk_ranges, output_path, args.language,
                              verbose, extra=unit_info, sidecar_dir=sidecar_dir)

        subtitle_path = None
        if not args.no_subtitles:
            phrase_timings = [u.get("_phrases") or (u.get("record") or {}).get("phrases")
                              for u in plan["units"]]
            subtitle_path = step_write_unit_subtitles(
                translated, [(p["start"], p["end"]) for p in placements],
                output_path, args.language, verbose, phrase_timings=phrase_timings,
                sidecar_dir=sidecar_dir)

        step_mux(input_path, translated_wav, output_path, temp_dir, source_language,
                 args.language, verbose, subtitle_path)

        if _strict_qa_failed(args, final_verification):
            log("FAILED (--strict-qa): final-track verification did not pass; "
                "output and sidecars were still written", verbose)
            return 1
        log("Done.", verbose)
        return 0
    finally:
        _cleanup_temp_dir(temp_dir, args.keep_temp, verbose)


# Media extensions accepted in --folder batch mode (mirrors ALLOWED_UPLOAD_EXTENSIONS
# in app.py; the pipeline extracts audio via ffmpeg, so audio files work too).
MEDIA_EXTENSIONS = {
    ".mkv", ".mp4", ".mov", ".avi", ".webm", ".ts", ".mts", ".m2ts", ".wmv", ".flv",
    ".m4a", ".mka", ".wav", ".mp3", ".flac", ".ogg", ".oga", ".opus", ".wma", ".aac",
    ".mpg", ".mpeg", ".3gp",
}


def collect_media_files(folder: Path) -> list[Path]:
    """Media files directly inside `folder`, sorted by name.

    Previous batch outputs (<stem>.translated.mkv) are skipped so re-running the
    batch never re-translates its own results. Subdirectories are not scanned.
    """
    files = []
    for p in sorted(folder.iterdir()):
        if not p.is_file() or p.suffix.lower() not in MEDIA_EXTENSIONS:
            continue
        if p.name.endswith(".translated.mkv"):
            continue
        files.append(p)
    return files


# Batch checkpoint: written in <folder>/.translate/checkpoint.json after every
# completed file, so a stopped batch (the process is killed; nothing runs
# in-process) can be continued with --resume. Removed when a batch finishes
# with no failures. Legacy `.translate_checkpoint.json` files at the folder
# root are still accepted on --resume (see vtlib.workspace.read_batch_checkpoint).
WORKSPACE_DIRNAME = _ws.WORKSPACE_DIRNAME
CHECKPOINT_NAME = _ws.CHECKPOINT_NAME
CHECKPOINT_VERSION = _ws.CHECKPOINT_VERSION
LEGACY_CHECKPOINT_NAME = _ws.LEGACY_CHECKPOINT_NAME


def _batch_options_fingerprint(args) -> dict:
    """The run options that shape the dubbed audio, recorded in the checkpoint so
    --resume refuses to mix results produced with different settings."""
    return {
        "speaker": str(args.speaker),
        "language": str(args.language),
        "source_language": args.source_language,
        "demucs_model": args.demucs_model,
        "no_diarize": bool(args.no_diarize),
        "original_volume": float(args.original_volume),
    }


def _write_checkpoint(path: Path, folder: Path, args, completed: list[str],
                      current: str | None = None) -> None:
    _ws.write_batch_checkpoint(path, folder, _batch_options_fingerprint(args),
                               completed, current=current)


# Persistent per-folder progress record, unlike the checkpoint it is KEPT after
# a successful batch, so picking the folder again shows what is done, what
# failed, and which intermediate (dubcache / work) directories live in
# `.translate/`. Legacy `.translate_state.json` files at the folder root are
# still readable by the UI (see vtlib.workspace.read_batch_state).
STATE_NAME = _ws.STATE_NAME
STATE_VERSION = _ws.STATE_VERSION
LEGACY_STATE_NAME = _ws.LEGACY_STATE_NAME


def _write_state(path: Path, folder: Path, args, completed: list[str],
                 failures: list[str], total: int) -> None:
    _ws.write_batch_state(path, folder, _batch_options_fingerprint(args),
                          completed, failures, total)


def _run_options_fingerprint(args) -> dict:
    """Every option that shapes a per-file stage checkpoint's artifacts.

    Stricter than the batch fingerprint: a per-file checkpoint is reused only
    when the exact settings that produced its stages still hold."""
    glossary_hash = None
    if args.glossary:
        # Contents, not just the path: editing the glossary in place must
        # invalidate translation-stage checkpoints built with the old terms.
        try:
            import hashlib
            glossary_hash = hashlib.sha256(
                args.glossary.expanduser().read_bytes()).hexdigest()
        except OSError:
            glossary_hash = None
    return {
        **_batch_options_fingerprint(args),
        "no_separate_vocals": bool(args.no_separate_vocals),
        "no_qa": bool(args.no_qa),
        "no_full_context": bool(args.no_full_context),
        "no_phrase_level": bool(args.no_phrase_level),
        "no_tempo_match": bool(args.no_tempo_match),
        "max_tempo_shift": float(args.max_tempo_shift),
        "translate_model": str(args.translate_model),
        "glossary_sha256": glossary_hash,
        # Diarization settings bake into the synthesis checkpoint's
        # unit_speakers, which a synthesis resume restores verbatim.
        "per_speaker_voices": bool(args.per_speaker_voices),
        "num_speakers": args.num_speakers,
        "diarization_backend": args.diarization_backend,
        "no_calibrate_tts_rate": bool(args.no_calibrate_tts_rate),
        # Steady delivery shapes the synthesized audio (instruct + pitch
        # normalization), so toggling it must invalidate stage checkpoints.
        "steady_delivery": not args.no_steady_delivery,
    }


def _checkpoint_write(folder: Path, input_path: Path, args, stage: str,
                      artifacts: dict) -> None:
    """Record a finished stage for a batch member (best effort: a checkpoint
    write failure must never fail an otherwise good run)."""
    try:
        write_file_checkpoint(folder, input_path, stage=stage,
                              options=_run_options_fingerprint(args),
                              input_path=input_path, artifacts=artifacts)
    except Exception as e:  # noqa: BLE001 - best effort, never fail the run
        log(f"  WARNING: could not write stage checkpoint ({e})", args.verbose)


def _batch_output_for(path: Path) -> Path:
    """Where a batch run writes `path`'s dub: next to the original, like run_one."""
    return path.with_name(path.stem + ".translated.mkv")


def _already_translated(path: Path) -> bool:
    """True when `path`'s dubbed output already sits next to it."""
    return _batch_output_for(path).is_file()


def run_batch(args) -> int:
    """Translate every media file in --folder, writing each result next to its original.

    A file whose <stem>.translated.mkv already sits next to it is skipped (it is
    already translated), as are files listed in the batch checkpoint. Progress
    lines use the file's position among ALL media files in the folder, so a
    resumed or partially-done folder still reports e.g. [batch 4/5].

    All temp files, sidecars, dub caches and progress records live in
    `<folder>/.translate/`; only the finished `.translated.mkv` files land
    next to their sources. The batch checkpoint
    (`.translate/checkpoint.json`) lists the files that are already
    translated; it is written after every completed file, kept when the
    batch is interrupted or has failures (so --resume can continue from it),
    and removed when everything succeeded. Each file additionally keeps a
    stage checkpoint in `.translate/work/<stem>/`, so resuming an
    interrupted file picks up at the next stage instead of starting over.
    """
    folder = args.folder.expanduser().resolve()
    if not folder.is_dir():
        print(f"ERROR: --folder is not a directory: {folder}", file=sys.stderr)
        return 2

    verbose = args.verbose
    _ws.workspace_dir(folder).mkdir(parents=True, exist_ok=True)
    ckpt_path = _ws.batch_checkpoint_path(folder)
    state_path = _ws.batch_state_path(folder)
    if args.resume:
        # Validate the checkpoint (existence, folder, options) but do NOT trust
        # its completed list: a file is done only when its <stem>.translated.mkv
        # actually sits next to it (the output may have been deleted since).
        # New location first, legacy root file as fallback.
        data, _found = _ws.read_batch_checkpoint(folder)
        if data is None:
            print(f"ERROR: --resume: no checkpoint ({WORKSPACE_DIRNAME}/{CHECKPOINT_NAME} "
                  f"or {LEGACY_CHECKPOINT_NAME}) in {folder}; "
                  "run without --resume to start a fresh batch", file=sys.stderr)
            return 2
        if data.get("version") not in (1, CHECKPOINT_VERSION) \
                or data.get("folder") != str(folder):
            print("ERROR: --resume: checkpoint does not match this folder", file=sys.stderr)
            return 2
        if data.get("options") != _batch_options_fingerprint(args):
            print("ERROR: --resume: checkpoint was created with different options "
                  "(speaker/language/...); start a fresh run instead", file=sys.stderr)
            return 2

    all_files = collect_media_files(folder)
    # Reconcile on every run: done means the dubbed output exists next to the
    # source. The checkpoint/state files only record what a previous run
    # believed; an output deleted since then must be re-translated.
    completed = [p.name for p in all_files if _already_translated(p)]
    files = [p for p in all_files if p.name not in set(completed)]
    if not files:
        if not all_files:
            print(f"ERROR: no media files found in {folder}", file=sys.stderr)
            return 2
        log(f"All {len(all_files)} file(s) in {folder} already translated — "
            f"nothing to do", verbose)
        _write_state(state_path, folder, args, completed, [], len(all_files))
        ckpt_path.unlink(missing_ok=True)
        (folder / LEGACY_CHECKPOINT_NAME).unlink(missing_ok=True)
        return 0

    log(f"Batch mode: {len(files)} file(s) to translate of {len(all_files)} "
        f"in {folder} ({len(completed)} already translated)"
        + (" (resuming)" if args.resume else ""), verbose)
    _write_checkpoint(ckpt_path, folder, args, completed)

    failures: list[str] = []
    _write_state(state_path, folder, args, completed, failures, len(all_files))
    for path in files:
        # Position among ALL media files in the folder, not just the ones
        # still to do, so progress always reads as e.g. 4/5.
        pos = all_files.index(path) + 1
        print(f"[batch {pos}/{len(all_files)}] {path.name}", flush=True)
        args.input = path
        args._batch_folder = folder
        # Record the in-flight file before starting it: a kill mid-file
        # leaves the batch checkpoint pointing at it, and its stage
        # checkpoint records how far it got.
        _write_checkpoint(ckpt_path, folder, args, completed, current=path.name)
        try:
            rc = run_one(args)
        except Exception as exc:  # noqa: BLE001  (one bad file must not stop the batch)
            log(f"  ERROR: {path.name} failed: {exc}", verbose)
            print(f"[batch failed {pos}/{len(all_files)}] {path.name}", flush=True)
            failures.append(f"{path.name}: {exc}")
            _write_checkpoint(ckpt_path, folder, args, completed)
            _write_state(state_path, folder, args, completed, failures, len(all_files))
            continue
        if rc != 0:
            print(f"[batch failed {pos}/{len(all_files)}] {path.name}", flush=True)
            failures.append(f"{path.name}: pipeline exited with code {rc}")
        else:
            completed.append(path.name)
            print(f"[batch done {pos}/{len(all_files)}] {path.name}", flush=True)
            log(f"  Wrote {_batch_output_for(path)}", verbose)
        _write_checkpoint(ckpt_path, folder, args, completed)
        # Keep the in-folder state current after every file, win or lose.
        _write_state(state_path, folder, args, completed, failures, len(all_files))

    print(f"Batch finished: {len(completed)}/{len(all_files)} "
          f"file(s) translated", flush=True)
    for f in failures:
        print(f"FAILED: {f}", file=sys.stderr)
    if not failures:
        ckpt_path.unlink(missing_ok=True)
        (folder / LEGACY_CHECKPOINT_NAME).unlink(missing_ok=True)
        log(f"Batch complete — {WORKSPACE_DIRNAME}/{CHECKPOINT_NAME} removed.", verbose)
    else:
        log(f"Checkpoint kept at {ckpt_path} — re-run with --resume to retry "
            "the failed file(s).", verbose)
    return 1 if failures else 0


def main() -> int:
    args = parse_args()
    if args.update:
        return run_update(args)
    if args.folder:
        return run_batch(args)
    return run_one(args)


def run_one(args) -> int:
    verbose = args.verbose
    _silence_noisy_loggers()

    input_path: Path = args.input.resolve()
    if not input_path.exists():
        print(f"ERROR: input file not found: {input_path}", file=sys.stderr)
        return 2
    if not shutil.which("ffmpeg"):
        print("ERROR: ffmpeg not found on PATH", file=sys.stderr)
        return 2

    output_path, sidecar_path, cache_dir, sidecar_dir = _resolve_run_paths(args, input_path)
    if args.output:
        # Ensure the output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_dir.mkdir(parents=True, exist_ok=True)

    # Load a usable stage checkpoint up front: a newer interrupted run's
    # stage checkpoint takes precedence over the automatic incremental
    # update below, which would otherwise rebuild from an older completed
    # run's cache and orphan the checkpoint.
    batch_folder = _batch_folder_for(args, input_path)
    resume_ckpt = resume_stage = None
    if batch_folder is not None and not args.full:
        resume_ckpt = load_file_checkpoint(batch_folder, input_path, input_path=input_path,
                                           options=_run_options_fingerprint(args))
        if resume_ckpt:
            resume_stage = resume_ckpt["stage"]

    # Automatic incremental update: when a previous run left a sidecar + dub cache
    # and everything that shapes the cached audio still matches (same input file,
    # speaker and languages), skip ASR/translation/diarization/Demucs and rebuild
    # from the cache instead. --full (or --no-unit-cache) forces a full re-render;
    # a first run or a changed setting falls back silently or with a one-line note.
    if not args.full and not args.no_unit_cache and resume_ckpt is None:
        use_update, note = auto_update_decision(
            sidecar_path, cache_dir, input_path=input_path,
            speaker=args.speaker, language=args.language,
            source_language=args.source_language)
        if use_update:
            log("Incremental update: reusing the previous run's sidecar + dub cache "
                "(pass --full to force a full re-render)", verbose)
            return run_update(args)
        if note:
            log(f"Full re-render: {note}", verbose)

    try:
        device, dtype = device_and_dtype(args.device)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    log(f"Device: {device} | dtype: {dtype}", verbose)
    log(f"Input: {input_path}", verbose)
    log(f"Output: {output_path}", verbose)

    # Resolve the translation model: --translate-model can be a subdirectory name
    # under models/ or an absolute/relative path. Default: Hy-MT3-7B.
    translate_model_path = _resolve_translate_model(args)
    if translate_model_path is None:
        return 2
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

    timer = _StageTimer()  # written as <output stem>.stage-timings.json in finally
    diar_started_at: float | None = None  # monotonic start of the background diarize job

    # --- temp dir ---------------------------------------------------------
    # Batch members work in `<folder>/.translate/work/<stem>/` so a stop
    # leaves resumable intermediates inside the picked folder; single-file
    # runs keep the system temp dir (removed on exit, as before).
    run_completed = False  # set only on the successful return; drives cleanup
    if batch_folder is not None and args.full:
        shutil.rmtree(_ws.work_dir(batch_folder, input_path), ignore_errors=True)
    if batch_folder is not None:
        temp_dir = _ws.work_dir(batch_folder, input_path)
        temp_dir.mkdir(parents=True, exist_ok=True)
    else:
        temp_dir = Path(tempfile.mkdtemp(prefix="qwen3_asr_tss_"))
    log(f"Temp dir: {temp_dir}", verbose)
    if resume_stage:
        log(f"  Resuming from stage checkpoint: {resume_stage} "
            "(skipping completed stages)", verbose)
    diar_job = None  # background speaker diarization (collected before the sidecars)

    try:
        # --- Stage 1: Audio extraction + vocal separation + diarization + ASR ---
        log("Stage 1: Extracting audio and transcribing ...", verbose)
        separation_failed = False
        background_path: Path | None = None  # music/effects stem kept under the dub
        if resume_stage is not None:
            # Extraction/separation already finished: reuse the artifacts the
            # stage checkpoint names instead of re-extracting / re-separating.
            arts = resume_ckpt["artifacts"]
            original_audio_path = temp_dir / arts["audio"]
            if arts.get("separated"):
                audio_path = temp_dir / arts["vocals"]
                background_path = temp_dir / arts["background"]
            else:
                audio_path = original_audio_path
        else:
            timer.begin("extract")
            original_audio_path = step_extract_audio(input_path, temp_dir, verbose)
            audio_path = original_audio_path  # voice track: ASR, diarization, clone reference

            # Separate vocals from accompaniment for better ASR accuracy (unless disabled)
            if not args.no_separate_vocals:
                timer.begin("separate")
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
                    separation_failed = True
                    log(f"  WARNING: Vocal separation failed: {e}", verbose)
                    log(f"  Falling back to original audio", verbose)
            if batch_folder is not None:
                _separated_artifacts = {"audio": original_audio_path.name,
                                        "separated": background_path is not None}
                if background_path is not None:
                    _separated_artifacts["vocals"] = str(audio_path.relative_to(temp_dir))
                    _separated_artifacts["background"] = str(background_path.relative_to(temp_dir))
                _checkpoint_write(batch_folder, input_path, args, "separated",
                                  _separated_artifacts)

        # Speaker diarization (unless disabled). DiariZen runs on CPU and its result only
        # feeds the timestamps sidecar, so it runs in the background while ASR, translation
        # and TTS use the GPU; it is collected before the sidecars are written.
        if not args.no_diarize:
            backend = args.diarization_backend or DIARIZATION_BACKEND
            log(f"  Performing speaker diarization ({backend}) in the background ...", verbose)
            try:
                diar_started_at = time.monotonic()
                diar_job = start_diarization(
                    audio_path, num_speakers=args.num_speakers, backend=backend,
                    work_dir=temp_dir / "diarize",
                    timeout=diarization_timeout(probe_duration(input_path)), verbose=verbose)
            except Exception as e:
                log(f"  WARNING: Diarization failed to start: {e}", verbose)
                log(f"  Falling back to single speaker mode", verbose)
                diar_job = None

        if resume_stage in ("asr", "translation", "synthesis"):
            # ASR already ran: rebuild its results from the stage payload
            # instead of loading the ASR model again.
            _asr_payload = _ws.read_json(temp_dir / resume_ckpt["artifacts"]["asr"])
            if _asr_payload is None:
                raise RuntimeError("ASR checkpoint payload is missing or unreadable")
            _restored = deserialize_asr(_asr_payload)
            asr_result, words, n_repaired, units = (_restored["asr_result"],
                                                    _restored["words"],
                                                    _restored["n_repaired"],
                                                    _restored["units"])
            source_text = asr_result.text
            source_language = args.source_language or asr_result.language or "en"
            video_duration = probe_duration(input_path)
            log(f"  Restored {len(units)} dubbing unit(s) from the ASR checkpoint", verbose)
        else:
            # Load ASR model. max_new_tokens caps the transcript of each <=180 s chunk; the
            # library default (512) silently drops the end of a chunk of continuous speech.
            # max_inference_batch_size=1 aligns one <=180 s chunk at a time: the library
            # default (32) pads a batch into one aligner forward pass whose
            # vocab x positions logits matrix MPS rejects on long files.
            timer.begin("asr")
            asr_model = Qwen3ASRModel.from_pretrained(
                str(ASR_MODEL_PATH),
                forced_aligner=str(FORCED_ALIGNER_MODEL_PATH),
                forced_aligner_kwargs={"device_map": device, "dtype": dtype},
                device_map=device,
                dtype=dtype,
                max_new_tokens=ASR_MAX_NEW_TOKENS,
                max_inference_batch_size=ASR_ALIGN_BATCH_SIZE,
            )
            log(f"  ASR model on: {asr_model.device}", verbose)

            # Transcribe
            asr_result = step_transcribe(asr_model, audio_path, verbose,
                                         language=args.source_language)
            source_text = asr_result.text
            source_language = args.source_language or asr_result.language or "en"
            if not source_text.strip():
                log("ASR produced empty text — nothing to translate.", verbose)
                return 1

            # Free the ASR model before loading the translation model.
            log("  Freeing ASR model ...", verbose)
            del asr_model
            _free_model()

            # --- Stage 2: Dubbing units + translation --------------------------------
            log("Stage 2: Chunking and translating ...", verbose)
            timer.begin("chunking")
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
            if batch_folder is not None:
                _asr_artifacts = dict(resume_ckpt["artifacts"]) if resume_ckpt else {
                    "audio": original_audio_path.name,
                    "separated": background_path is not None}
                if background_path is not None:
                    _asr_artifacts["vocals"] = str(audio_path.relative_to(temp_dir))
                    _asr_artifacts["background"] = str(background_path.relative_to(temp_dir))
                try:
                    write_json_atomic(temp_dir / "asr.json", serialize_asr(
                        source_text, source_language,
                        asr_result.time_stamps.items, words, n_repaired, units))
                except Exception as e:  # noqa: BLE001 - best effort, never fail the run
                    log(f"  WARNING: could not write ASR checkpoint payload ({e})", verbose)
                else:
                    _checkpoint_write(batch_folder, input_path, args, "asr",
                                      {**_asr_artifacts, "asr": "asr.json"})

        chunks = [u.text for u in units]
        chunk_ranges = [(u.start, u.end) for u in units]
        # Each unit's dub may play until the next unit starts.
        slots = [max(0.3, u.next_start - u.start - PLACEMENT_GAP) for u in units]
        max_shift = args.max_tempo_shift if not args.no_tempo_match else 0.0
        is_clone = str(args.speaker).strip().lower() == "clone"

        # Measure the TTS speaker's real chars/sec on a probe line so the slot
        # capacities reflect the voice that will speak the lines (adds one TTS load/
        # synthesis cycle). On by default, including Clone (probed through the
        # voice-clone path with the reference audio/transcript); --no-calibrate-tts-rate
        # falls back to the static per-language estimate.
        measured_rate: float | None = None
        if resume_stage not in ("translation", "synthesis") and not args.no_calibrate_tts_rate:
            timer.begin("calibrate")
            log("  Calibrating TTS speaking rate ...", verbose)
            cal_model = _load_tts_model(TTS_MODEL_PATH, BASE_TTS_MODEL_PATH, args.speaker,
                                        device, dtype, verbose)
            if cal_model is not None:
                measured_rate = calibrate_chars_per_second(
                    cal_model, args.speaker, args.language, verbose,
                    ref_audio=str(audio_path) if is_clone else None,
                    ref_text=source_text if is_clone else None)
                del cal_model
                _free_model()

        # Per-unit slot capacity: the chars the voice can say in the slot at its natural
        # pace. Translations longer than the capacity are never rewritten - placement
        # speeds them up (up to 1 + max_shift) and pushes if needed; units beyond the
        # ceiling (classify_unit_fit: "suspect") are re-translated on their own as a
        # window-bleed check.
        rate_base = measured_rate if measured_rate else _chars_per_second(args.language)
        capacities = [max(20.0, s * rate_base * BUDGET_SAFETY_FACTOR) for s in slots]

        if resume_stage in ("translation", "synthesis"):
            _tr_payload = _ws.read_json(temp_dir / resume_ckpt["artifacts"]["translation"])
            if _tr_payload is None:
                raise RuntimeError("Translation checkpoint payload is missing or unreadable")
            translated = list(_tr_payload.get("translated", []))
            brief = _tr_payload.get("brief", "")
            translate_info = _tr_payload.get("translate_info") or {}
            log(f"  Restored {len(translated)} translation(s) from the translation checkpoint",
                verbose)
        else:
            # Load translation model (the snapshot was validated in
            # _resolve_translate_model; _load_translation_model still guards
            # against a snapshot that became incomplete mid-run).
            timer.begin("translate")
            trans_model, trans_tok = _load_translation_model(translate_model_path, device,
                                                              dtype, verbose)
            if trans_model is None or trans_tok is None:
                print(f"ERROR: could not load translation model from {translate_model_path}; "
                      "check the snapshot is complete (see the missing-files check above).",
                      file=sys.stderr)
                return 2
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
            if batch_folder is not None:
                try:
                    write_json_atomic(temp_dir / "translation.json",
                                      serialize_translation(translated, brief, translate_info))
                except Exception as e:  # noqa: BLE001 - best effort, never fail the run
                    log(f"  WARNING: could not write translation checkpoint payload ({e})",
                        verbose)
                else:
                    _tr_artifacts = {"audio": original_audio_path.name,
                                     "separated": background_path is not None}
                    if background_path is not None:
                        _tr_artifacts["vocals"] = str(audio_path.relative_to(temp_dir))
                        _tr_artifacts["background"] = str(background_path.relative_to(temp_dir))
                    _tr_artifacts.update({"asr": "asr.json", "translation": "translation.json"})
                    _checkpoint_write(batch_folder, input_path, args, "translation",
                                      _tr_artifacts)

        # Keep one aligner-free ASR model resident across the QA stages (speech QA,
        # track QA, final-track gate) instead of loading and freeing it three times,
        # when the system has the headroom for it: a QA retry can load the translation
        # model beside it, so residency is guarded by free memory. Without the
        # headroom the QA steps load and free the ASR model themselves.
        timer.begin("qa_asr_load")
        qa_asr = None
        if not args.no_qa and _resident_qa_asr_fits():
            qa_asr = _load_asr_model(ASR_MODEL_PATH, device, dtype, verbose)
            if qa_asr is not None:
                log("  Keeping the ASR model resident across the QA stages", verbose)
            else:
                log("  WARNING: resident ASR model failed to load; QA steps load their own",
                    verbose)

        # --- Stage 3: TTS synthesis + speech QA ----------------------------------
        log("Stage 3: Synthesizing translated speech ...", verbose)
        timer.begin("speech_qa")
        ref_audio = str(audio_path) if is_clone else None
        
        if is_clone:
            log("  Voice-clone mode: using Qwen3-TTS Base model.", verbose)

        if resume_stage == "synthesis":
            _synth_payload = _ws.read_json(temp_dir / resume_ckpt["artifacts"]["synthesis"])
            if _synth_payload is None:
                raise RuntimeError("Synthesis checkpoint payload is missing or unreadable")
            _synth = deserialize_synthesis(_synth_payload, temp_dir)
            translated = _synth["translated"]
            chunk_audios = _synth["chunk_audios"]
            kept_idx = _synth["kept_idx"]
            unit_meta = _synth["unit_meta"]
            unit_speakers = _synth["unit_speakers"]
            # The checkpoint stores post-filter lists; filter units/chunks
            # by the original kept_idx and keep it as-is, exactly as the
            # fresh path does - the sidecar loop uses it to map kept units
            # back to their pre-filter indices for QA/terminology flags.
            units = [units[i] for i in kept_idx]
            chunks = [chunks[i] for i in kept_idx]
            chunk_ranges = [chunk_ranges[i] for i in kept_idx]
            slots = [slots[i] for i in kept_idx]
            log(f"  Restored {len(chunk_audios)} synthesized unit(s) from the "
                "synthesis checkpoint", verbose)
            speaker_segments = []
        else:
            speaker_segments: list[tuple[float, float, str]] = []
            unit_speakers: list[str] | None = None
        if resume_stage != "synthesis" and args.per_speaker_voices and not is_clone:
            if diar_job is not None:
                log("  Waiting for diarization to assign per-speaker voices ...", verbose)
                try:
                    speaker_segments = finish_diarization(diar_job, verbose)
                except Exception as e:
                    log(f"  WARNING: diarization failed ({e}); using a single voice", verbose)
                    speaker_segments = []
                _record_diarize_elapsed(timer, diar_started_at)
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
        if resume_stage != "synthesis":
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
                asr_model=qa_asr,
                # Clone: the reference audio's transcript enables the in-context
                # cloning path (x_vector_only is the lower-quality fallback).
                ref_text=source_text if is_clone else None,
                steady_delivery=not args.no_steady_delivery,
            )
            # Units that produced no audio are dropped; keep everything else aligned.
            units = [units[i] for i in kept_idx]
            chunks = [chunks[i] for i in kept_idx]
            chunk_ranges = [chunk_ranges[i] for i in kept_idx]
            slots = [slots[i] for i in kept_idx]
            if unit_speakers:
                unit_speakers = [unit_speakers[i] for i in kept_idx]
            if batch_folder is not None:
                # Persist each synthesized unit so a stop during Stage 4 (or
                # later) resumes here instead of re-running TTS.
                try:
                    synth_dir = temp_dir / "synth"
                    synth_dir.mkdir(parents=True, exist_ok=True)
                    wav_names = []
                    for k, (wav, sr) in enumerate(chunk_audios):
                        name = f"unit_{k:06d}.wav"
                        step_write_audio(np.asarray(wav), sr, synth_dir / name, False,
                                         subtype="FLOAT")
                        wav_names.append(f"synth/{name}")
                    write_json_atomic(temp_dir / "synthesis.json", serialize_synthesis(
                        translated, chunk_audios, kept_idx, unit_meta, unit_speakers,
                        wav_names))
                except Exception as e:  # noqa: BLE001 - best effort, never fail the run
                    log(f"  WARNING: could not write synthesis checkpoint ({e})", verbose)
                else:
                    _synth_artifacts = {"audio": original_audio_path.name,
                                        "separated": background_path is not None}
                    if background_path is not None:
                        _synth_artifacts["vocals"] = str(audio_path.relative_to(temp_dir))
                        _synth_artifacts["background"] = str(background_path.relative_to(temp_dir))
                    _synth_artifacts.update({"asr": "asr.json", "translation": "translation.json",
                                             "synthesis": "synthesis.json"})
                    _checkpoint_write(batch_folder, input_path, args, "synthesis",
                                      _synth_artifacts)

        # --- Stage 4: Assemble and mux -----------------------------------------
        log("Stage 4: Assembling final track ...", verbose)
        timer.begin("assemble")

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
                                   max_tempo_shift=args.max_tempo_shift,
                                   allow_extreme_tempo=args.allow_extreme_tempo,
                                   tail_max_speedup=args.tail_max_speedup,
                                   normalize_pitch=not args.no_steady_delivery)

        full_wav, sr, placements = assemble(chunk_audios)

        # Verify the assembled track with an ASR round-trip where each unit actually
        # plays: units that don't match are re-translated with feedback (no longer than
        # before), re-synthesized, and the track is rebuilt. This is the last chance to
        # fix the translation before it goes out.
        track_qa_report = None
        if not args.no_qa:
            timer.begin("track_qa")
            (full_wav, sr, translated, placements, all_passed, track_qa_report) = step_track_qa(
                full_wav, sr, chunk_audios, translated, chunks, placements,
                (source_language, args.language), args.speaker, ref_audio, assemble,
                translate_model_path, ASR_MODEL_PATH,
                (TTS_MODEL_PATH, BASE_TTS_MODEL_PATH), device, dtype, verbose, brief,
                fast_flags=[bool(m and m.get("fast")) for m in unit_meta],
                phrase_level=not args.no_phrase_level,
                slots=slots, max_tempo_shift=max_shift,
                unit_speakers=unit_speakers,
                asr_model=qa_asr,
                ref_text=source_text if is_clone else None,
                steady_delivery=not args.no_steady_delivery,
            )
            if not all_passed:
                log("  WARNING: track QA could not verify all chunks; using best effort",
                    verbose)

        # Mix the dub over the original soundtrack: the dub is loudness-matched to the
        # original dialogue, the separated background (music/effects) stays at full
        # level, and the original voice sits --original-volume under the dub (ducked
        # while the dub plays unless --no-duck).
        # Final ASR gate over the finished translated track (the dry, level-matched
        # dub stem - no original-voice bed underneath to confuse the ASR): whole-
        # track coverage catches cut-off/dropped dubbing (fast source speech), and
        # per-unit windows localize a failure. A failed gate triggers one repair
        # pass over only the failed unit windows (re-translate, re-synthesize,
        # re-assemble, re-mix, re-verify); the report goes into the quality sidecar.
        final_verification = None
        if not args.no_qa:
            timer.begin("verify")

            def _mix_one(wav, sr_):
                return mix_dub_over_original(
                    wav, sr_, audio_path, background_path,
                    voice_volume=max(0.0, args.original_volume) / 100.0,
                    work_dir=temp_dir, verbose=verbose,
                    duck_depth=0.0 if args.no_duck else ORIGINAL_DUCK_DEPTH)

            (full_wav, sr, dub_wav, bed_wav, chunk_audios, translated, placements,
             final_verification) = step_repair_final_track(
                full_wav, sr, chunk_audios, translated, chunks, placements,
                (source_language, args.language), args.speaker, ref_audio, assemble,
                _mix_one, translate_model_path, ASR_MODEL_PATH,
                (TTS_MODEL_PATH, BASE_TTS_MODEL_PATH), device, dtype, verbose, brief,
                fast_flags=[bool(m and m.get("fast")) for m in unit_meta],
                phrase_level=not args.no_phrase_level,
                slots=slots, max_tempo_shift=max_shift,
                unit_speakers=unit_speakers,
                asr_model=qa_asr, ref_text=source_text if is_clone else None,
                steady_delivery=not args.no_steady_delivery)
        else:
            timer.begin("mix")
            full_wav, dub_wav, bed_wav = mix_dub_over_original(
                full_wav, sr, audio_path, background_path,
                voice_volume=max(0.0, args.original_volume) / 100.0,
                work_dir=temp_dir, verbose=verbose,
                duck_depth=0.0 if args.no_duck else ORIGINAL_DUCK_DEPTH)

        # The resident ASR model has served every QA gate; free it before the
        # cache/sidecar/mux tail so the device is quiet for the rest of the run.
        if qa_asr is not None:
            del qa_asr
            _free_model()

        timer.begin("cache_and_loudness")
        # Persist the per-run dubbing cache (per-unit dub audio + vocal/accompaniment
        # stems + a manifest with content hashes over each unit's editable fields) so a
        # later `--update` can re-synthesize only the units that changed instead of
        # redoing ASR / translation / diarization / Demucs / TTS for the whole video.
        # Best-effort: a cache failure must never fail an otherwise good run.
        # `dubcache_rel` gates the sidecar's `audio` pointer below, so it is set only
        # when the cache actually exists (never a dangling pointer).
        dubcache_rel = None
        if not args.no_unit_cache:
            try:
                if write_dub_cache(
                        cache_dir,
                        units=units, translated=translated, chunk_audios=chunk_audios,
                        placements=placements, unit_meta=unit_meta, slots=slots,
                        chunk_ranges=chunk_ranges, unit_speakers=unit_speakers,
                        speaker=args.speaker, vocals_path=audio_path,
                        background_path=background_path, source_language=source_language,
                        target_language=args.language, total_duration=total_duration,
                        input_path=input_path,
                        demucs_model=None if args.no_separate_vocals else args.demucs_model,
                        max_tempo_shift=max_shift, phrase_level=not args.no_phrase_level,
                        qa_mode="verify" if not args.no_qa else "off",
                        ducking=not args.no_duck, original_volume=args.original_volume,
                        verbose=verbose) is not None:
                    dubcache_rel = f"{output_path.stem}.dubcache"
            except Exception as e:  # noqa: BLE001
                log(f"  WARNING: dub cache write failed ({e}); continuing without it", verbose)

        if args.keep_temp:
            # Stems for inspection / tests/eval_speech_rate.py --temp-dir (same scale as the mix).
            step_write_audio(dub_wav, sr, temp_dir / "dub.wav", False, subtype="FLOAT")
            step_write_audio(bed_wav, sr, temp_dir / "bed.wav", False, subtype="FLOAT")
        dub_stem_tmp = _capture_dub_stem(dub_wav, sr, temp_dir, verbose)
        del dub_wav, bed_wav

        # Write audio as float: peaks above full scale must survive until the limiter.
        translated_wav = temp_dir / "translated.wav"
        step_write_audio(full_wav, sr, translated_wav, verbose, subtype="FLOAT")

        # Loudness normalization: match the original soundtrack's loudness (EBU R128),
        # clamped to a sane range; override with --target-lufs. The limiter inside
        # normalize_loudness keeps peaks below full scale, so it also runs (at the mix's
        # own loudness) when the original cannot be measured.
        # The target is measured on the input file natively, NOT on the 16 kHz mono
        # extraction: on stereo sources with uncorrelated channels the mono downmix
        # measures ~3 LU lower than the stereo mix the listener actually hears, and
        # normalizing to it leaves the dub audibly quieter than the original dialogue
        # (the --update path measures input_path for the same reason).
        target_lufs = args.target_lufs
        if target_lufs is None:
            measured_orig = _measure_loudness(input_path)
            if not measured_orig or "input_i" not in measured_orig:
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

        _finalize_dub_stem(dub_stem_tmp, output_path, target_lufs, sr, verbose,
                           sidecar_dir=sidecar_dir)

        # Measure audio quality on the final track (what goes into the MKV) and warn if suspicious.
        final_wav, final_sr = sf.read(str(translated_wav), dtype="float32", always_2d=False)
        quality_metrics = measure_audio_quality(np.asarray(final_wav, dtype=np.float32), final_sr, verbose)
        del final_wav
        quality_metrics["separated"] = background_path is not None
        if separation_failed:
            quality_metrics["separation"] = "failed_fallback_to_original_audio"
        if track_qa_report is not None:
            quality_metrics["track_qa"] = track_qa_report
        if final_verification is not None:
            quality_metrics["final_track_verification"] = final_verification
        quality_metrics["quality_status"] = (
            "not_checked" if final_verification is None
            else "passed" if final_verification.get("passed") else "failed")
        log(f"  Audio quality: peak={quality_metrics['peak_dbfs']:.1f} dBFS, "
            f"RMS={quality_metrics['rms_dbfs']:.1f} dBFS, "
            f"crest={quality_metrics['crest_factor_db']:.1f} dB, "
            f"clipping={quality_metrics['clipping_rate']:.2%}", verbose)

        # Write quality metrics sidecar (JSON) into the sidecar dir.
        quality_path = sidecar_dir / (output_path.stem + ".quality.json")
        quality_path.write_text(json.dumps(quality_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"Wrote quality metrics: {quality_path}", verbose)

        timer.begin("sidecars")
        # Collect the background speaker diarization (single-speaker fallback on failure).
        # Already collected in Stage 3 when --per-speaker-voices waited for it.
        if diar_job is not None:
            speaker_segments = finish_diarization(diar_job, verbose)
            _record_diarize_elapsed(timer, diar_started_at)
            diar_job = None
            if not speaker_segments:
                log("  No speaker segments found, using single speaker mode", verbose)

        # Write timestamps sidecar
        step_write_timestamps(asr_result, output_path, verbose, speaker_segments=speaker_segments,
                              repaired_runs=n_repaired, sidecar_dir=sidecar_dir)
        
        # Write translated-text sidecar (for subtitles). kept_idx maps the kept units
        # back to their pre-filter positions, so translation-QA failures and terminology
        # flags (indexed before filtering) can be attached per unit for human review.
        qa_failed_set = set(translate_info.get("qa_failed_indices", []))
        condensed_set = set(translate_info.get("condensed_indices", []))
        surviving_violations = translate_info.get("surviving_violations", {})
        risky_by_chunk = translate_info.get("risky_by_chunk", [])
        term_flags = translate_info.get("terminology_flags", [])
        term_by_chunk: dict[int, list[str]] = {}
        for flag in term_flags:
            head = flag.split(":", 1)[0]          # "chunk 12"
            if head.startswith("chunk "):
                try:
                    term_by_chunk.setdefault(int(head.split()[1]), []).append(flag.split(":", 1)[1].strip())
                except (ValueError, IndexError):
                    pass
        track_qa_by_unit = {}
        if track_qa_report:
            for u in track_qa_report.get("units", []):
                if isinstance(u.get("unit"), int) and 1 <= u["unit"] <= len(kept_idx):
                    track_qa_by_unit[u["unit"] - 1] = {
                        "track_qa_wer": u.get("wer"), "track_qa_cer": u.get("cer"),
                        "track_qa_passed": u.get("passed")}
        unit_info = []
        for k, (orig_i, u, p, m) in enumerate(zip(kept_idx, units, placements, unit_meta)):
            spk = unit_speakers[k] if unit_speakers and k < len(unit_speakers) else args.speaker
            slot = chunk_ranges[k] if k < len(chunk_ranges) else (0.0, 0.0)
            unit_info.append({
                "source": u.text, "words": [u.first, u.last],
                "dub_start": round(p["start"], 3), "dub_end": round(p["end"], 3),
                "speed": round(p["speed"], 3), "natural_s": round(p["natural"], 3),
                "drift_s": round(p["drift"], 3),
                "fast_pace": bool(m and m.get("fast")),
                "condensed": 1 if orig_i in condensed_set
                             else (int(m.get("condensed", 0)) if m else 0),
                # ASR round-trip evidence from the speech-QA loop (kept version).
                "speech_qa_wer": m.get("wer") if m else None,
                "speech_qa_cer": m.get("cer") if m else None,
                "speech_qa_similarity": m.get("similarity") if m else None,
                "speech_qa_verified": bool(m and m.get("verified")),
                **track_qa_by_unit.get(k, {}),
                "translation_qa_failed": orig_i in qa_failed_set,
                # Numbers / pinned renderings still wrong after the fix attempt.
                "surviving_violations": surviving_violations.get(orig_i, []),
                "terminology": term_by_chunk.get(orig_i, []),
                # Source terms the glossary could not verify that this unit mentions
                # (their renderings are unpinned; the unit went through review).
                "unverified_terms": risky_by_chunk[orig_i]
                                    if orig_i < len(risky_by_chunk) else [],
                "speaker": spk,
                "translation_mode": translate_info.get("mode", ""),
                # Which semantic QA signal ran for this translation ("available" /
                # "unavailable" / "not_used"): an "unavailable" run decided chunks
                # on back-translation overlap alone.
                "embedding_qa": translate_info.get("embedding_qa", ""),
                # Identity block mirroring the dubcache manifest: content hashes over
                # the editable fields plus (when cached) a pointer at the unit's audio,
                # so update mode can map an edited sidecar entry back to its cached unit.
                **unit_cache_refs(k, translated[k], spk, slot, dubcache_rel),
            })
        step_write_translated(translated, chunk_ranges, output_path, args.language, verbose,
                              extra=unit_info, sidecar_dir=sidecar_dir)
        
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
                phrase_timings=[m.get("phrases") if m else None for m in unit_meta],
                sidecar_dir=sidecar_dir)
        
        # Mux
        timer.begin("mux")
        step_mux(input_path, translated_wav, output_path, temp_dir, source_language, args.language, verbose, subtitle_path)

        if _strict_qa_failed(args, final_verification):
            log("FAILED (--strict-qa): final-track verification did not pass; "
                "output and sidecars were still written", verbose)
            return 1
        # Final cleanup (only a successful return drops the resumable work dir)
        run_completed = True
        log("Done.", verbose)
        return 0
    finally:
        # Stage timings into the sidecar dir (best effort: never mask a run result).
        timer.write(sidecar_dir / (output_path.stem + ".stage-timings.json"))
        log(f"Wrote stage timings: {sidecar_dir / (output_path.stem + '.stage-timings.json')}", verbose)
        # Never leave a background diarization worker running (e.g. after an error).
        cancel_diarization(diar_job)
        if batch_folder is not None:
            if args.keep_temp:
                log(f"Keeping workspace work dir: {temp_dir}", verbose)
            elif run_completed:
                shutil.rmtree(temp_dir, ignore_errors=True)
                log(f"Workspace work dir removed: {temp_dir}", verbose)
            else:
                # Failed/stopped: keep the stage checkpoints so the next
                # batch run resumes this file at the next stage.
                log(f"Keeping workspace work dir for resume: {temp_dir}", verbose)
        else:
            _cleanup_temp_dir(temp_dir, args.keep_temp, verbose)


if __name__ == "__main__":
    sys.exit(main())

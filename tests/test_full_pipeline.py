#!/usr/bin/env python3
"""Test the full voice-translation pipeline end-to-end.

This test runs the complete pipeline and verifies each stage produces expected
output, with special attention to the vocal separation step that feeds into
diarization.

Pipeline flow (mirrors pipeline.py, the production path):
  1. Extract audio from video
  2. Demucs vocal separation → produces vocals.wav and accompaniment.wav
  3. Speaker diarization (runs on the vocals.wav track from step 2; DiariZen runs
     on CPU in the background, like pipeline.py, and is collected before the sidecars)
  4. ASR transcription (runs on vocals.wav)
  5. Dubbing units (sentence-level, from the aligned words) + full-context translation
     (numbered segments in context windows, split back per unit; length is never a
     translation constraint)
  6. Speech QA: synthesize, fit each unit into its time slot (fast pace, extra
     rendition; overflow is sped up / pushed at placement), verify with an ASR round-trip
  7. Track assembly with place_dub_units (a unit never overwrites another; tempo
     matching stretches overflow instead of pushing later units off their timing)
  8. Mix over the original soundtrack + final ASR verification of the translated
     track (whole-track coverage gate); a dry dub-stem sidecar (<output>.dub.wav,
     loudness-matched to the product) is written beside the output so
     tests/test_dubbing_quality.py can measure dub fidelity without the bed
  9. Subtitle generation (unit-level cues following the dub)
  10. Sidecar JSONs (timestamps + translated text with placement info, as
      production writes them - tests/eval_speech_rate.py scores these)
  11. Mux into output video (with embedded subtitles)

Usage:
    .venv/bin/python tests/test_full_pipeline.py <input.mkv> [output.mkv]
    .venv/bin/python tests/test_full_pipeline.py  # uses bundled test input

Generated artifacts (output video, SRT, sidecars, results JSON/HTML) go to
tests/outputs/ by default and are removed before each run, so tests/ never
accumulates stale outputs.

The test validates:
  - Demucs vocal separation produces valid vocals.wav and accompaniment.wav
  - The separated vocals track is used for diarization (not the original mixed audio)
  - Speaker diarization finds speaker segments in the vocals track
  - Translation produces non-empty translated text
  - Speech QA synthesizes audio for every unit and verifies it
  - The finished translated track carries the translation (final ASR gate:
    whole-track coverage + similarity; cut-off or garbled dubbing fails the test)
  - Audio quality metrics (peak, RMS, clipping, loudness)
  - Output file creation and structure
  - Subtitle generation and embedding
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

# Import pipeline modules
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vtlib import (
    ASR_MODEL_PATH, TTS_MODEL_PATH, TRANSLATE_MODEL_PATH,
    FORCED_ALIGNER_MODEL_PATH, BASE_TTS_MODEL_PATH,
    DEMUCS_MODEL, DIARIZATION_BACKEND,
    DEFAULT_SPEAKER, DEFAULT_LANGUAGE,
    DEFAULT_AUDIO_SR,
    ORIGINAL_BLEND_VOLUME, ASR_MAX_NEW_TOKENS, ASR_ALIGN_BATCH_SIZE,
    ORIGINAL_DUCK_DEPTH, BUDGET_SAFETY_FACTOR,
    TEMPO_MAX_SHIFT, PLACEMENT_GAP, SPEECH_QA_MIN_SIMILARITY,
)
from vtlib.media import (
    step_extract_audio, probe_duration, probe_audio_stream_count,
    step_write_audio, normalize_loudness,
)
from vtlib.separate import separate_vocals
from vtlib.diarize import (
    start_diarization, finish_diarization, cancel_diarization, diarization_timeout,
)
from vtlib.asr import step_transcribe
from vtlib.translate import step_translate, _free_embedding_model
from vtlib.units import restore_punctuation, repair_word_timings, build_dub_units
from vtlib.qa import step_repair_final_track, step_speech_qa, step_track_qa
from vtlib.track import place_dub_units, mix_dub_over_original, _read_mono
from vtlib.output import step_write_unit_subtitles, step_write_timestamps, step_write_translated
from vtlib.text import _chars_per_second
from vtlib.util import log


def _resolve_device() -> tuple[str, Any]:
    """Pick the compute device and model dtype (mirrors pipeline.py).

    Prefers the Apple GPU (MPS), then CUDA, then CPU. Returns (device, dtype).
    """
    import torch
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    return device, dtype


def _free_model() -> None:
    """Release device memory after the caller dropped its model references.

    `gc.collect()` alone does not release device (MPS/CUDA) memory, so the next
    model load can OOM. Mirrors pipeline.py's _free_model: callers `del` their
    variables first (a `del` inside this function would only drop its own
    reference); this then collects them and empties the device cache.
    """
    import gc
    import torch
    gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and torch.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def _probe_audio_quality(wav_path: Path) -> dict:
    """Measure audio quality metrics."""
    data, sr = sf.read(str(wav_path), dtype='float32')
    if data.ndim > 1:
        data = data.mean(axis=1)
    
    peak = float(np.max(np.abs(data)))
    rms = float(np.sqrt(np.mean(data ** 2)))
    peak_db = 20 * np.log10(peak) if peak > 1e-6 else -120.0
    rms_db = 20 * np.log10(rms) if rms > 1e-6 else -120.0
    crest_db = peak_db - rms_db
    
    clip = np.sum(np.abs(data) >= 0.999)
    clip_rate = float(clip) / max(len(data), 1)
    
    return {
        "peak_dbfs": round(peak_db, 2),
        "rms_dbfs": round(rms_db, 2),
        "crest_dbfs": round(crest_db, 2),
        "clipping_rate": round(clip_rate, 6),
        "duration_s": round(len(data) / sr, 3)
    }


def _capture_dub_stem(dub_wav: np.ndarray, sr: int, temp_dir: Path, verbose: bool):
    """Write the dry dub stem (the level-matched dub, no original-voice bed) to a temp wav.

    Mirrors pipeline.py's _capture_dub_stem. Returns the path, or None on failure.
    It is the source of the `<output>.dub.wav` sidecar that tests/test_dubbing_quality.py
    measures dub fidelity (alignment / coverage / tempo / energy) against, so the
    ducked original-voice bed does not inflate alignment or mask gaps in the dub.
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


def _finalize_dub_stem(stem_path, output_path: Path, target_lufs, sr: int, verbose: bool):
    """Loudness-match the dub stem to the product and park it beside the output.

    Mirrors pipeline.py's _finalize_dub_stem. Normalizes to the product's final
    target loudness so its level matches the source for the energy check, then
    moves it to `<output>.dub.wav`. Best effort: a failure here must never fail
    an otherwise good run.
    """
    if stem_path is None:
        return
    try:
        if target_lufs is not None:
            normalize_loudness(stem_path, target_lufs, sr, verbose)
        dest = output_path.parent / (output_path.stem + ".dub.wav")
        shutil.move(str(stem_path), str(dest))
        log(f"Wrote dub-stem sidecar: {dest}", verbose)
    except Exception as e:  # noqa: BLE001
        log(f"  WARNING: dub-stem sidecar write failed ({e})", verbose)


def _clean_previous_outputs(output_path: Path, input_path: Path) -> None:
    """Remove artifacts from any previous run so results reflect only this one.

    Deletes the output video and every file the test writes next to it (subtitles,
    timestamps/translated sidecars, results JSON, viewer HTML). Never touches the
    input file itself.
    """
    if output_path.resolve() == input_path.resolve():
        return  # refuse to delete the input
    for stale in (output_path,
                  output_path.with_suffix(".srt"),
                  output_path.parent / (output_path.stem + ".timestamps.json"),
                  output_path.parent / (output_path.stem + ".translated.json"),
                  output_path.parent / (output_path.stem + ".dub.wav"),
                  output_path.parent / "pipeline_test_results.json",
                  output_path.parent / "pipeline_test_viewer.html"):
        stale.unlink(missing_ok=True)


def test_full_pipeline(input_path: Path, output_path: Path | None = None,
                       verbose: bool = True,
                       translate_model: Path | None = None) -> tuple[bool, dict]:
    """Run the full pipeline and verify each stage.

    `translate_model` overrides the translation model (models/ subdir name or
    path, resolved the same way as pipeline.py's --translate-model); the
    default is vtlib.config.TRANSLATE_MODEL_PATH.
    """
    translate_path = translate_model or TRANSLATE_MODEL_PATH
    results = {
        "stages": {},
        "checks": {},
        "timing": {}
    }
    
    t_start = time.time()
    device, dtype = _resolve_device()
    diar_job = None
    speaker_segments: list[tuple[float, float, str]] = []
    
    # --- Stage 0: Validate input ---
    if not input_path.exists():
        return False, {"error": f"Input file not found: {input_path}"}
    
    if output_path is None:
        output_path = input_path.with_name(input_path.stem + ".test_output.mkv")

    # The default output lives in tests/outputs/; make sure the directory exists.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Start clean: remove artifacts from any previous run so this run's results
    # (and the speech-rate evaluation downstream) only ever see fresh outputs.
    _clean_previous_outputs(output_path, input_path)
    
    input_duration = probe_duration(input_path)
    results["input"] = {
        "path": str(input_path),
        "duration_s": round(input_duration, 3),
        "size_bytes": input_path.stat().st_size
    }
    
    # --- Stage 1: Audio extraction ---
    t0 = time.time()
    temp_dir = Path(tempfile.mkdtemp(prefix="pipeline_test_"))
    
    try:
        # Extract audio from video
        audio_path = step_extract_audio(input_path, temp_dir, verbose)
        background_path = None  # accompaniment stem, kept under the dub (as in pipeline.py)
        results["stages"]["extract"] = {
            "status": "ok",
            "duration_s": round(time.time() - t0, 3)
        }
        
        # --- Stage 2: Demucs vocal separation (MUST happen before diarization) ---
        # This separates the vocals from the accompaniment, so diarization
        # only sees the speech track.
        t0 = time.time()
        try:
            vocals_path, accompaniment_path = separate_vocals(
                audio_path, temp_dir / "separated",
                model=DEMUCS_MODEL,
                verbose=verbose
            )
            
            # Verify separation produced valid files
            vocals_info = _probe_audio_quality(vocals_path)
            accompaniment_info = _probe_audio_quality(accompaniment_path)
            
            results["stages"]["separate"] = {
                "status": "ok",
                "duration_s": round(time.time() - t0, 3),
                "vocals": vocals_info,
                "accompaniment": accompaniment_info
            }
            
            # CRITICAL: Use the separated vocals for the rest of the pipeline
            # (diarization, ASR, etc.); the accompaniment goes under the dub.
            audio_path = vocals_path
            background_path = accompaniment_path

        except Exception as e:
            results["stages"]["separate"] = {
                "status": "failed",
                "error": str(e),
                "duration_s": round(time.time() - t0, 3)
            }
            # Fall back to original audio if separation fails
            audio_path = audio_path
        
        # --- Stage 3: Speaker diarization (using the separated vocals) ---
        # Diarization runs on the vocals track from Demucs, not the original mixed audio.
        # Like pipeline.py, DiariZen runs on CPU in the background while ASR/translation/
        # TTS use the GPU; it is collected before the sidecars are written (stage 8b).
        t0 = time.time()
        try:
            # Verify we're using the vocals track
            if audio_path.name != "vocals.wav":
                raise RuntimeError(f"Expected to use vocals.wav, got {audio_path.name}")

            diar_job = start_diarization(
                audio_path, verbose=verbose, backend=DIARIZATION_BACKEND,
                work_dir=temp_dir / "diarize",
                timeout=diarization_timeout(input_duration),
            )
        except Exception as e:
            results["stages"]["diarize"] = {
                "status": "failed",
                "error": str(e),
                "duration_s": round(time.time() - t0, 3)
            }
        
        # --- Stage 4: ASR transcription ---
        t0 = time.time()
        try:
            # Load ASR model
            from qwen_asr import Qwen3ASRModel
            
            asr_model = Qwen3ASRModel.from_pretrained(
                str(ASR_MODEL_PATH),
                forced_aligner=str(FORCED_ALIGNER_MODEL_PATH),
                forced_aligner_kwargs={"device_map": device, "dtype": dtype},
                device_map=device,
                dtype=dtype,
                max_new_tokens=ASR_MAX_NEW_TOKENS,
                max_inference_batch_size=ASR_ALIGN_BATCH_SIZE,
            )
            
            asr_result = step_transcribe(asr_model, audio_path, verbose)
            
            if not asr_result.text.strip():
                results["stages"]["asr"] = {
                    "status": "failed",
                    "error": "ASR produced empty text",
                    "duration_s": round(time.time() - t0, 3)
                }
                return False, results
            
            results["stages"]["asr"] = {
                "status": "ok",
                "duration_s": round(time.time() - t0, 3),
                "language": asr_result.language,
                "text_length": len(asr_result.text),
                "text_preview": asr_result.text[:200]
            }
            
            # Free ASR model
            del asr_model
            _free_model()
            
        except Exception as e:
            results["stages"]["asr"] = {
                "status": "failed",
                "error": str(e),
                "duration_s": round(time.time() - t0, 3)
            }
            return False, results
        
        # --- Stage 5: Dubbing units + translation (production path) ---
        # Units are sentence-level segments built from the aligned words (the same
        # build_dub_units pipeline.py uses), so the test exercises the real timing,
        # budget and placement path instead of the simplified cue splitter.
        t0 = time.time()
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM

            items = asr_result.time_stamps.items if asr_result.time_stamps is not None else []
            words = restore_punctuation(asr_result.text, items)
            try:
                voice_16k = _read_mono(audio_path, DEFAULT_AUDIO_SR)
            except Exception:
                voice_16k = None
            words, n_repaired = repair_word_timings(words, voice_16k, DEFAULT_AUDIO_SR)
            del voice_16k
            units = build_dub_units(words, asr_result.text, input_duration)
            if not units:
                raise RuntimeError("ASR produced no aligned words - no dubbing units")
            log(f"  Split into {len(units)} dubbing unit(s), "
                f"{n_repaired} collapsed timing run(s) repaired", verbose)
            for i, u in enumerate(units):
                log(f"  [{i+1}/{len(units)}] source segment {u.start:.2f}s -> {u.end:.2f}s "
                    f"(slot {u.next_start - u.start:.2f}s)", verbose)

            chunks = [u.text for u in units]
            chunk_ranges = [(u.start, u.end) for u in units]
            # Each unit's dub may play until the next unit starts (mirrors pipeline.py).
            slots = [max(0.3, u.next_start - u.start - PLACEMENT_GAP) for u in units]

            # Load translation model
            trans_tok = AutoTokenizer.from_pretrained(str(translate_path))
            trans_model = AutoModelForCausalLM.from_pretrained(
                str(translate_path), device_map=device, dtype=dtype
            )

            # Per-unit slot capacities (mirrors pipeline.py): what the voice can say
            # in the slot at natural pace. Length is never a translation constraint:
            # overflow is sped up at placement, short units simply pause.
            rate = _chars_per_second(DEFAULT_LANGUAGE)
            capacities = [max(20.0, s * rate * BUDGET_SAFETY_FACTOR) for s in slots]

            translated, brief, translate_info = step_translate(
                trans_model, trans_tok, chunks, device, verbose,
                source_lang=asr_result.language or "en", target_lang=DEFAULT_LANGUAGE,
                capacities=capacities, max_tempo_shift=TEMPO_MAX_SHIFT,
                mode="full_context"
            )

            if not translated:
                results["stages"]["translate"] = {
                    "status": "failed",
                    "error": "Translation produced empty output",
                    "duration_s": round(time.time() - t0, 3)
                }
                return False, results

            results["stages"]["translate"] = {
                "status": "ok",
                "duration_s": round(time.time() - t0, 3),
                "num_units": len(chunks),
                "translated_length": len(translated),
                "translated_preview": translated[:200]
            }

            # Free the translation + embedding models before speech QA (it loads
            # models one at a time to stay within the device memory budget).
            del trans_model, trans_tok
            _free_embedding_model()
            _free_model()

        except Exception as e:
            results["stages"]["translate"] = {
                "status": "failed",
                "error": str(e),
                "duration_s": round(time.time() - t0, 3)
            }
            return False, results
        
        # --- Stage 6: Speech QA (synthesize + fit + verify; production path) ---
        # step_speech_qa loads the TTS/ASR/translation models one at a time: a unit
        # that does not fit its slot is re-synthesized at a fast pace and gets one
        # more rendition; residual overflow is left to placement tempo/push. Every
        # unit is transcribed back with ASR and scored against its text.
        t0 = time.time()
        try:
            translated, chunk_audios, kept_idx, unit_meta = step_speech_qa(
                translated, chunks, (asr_result.language or "en", DEFAULT_LANGUAGE),
                DEFAULT_SPEAKER, None,
                translate_path, ASR_MODEL_PATH,
                (TTS_MODEL_PATH, BASE_TTS_MODEL_PATH),
                device, dtype, verbose,
                brief=brief,
                slots=slots,
                verify=True,
                phrase_level=True,
                max_tempo_shift=TEMPO_MAX_SHIFT,
            )
            # Units that produced no audio are dropped; keep everything aligned.
            units = [units[i] for i in kept_idx]
            chunks = [chunks[i] for i in kept_idx]
            chunk_ranges = [chunk_ranges[i] for i in kept_idx]
            slots = [slots[i] for i in kept_idx]

            if not chunk_audios:
                results["stages"]["speech_qa"] = {
                    "status": "failed",
                    "error": "TTS produced no audio chunks",
                    "duration_s": round(time.time() - t0, 3)
                }
                return False, results

            verified = sum(1 for m in unit_meta
                           if m and m.get("similarity") is not None
                           and m["similarity"] >= SPEECH_QA_MIN_SIMILARITY)
            results["stages"]["speech_qa"] = {
                "status": "ok",
                "duration_s": round(time.time() - t0, 3),
                "num_units": len(chunk_audios),
                "verified": verified,
                "fast_pace": sum(1 for m in unit_meta if m and m.get("fast")),
                "condensed": sum(int(m.get("condensed", 0)) for m in unit_meta if m),
                "total_audio_s": round(sum(len(w) / s for w, s in chunk_audios), 2)
            }

        except Exception as e:
            results["stages"]["speech_qa"] = {
                "status": "failed",
                "error": str(e),
                "duration_s": round(time.time() - t0, 3)
            }
            return False, results
        
        # --- Stage 7: Track assembly (place_dub_units, as pipeline.py) ---
        # A unit never overwrites another: a late one pushes the next, and tempo
        # matching stretches overflow instead. The old _assemble_track/build_full_track
        # path wrote overlapping chunks over each other - the cut-off mechanism with
        # fast source speech - so the test must use the production placement.
        t0 = time.time()
        try:
            total_duration = max(input_duration, chunk_ranges[-1][1] if chunk_ranges else 0.0)
            unit_starts = [u.start for u in units]
            unit_ends = [u.end for u in units]
            unit_next = [units[k + 1].start if k + 1 < len(units) else total_duration
                         for k in range(len(units))]

            full_wav, sr, placements = place_dub_units(
                chunk_audios, unit_starts, unit_ends, unit_next, total_duration, verbose,
                tempo_match=True, max_tempo_shift=TEMPO_MAX_SHIFT,
            )

            # Measure quality
            quality = _probe_audio_quality_from_array(full_wav, sr)

            results["stages"]["assemble"] = {
                "status": "ok",
                "duration_s": round(time.time() - t0, 3),
                "quality": quality,
                "num_units": len(placements),
                "max_drift_s": round(max((p["drift"] for p in placements), default=0.0), 3),
            }

        except Exception as e:
            results["stages"]["assemble"] = {
                "status": "failed",
                "error": str(e),
                "duration_s": round(time.time() - t0, 3)
            }
            return False, results
        
        # --- Stage 8: Track QA, blend, verify (production path) ---
        # (output_path resolved and previous artifacts cleaned at stage 0)
        # Mirrors pipeline.py: step_track_qa re-translates units that do not
        # match where they actually play, then step_repair_final_track mixes,
        # runs the final ASR gate over the dry dub stem, and repairs failed
        # windows. Calling step_verify_final_track alone (the previous
        # harness) measured a stricter, different pipeline than users run.
        total_duration = max(input_duration, chunk_ranges[-1][1] if chunk_ranges else 0.0)
        unit_starts = [u.start for u in units]
        unit_ends = [u.end for u in units]
        unit_next = [units[k + 1].start if k + 1 < len(units) else total_duration
                     for k in range(len(units))]

        def assemble(audios):
            return place_dub_units(audios, unit_starts, unit_ends, unit_next,
                                   total_duration, verbose, tempo_match=True,
                                   max_tempo_shift=TEMPO_MAX_SHIFT)

        def _mix_one(wav, sr_):
            return mix_dub_over_original(
                wav, sr_, audio_path, background_path,
                voice_volume=ORIGINAL_BLEND_VOLUME,
                work_dir=temp_dir, verbose=verbose,
                duck_depth=ORIGINAL_DUCK_DEPTH)

        t0 = time.time()
        dub_wav = bed_wav = None
        try:
            (full_wav, sr, translated, placements, track_qa_passed,
             track_qa_report) = step_track_qa(
                full_wav, sr, chunk_audios, translated, chunks, placements,
                (asr_result.language or "en", DEFAULT_LANGUAGE),
                DEFAULT_SPEAKER, None, assemble,
                translate_path, ASR_MODEL_PATH,
                (TTS_MODEL_PATH, BASE_TTS_MODEL_PATH), device, dtype, verbose, brief,
                fast_flags=[bool(m and m.get("fast")) for m in unit_meta],
                slots=slots, max_tempo_shift=TEMPO_MAX_SHIFT)
            results["stages"]["track_qa"] = {
                "status": "ok", "duration_s": round(time.time() - t0, 3),
                "all_passed": track_qa_passed,
                "attempts": track_qa_report.get("attempts"),
            }
            (full_wav, sr, dub_wav, bed_wav, chunk_audios, translated, placements,
             verification) = step_repair_final_track(
                full_wav, sr, chunk_audios, translated, chunks, placements,
                (asr_result.language or "en", DEFAULT_LANGUAGE),
                DEFAULT_SPEAKER, None, assemble, _mix_one,
                translate_path, ASR_MODEL_PATH,
                (TTS_MODEL_PATH, BASE_TTS_MODEL_PATH), device, dtype, verbose, brief,
                fast_flags=[bool(m and m.get("fast")) for m in unit_meta],
                slots=slots, max_tempo_shift=TEMPO_MAX_SHIFT)
            results["stages"]["verify"] = {
                "status": "ok" if verification.get("passed") else "failed",
                "duration_s": round(time.time() - t0, 3),
                "coverage": verification.get("coverage"),
                "similarity": verification.get("similarity"),
                "failed_units": verification.get("failed_units", []),
                "repaired": verification.get("repaired"),
                "repair_attempts": verification.get("repair_attempts"),
                "heard_preview": verification.get("heard_preview"),
            }
        except Exception as e:
            results["stages"]["verify"] = {
                "status": "failed",
                "error": str(e),
                "duration_s": round(time.time() - t0, 3)
            }
        # Capture the dry dub stem before the mix buffers are freed (mirrors
        # pipeline.py): tests/test_dubbing_quality.py measures dub fidelity
        # against the <output>.dub.wav sidecar built from it.
        if dub_wav is not None:
            dub_stem_tmp = _capture_dub_stem(dub_wav, sr, temp_dir, verbose)
            del dub_wav, bed_wav
        else:
            dub_stem_tmp = None

        # Write translated audio as float (peaks above full scale survive), then normalize
        # to the original soundtrack's loudness with the peak limiter, as pipeline.py does.
        # The target is measured on the input file natively, not on the 16 kHz mono
        # extraction: on stereo sources with uncorrelated channels the mono downmix
        # measures ~3 LU lower than what the listener hears (pipeline.py mirrors this).
        translated_wav = temp_dir / "translated.wav"
        sf.write(str(translated_wav), full_wav, sr, subtype="FLOAT")
        from vtlib.media import _measure_loudness, normalize_loudness
        from vtlib.config import LOUDNORM_TARGET_RANGE
        measured = (_measure_loudness(input_path) or _measure_loudness(temp_dir / "audio.wav")
                    or _measure_loudness(translated_wav))
        target = None
        if measured and "input_i" in measured:
            target = max(LOUDNORM_TARGET_RANGE[0], min(LOUDNORM_TARGET_RANGE[1], float(measured["input_i"])))
            normalize_loudness(translated_wav, target, sr, verbose)

        # Park the loudness-matched dub stem beside the output so the quality
        # suite measures dub fidelity on the dry stem (mirrors pipeline.py).
        _finalize_dub_stem(dub_stem_tmp, output_path, target, sr, verbose)

        # Generate subtitles (unit-level cues following the dub, as pipeline.py)
        t0 = time.time()
        try:
            subtitle_path = step_write_unit_subtitles(
                translated, [(p["start"], p["end"]) for p in placements],
                output_path, DEFAULT_LANGUAGE, verbose,
                phrase_timings=[m.get("phrases") if m else None for m in unit_meta])
            
            if subtitle_path is None or not subtitle_path.exists():
                results["stages"]["subtitles"] = {
                    "status": "failed",
                    "error": "Subtitle file was not created",
                    "duration_s": round(time.time() - t0, 3)
                }
                return False, results
            
            # Verify subtitle file has content
            subtitle_content = subtitle_path.read_text(encoding="utf-8")
            if not subtitle_content.strip():
                results["stages"]["subtitles"] = {
                    "status": "failed",
                    "error": "Subtitle file is empty",
                    "duration_s": round(time.time() - t0, 3)
                }
                return False, results
            
            # Count cues and check timing
            cue_count = subtitle_content.count("-->")
            subtitle_info = {
                "path": str(subtitle_path),
                "size_bytes": subtitle_path.stat().st_size,
                "cue_count": cue_count,
            }
            
            results["stages"]["subtitles"] = {
                "status": "ok",
                "duration_s": round(time.time() - t0, 3),
                "output": subtitle_info
            }
            
        except Exception as e:
            results["stages"]["subtitles"] = {
                "status": "failed",
                "error": str(e),
                "duration_s": round(time.time() - t0, 3)
            }
            return False, results
        
        # --- Collect the background diarization job -----------------------------
        # Same as pipeline.py: the DiariZen result only feeds the timestamps sidecar,
        # so it is collected here, after the GPU stages had time to run in parallel.
        if diar_job is not None:
            t0 = time.time()
            try:
                speaker_segments = finish_diarization(diar_job, verbose, raise_on_error=True)

                unique_speakers = sorted(set(s for _, _, s in speaker_segments))
                speaker_times = {}
                for start, end, speaker in speaker_segments:
                    speaker_times[speaker] = speaker_times.get(speaker, 0.0) + (end - start)

                results["stages"]["diarize"] = {
                    "status": "ok",
                    "duration_s": round(time.monotonic() - diar_job.started, 3),
                    "used_vocals_track": True,
                    "vocals_path": str(audio_path),
                    "num_speakers": len(unique_speakers),
                    "num_segments": len(speaker_segments),
                    "speaker_distribution": {k: round(v, 2) for k, v in speaker_times.items()}
                }
            except Exception as e:
                results["stages"]["diarize"] = {
                    "status": "failed",
                    "error": str(e),
                    "duration_s": round(time.time() - t0, 3)
                }
                speaker_segments = []

        # --- Stage 8b: Sidecar JSONs (timestamps + translated text) -----------------
        # The same sidecars production writes (step_write_timestamps / step_write_translated);
        # tests/eval_speech_rate.py scores the run from them, and run_tests.sh gates the
        # speech-rate ramp evaluation on their presence. Best-effort: a failure here is
        # recorded but does not fail the pipeline test itself.
        t0 = time.time()
        try:
            timestamps_path = step_write_timestamps(
                asr_result, output_path, verbose, speaker_segments=speaker_segments
            )
            # Per-unit placement info merged into the sidecar, exactly as
            # pipeline.py writes it - tests/eval_speech_rate.py scores the run
            # from these fields (unit mode).
            qa_failed_set = set(translate_info.get("qa_failed_indices", []))
            condensed_set = set(translate_info.get("condensed_indices", []))
            term_flags = translate_info.get("terminology_flags", [])
            term_by_chunk: dict[int, list[str]] = {}
            for flag in term_flags:
                head = flag.split(":", 1)[0]          # "chunk 12"
                if head.startswith("chunk "):
                    try:
                        term_by_chunk.setdefault(int(head.split()[1]), []).append(
                            flag.split(":", 1)[1].strip())
                    except (ValueError, IndexError):
                        pass
            unit_info = [{
                "source": u.text, "words": [u.first, u.last],
                "dub_start": round(p["start"], 3), "dub_end": round(p["end"], 3),
                "speed": round(p["speed"], 3), "natural_s": round(p["natural"], 3),
                "drift_s": round(p["drift"], 3),                 "fast_pace": bool(m and m.get("fast")),
                # Translation-stage condensation (translate_info), falling back
                # to the speech-QA meta flag - mirroring pipeline.py, so the
                # speech-rate eval's "condensed" share is not always zero.
                "condensed": 1 if orig_i in condensed_set
                             else (int(m.get("condensed", 0)) if m else 0),
                "translation_qa_failed": orig_i in qa_failed_set,
                "terminology": term_by_chunk.get(orig_i, []),
                "speaker": DEFAULT_SPEAKER,
            } for orig_i, u, p, m in zip(kept_idx, units, placements, unit_meta)]
            translated_json_path = step_write_translated(
                translated, chunk_ranges, output_path, DEFAULT_LANGUAGE, verbose,
                extra=unit_info
            )
            results["stages"]["sidecars"] = {
                "status": "ok" if (timestamps_path and translated_json_path) else "failed",
                "duration_s": round(time.time() - t0, 3),
                "timestamps": str(timestamps_path) if timestamps_path else None,
                "translated_json": str(translated_json_path) if translated_json_path else None,
            }
        except Exception as e:
            results["stages"]["sidecars"] = {
                "status": "failed",
                "error": str(e),
                "duration_s": round(time.time() - t0, 3)
            }

        # Mux with input video and subtitles
        t0 = time.time()
        try:
            cmd = [
                "ffmpeg", "-y",
                "-i", str(input_path),
                "-i", str(translated_wav),
            ]
            
            # Add subtitle input if available
            if subtitle_path and subtitle_path.exists():
                cmd += ["-i", str(subtitle_path)]
                cmd += [
                    "-map", "0:v",  # Original video
                    "-map", "1:a",  # Translated audio
                    "-map", "2:0",  # Subtitle stream
                    "-c:v", "copy",  # Copy video stream (no re-encode)
                    "-c:a", "aac",  # AAC audio
                    "-b:a", "192k",  # Bitrate
                    "-c:s", "srt",  # Subtitle codec
                ]
            else:
                cmd += [
                    "-map", "0:v",  # Original video
                    "-map", "1:a",  # Translated audio
                    "-c:v", "copy",  # Copy video stream (no re-encode)
                    "-c:a", "aac",  # AAC audio
                    "-b:a", "192k",  # Bitrate
                ]
            
            cmd += [
                "-strict", "experimental",
                str(output_path)
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode != 0:
                results["stages"]["mux"] = {
                    "status": "failed",
                    "error": result.stderr,
                    "duration_s": round(time.time() - t0, 3)
                }
                return False, results
            
            # Verify output
            output_duration = probe_duration(output_path)
            output_info = {
                "path": str(output_path),
                "duration_s": round(output_duration, 3),
                "size_bytes": output_path.stat().st_size,
                "size_mb": round(output_path.stat().st_size / (1024 * 1024), 2)
            }
            
            results["stages"]["mux"] = {
                "status": "ok",
                "duration_s": round(time.time() - t0, 3),
                "output": output_info
            }
            
        except Exception as e:
            results["stages"]["mux"] = {
                "status": "failed",
                "error": str(e),
                "duration_s": round(time.time() - t0, 3)
            }
            return False, results
        
        # --- Final validation ---
        results["checks"] = {
            "input_exists": input_path.exists(),
            "output_exists": output_path.exists(),
            "output_size_valid": output_path.stat().st_size > 0,
            "vocals_separated": "separate" in results["stages"] and results["stages"]["separate"]["status"] == "ok",
            "diarization_used_vocals": results["stages"].get("diarize", {}).get("used_vocals_track", False),
            "diarization_ran": "diarize" in results["stages"] and results["stages"]["diarize"]["status"] == "ok",
            "asr_produced_text": "asr" in results["stages"] and results["stages"]["asr"]["status"] == "ok",
            "translation_produced_text": "translate" in results["stages"] and results["stages"]["translate"]["status"] == "ok",
            "speech_qa_produced_audio": "speech_qa" in results["stages"] and results["stages"]["speech_qa"]["status"] == "ok",
            "translated_track_verified": results["stages"].get("verify", {}).get("status") == "ok",
            "subtitles_generated": "subtitles" in results["stages"] and results["stages"]["subtitles"]["status"] == "ok",
            "output_has_audio": probe_audio_stream_count(output_path) > 0,
        }
        
        # Count passed checks
        passed = sum(1 for v in results["checks"].values() if v)
        total = len(results["checks"])
        results["checks_passed"] = f"{passed}/{total}"
        results["success"] = passed == total
        
        results["timing"]["total_s"] = round(time.time() - t_start, 3)

    finally:
        # Stage-timings sidecar in the pipeline.py format ({stages, total}):
        # tests/eval_speech_rate.py prefers this over log timestamps, which
        # the untimestamped "[pipeline]" log does not carry.
        try:
            stage_s = {name: float(st.get("duration_s", 0.0))
                       for name, st in results.get("stages", {}).items()
                       if isinstance(st, dict) and "duration_s" in st}
            stage_s["total"] = float(results.get("timing", {}).get("total_s", 0.0))
            timings_path = output_path.with_name(
                output_path.stem + ".stage-timings.json")
            timings_path.write_text(json.dumps({"stages": stage_s},
                                               ensure_ascii=False, indent=2),
                                    encoding="utf-8")
        except Exception:
            pass
        # Cleanup
        import shutil
        cancel_diarization(diar_job)
        shutil.rmtree(temp_dir, ignore_errors=True)
    
    return results["success"], results


def _probe_audio_quality_from_array(wav: np.ndarray, sr: int) -> dict:
    """Measure audio quality from numpy array."""
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    
    peak = float(np.max(np.abs(wav)))
    rms = float(np.sqrt(np.mean(wav ** 2)))
    peak_db = 20 * np.log10(peak) if peak > 1e-6 else -120.0
    rms_db = 20 * np.log10(rms) if rms > 1e-6 else -120.0
    crest_db = peak_db - rms_db
    
    clip = np.sum(np.abs(wav) >= 0.999)
    clip_rate = float(clip) / max(len(wav), 1)
    
    return {
        "peak_dbfs": round(peak_db, 2),
        "rms_dbfs": round(rms_db, 2),
        "crest_dbfs": round(crest_db, 2),
        "clipping_rate": round(clip_rate, 6)
    }


def main() -> int:
    p = argparse.ArgumentParser(
        description="Test the full voice-translation pipeline end-to-end. "
                    "This validates Demucs separation, diarization, ASR, translation, "
                    "TTS, subtitle generation, and muxing with embedded subtitles."
    )
    p.add_argument("input", type=Path, nargs="?",
                   help="Input video file (default: tests/test_speech_rate.mkv)")
    p.add_argument("output", type=Path, nargs="?",
                   help="Output video file (default: tests/outputs/test_speech_rate.translated.mkv)")
    p.add_argument("--verbose", "-v", action="store_true",
                   help="Print progress messages")
    p.add_argument("--translate-model", type=str, default=None, metavar="NAME",
                   help="Translation model: a directory under models/ or an absolute "
                        f"path (default: {TRANSLATE_MODEL_PATH.name})")
    args = p.parse_args()

    translate_model = None
    if args.translate_model:
        tm = Path(args.translate_model).expanduser()
        if not tm.is_absolute():
            tm = (Path(__file__).resolve().parent.parent / "models" / tm).resolve()
        if not (tm / "config.json").exists():
            p.error(f"translation model not found at: {tm}")
        translate_model = tm
    
    # Default input
    if args.input is None:
        args.input = Path(__file__).resolve().parent / "test_speech_rate.mkv"
    
    # Default output (all generated artifacts live in tests/outputs/)
    if args.output is None:
        args.output = Path(__file__).resolve().parent / "outputs" / "test_speech_rate.translated.mkv"
    
    print(f"=== Full Pipeline Test ===")
    print(f"Input:  {args.input}")
    print(f"Output: {args.output}")
    print()
    
    # Run the test
    t_start = time.time()
    success, results = test_full_pipeline(args.input, args.output, args.verbose or True,
                                          translate_model=translate_model)
    elapsed = time.time() - t_start
    
    # Print summary
    print()
    print("=" * 60)
    print("RESULTS")
    print("=" * 60)
    
    for stage, info in results.get("stages", {}).items():
        status = info.get("status", "unknown")
        duration = info.get("duration_s", "?")
        print(f"  {status:8} {stage:12} ({duration}s)")
    
    print()
    print(f"Checks passed: {results.get('checks_passed', '?')}")
    print(f"Total time: {elapsed:.2f}s")
    
    if success:
        print("\n✅ FULL PIPELINE TEST PASSED")
        print("   All stages completed successfully.")
    else:
        print("\n❌ FULL PIPELINE TEST FAILED")
        print("   Some stages failed or produced invalid output.")
    
    # Write results to JSON
    output_dir = args.output.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results_path = output_dir / "pipeline_test_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    # Also write results viewer HTML
    viewer_path = output_dir / "pipeline_test_viewer.html"
    
    html = f"""<!DOCTYPE html>
<html>
<head>
    <title>Pipeline Test Results</title>
    <style>
        body {{ font-family: monospace; background: #1a1a1a; color: #e0e0e0; padding: 20px; }}
        .ok {{ color: #4caf50; }}
        .fail {{ color: #f44336; }}
        .stage {{ margin: 10px 0; padding: 10px; background: #2a2a2a; border-radius: 5px; }}
        .timing {{ color: #888; }}
        code {{ background: #3a3a3a; padding: 2px 5px; }}
    </style>
</head>
<body>
    <h1>Pipeline Test Results</h1>
"""
    
    for stage, info in results.get("stages", {}).items():
        status = info.get("status", "unknown")
        css_class = "ok" if status == "ok" else "fail"
        duration = info.get("duration_s", "?")
        
        html += f"""
    <div class="stage">
        <strong>{stage}</strong>
        <span class="{css_class}">{status}</span>
        <span class="timing">({duration}s)</span>
    </div>
"""
    
    html += """
</body>
</html>
"""
    
    with open(viewer_path, "w", encoding="utf-8") as f:
        f.write(html)
    
    print(f"\nResults: {results_path}")
    print(f"Viewer:  {viewer_path}")
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
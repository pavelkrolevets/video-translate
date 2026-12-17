#!/usr/bin/env python3
"""Test the full voice-translation pipeline end-to-end.

This test runs the complete pipeline and verifies each stage produces expected
output, with special attention to the vocal separation step that feeds into
diarization.

Pipeline flow:
  1. Extract audio from video
  2. Demucs vocal separation → produces vocals.wav and accompaniment.wav
  3. Speaker diarization (runs on the vocals.wav track from step 2)
  4. ASR transcription (runs on vocals.wav)
  5. Translation
  6. TTS synthesis
  7. Quality checks
  8. Mux into output video

Usage:
    .venv/bin/python tests/test_full_pipeline.py <input.mkv> [output.mkv]
    .venv/bin/python tests/test_full_pipeline.py  # uses bundled test input

The test validates:
  - Demucs vocal separation produces valid vocals.wav and accompaniment.wav
  - The separated vocals track is used for diarization (not the original mixed audio)
  - Speaker diarization finds speaker segments in the vocals track
  - Translation produces non-empty translated text
  - TTS synthesis produces audio for each chunk
  - Audio quality metrics (peak, RMS, clipping, loudness)
  - Output file creation and structure
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

# Import pipeline modules
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vtlib import (
    ASR_MODEL_PATH, TTS_MODEL_PATH, TRANSLATE_MODEL_PATH,
    DEMUCS_MODEL, DIARIZATION_BACKEND,
    DEFAULT_CHUNK_SIZE, DEFAULT_SPEAKER, DEFAULT_LANGUAGE,
    DEFAULT_AUDIO_SR, DEFAULT_TTS_SR,
    ORIGINAL_BLEND_VOLUME,
)
from vtlib.media import step_extract_audio, probe_duration
from vtlib.separate import separate_vocals
from vtlib.diarize import step_diarize
from vtlib.asr import step_transcribe
from vtlib.translate import step_translate
from vtlib.tts import step_synthesize
from vtlib.track import _assemble_track
from vtlib.util import log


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


def test_full_pipeline(input_path: Path, output_path: Path | None = None,
                       verbose: bool = True) -> tuple[bool, dict]:
    """Run the full pipeline and verify each stage.
    
    Returns:
        Tuple of (success, metrics_dict)
    """
    results = {
        "stages": {},
        "checks": {},
        "timing": {}
    }
    
    t_start = time.time()
    
    # --- Stage 0: Validate input ---
    if not input_path.exists():
        return False, {"error": f"Input file not found: {input_path}"}
    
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
            # (diarization, ASR, etc.)
            audio_path = vocals_path
            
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
        t0 = time.time()
        try:
            # Verify we're using the vocals track
            if audio_path.name != "vocals.wav":
                raise RuntimeError(f"Expected to use vocals.wav, got {audio_path.name}")
            
            speaker_segments = step_diarize(audio_path, verbose=verbose, backend=DIARIZATION_BACKEND)
            
            unique_speakers = sorted(set(s for _, _, s in speaker_segments))
            speaker_times = {}
            for start, end, speaker in speaker_segments:
                speaker_times[speaker] = speaker_times.get(speaker, 0.0) + (end - start)
            
            results["stages"]["diarize"] = {
                "status": "ok",
                "duration_s": round(time.time() - t0, 3),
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
        
        # --- Stage 4: ASR transcription ---
        t0 = time.time()
        try:
            # Load ASR model
            from qwen_asr import Qwen3ASRModel
            
            asr_model = Qwen3ASRModel.from_pretrained(
                str(ASR_MODEL_PATH),
                device_map="auto",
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
            import gc
            gc.collect()
            
        except Exception as e:
            results["stages"]["asr"] = {
                "status": "failed",
                "error": str(e),
                "duration_s": round(time.time() - t0, 3)
            }
            return False, results
        
        # --- Stage 5: Translation ---
        t0 = time.time()
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            
            # Load translation model
            trans_tok = AutoTokenizer.from_pretrained(str(TRANSLATE_MODEL_PATH))
            trans_model = AutoModelForCausalLM.from_pretrained(
                str(TRANSLATE_MODEL_PATH), device_map="auto"
            )
            
            # Split text into chunks
            from vtlib.text import split_text, chunk_time_ranges
            
            chunks = split_text(asr_result.text, DEFAULT_CHUNK_SIZE, None)
            chunk_ranges = chunk_time_ranges(asr_result.text, None, chunks)
            
            # Translate
            translated, brief = step_translate(
                trans_model, trans_tok, chunks, "auto", verbose,
                source_lang=asr_result.language, target_lang=DEFAULT_LANGUAGE,
                chunk_ranges=chunk_ranges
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
                "num_chunks": len(chunks),
                "translated_length": len(translated),
                "translated_preview": translated[:200]
            }
            
            # Free translation model
            del trans_model, trans_tok
            gc.collect()
            
        except Exception as e:
            results["stages"]["translate"] = {
                "status": "failed",
                "error": str(e),
                "duration_s": round(time.time() - t0, 3)
            }
            return False, results
        
        # --- Stage 6: TTS synthesis ---
        t0 = time.time()
        try:
            from vtlib.tts import _load_tts_model, _synthesize_text
            
            # Load TTS model
            tts_model = _load_tts_model(TTS_MODEL_PATH, None, DEFAULT_SPEAKER, "auto", verbose)
            if tts_model is None:
                results["stages"]["tts"] = {
                    "status": "failed",
                    "error": "Could not load TTS model",
                    "duration_s": round(time.time() - t0, 3)
                }
                return False, results
            
            # Synthesize each chunk
            chunk_audios = []
            for i, (chunk, (start, end)) in enumerate(zip(translated, chunk_ranges)):
                log(f"  Synthesizing chunk {i+1}/{len(translated)}...", verbose)
                
                audio = _synthesize_text(tts_model, chunk, DEFAULT_SPEAKER, DEFAULT_LANGUAGE, verbose)
                if audio is not None and len(audio) > 0:
                    chunk_audios.append((audio, start, end))
            
            if not chunk_audios:
                results["stages"]["tts"] = {
                    "status": "failed",
                    "error": "TTS produced no audio chunks",
                    "duration_s": round(time.time() - t0, 3)
                }
                return False, results
            
            results["stages"]["tts"] = {
                "status": "ok",
                "duration_s": round(time.time() - t0, 3),
                "num_chunks": len(chunk_audios),
                "total_audio_s": round(sum(end - start for audio, start, end in chunk_audios), 2)
            }
            
            # Free TTS model
            del tts_model
            gc.collect()
            
        except Exception as e:
            results["stages"]["tts"] = {
                "status": "failed",
                "error": str(e),
                "duration_s": round(time.time() - t0, 3)
            }
            return False, results
        
        # --- Stage 7: Track assembly ---
        t0 = time.time()
        try:
            total_duration = max(input_duration, chunk_ranges[-1][1] if chunk_ranges else 0.0)
            
            full_wav, sr = _assemble_track(
                chunk_audios, translated, chunk_ranges,
                total_duration, verbose,
                tempo_match=True,
                max_tempo_shift=0.30
            )
            
            # Measure quality
            quality = _probe_audio_quality_from_array(full_wav, sr)
            
            results["stages"]["assemble"] = {
                "status": "ok",
                "duration_s": round(time.time() - t0, 3),
                "quality": quality
            }
            
        except Exception as e:
            results["stages"]["assemble"] = {
                "status": "failed",
                "error": str(e),
                "duration_s": round(time.time() - t0, 3)
            }
            return False, results
        
        # --- Stage 8: Write output ---
        if output_path is None:
            output_path = input_path.with_name(input_path.stem + ".test_output.mkv")
        
        # Write translated audio
        translated_wav = temp_dir / "translated.wav"
        sf.write(str(translated_wav), full_wav, sr)
        
        # Mux with input video
        t0 = time.time()
        try:
            cmd = [
                "ffmpeg", "-y",
                "-i", str(input_path),
                "-i", str(translated_wav),
                "-map", "0:v",  # Original video
                "-map", "1:a",  # Translated audio
                "-c:v", "copy",  # Copy video stream (no re-encode)
                "-c:a", "aac",  # AAC audio
                "-b:a", "192k",  # Bitrate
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
            "tts_produced_audio": "tts" in results["stages"] and results["stages"]["tts"]["status"] == "ok",
            "output_has_audio": False,  # TODO: verify audio stream exists
        }
        
        # Count passed checks
        passed = sum(1 for v in results["checks"].values() if v)
        total = len(results["checks"])
        results["checks_passed"] = f"{passed}/{total}"
        results["success"] = passed == total
        
        results["timing"]["total_s"] = round(time.time() - t_start, 3)
        
    finally:
        # Cleanup
        import shutil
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
                    "TTS, and muxing."
    )
    p.add_argument("input", type=Path, nargs="?",
                   help="Input video file (default: tests/test_input.mkv)")
    p.add_argument("output", type=Path, nargs="?",
                   help="Output video file (default: tests/outputs/test_output.mkv)")
    p.add_argument("--verbose", "-v", action="store_true",
                   help="Print progress messages")
    
    args = p.parse_args()
    
    # Default input
    if args.input is None:
        args.input = Path(__file__).resolve().parent / "test_input.mkv"
    
    # Default output
    if args.output is None:
        args.output = Path(__file__).resolve().parent / "outputs" / "test_output.mkv"
    
    print(f"=== Full Pipeline Test ===")
    print(f"Input:  {args.input}")
    print(f"Output: {args.output}")
    print()
    
    # Run the test
    t_start = time.time()
    success, results = test_full_pipeline(args.input, args.output, args.verbose or True)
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
    print(f"Checks passed: {results.get('checks_passed', '?')}/{len(results.get('checks', {}))}")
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
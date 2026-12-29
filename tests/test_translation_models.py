#!/usr/bin/env python3
"""Test the translation models downloaded into models/.

Model discovery mirrors the web UI (app.py): a directory under models/ counts
as a translation model if its config.json declares a *ForCausalLM
architecture and its model_type is not one of the ASR/TTS types used by
other pipeline stages.

Any size of model is tested (8B, etc.) with this same script.

Each discovered model is checked at two levels:

  structural  config.json, tokenizer files, and a complete set of weights
             (single model.safetensors, or a sharded index whose every shard
             is present on disk).

  functional  the model is actually loaded (AutoTokenizer +
              AutoModelForCausalLM, same as pipeline.py) and asked to
              translate a short English prompt into Russian; the decoded
              output must be non-empty. Each tested model's results are
              written to its own subdirectory tests/outputs/<name>/
              (translated.txt, translated.json, metrics.json — including the
               per-stage timings read from the pipeline's .stage-timings.json
               sidecar —
               pipeline.log — the full pipeline log of the end-to-end run —
              and translated.mkv: the test clip translated end to end with
              that model, with the original audio mixed underneath at 60%
              volume)
              — whether it passes or fails — so output files are always
              distinct per model and every model leaves a record on disk.
              Previous outputs are removed before each run, so the directory
              is always clean.

Usage:
    .venv/bin/python tests/test_translation_models.py               # all checks
    .venv/bin/python tests/test_translation_models.py --structural-only
    .venv/bin/python tests/test_translation_models.py --model Hy-MT3-1.8B
    .venv/bin/python tests/test_translation_models.py --list        # list discovered models and exit

Exit code is 0 only if every check passed.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
TESTS_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
TEST_INPUT = TESTS_DIR / "test_speech_rate.mkv"
# Each translation model writes its results here, in its own file, so models
# never overwrite each other's output.
OUTPUTS_DIR = TESTS_DIR / "outputs"
# Model discovery mirrors the web UI (app.py): a directory under models/ counts
# as a translation model if its config.json declares a *ForCausalLM
# architecture and its model_type is not one of the ASR/TTS types used by
# other pipeline stages.
#
# Any size of model is tested (8B, etc.) with this same script.

# Volume (%) of the original audio mixed under the translation in the test run.
TEST_ORIGINAL_VOLUME = 60

# The functional check scores the translation the way the pipeline's QA gate
# does (vtlib.translate._qa_gate): the cross-lingual embedding similarity
# between source and translation is the primary signal (SEMANTIC_QA_THRESHOLD,
# from vtlib.config); the back-translation lexical overlap is noisy on short
# spoken lines (median ~0.42 even for acceptable translations) and only
# decides when the embedding model is unavailable, with
# BACKTRANSLATE_SIMILARITY_THRESHOLD.

# Model discovery mirrors the web UI: a directory under models/ counts as a
# translation model if its config.json declares a *ForCausalLM architecture.
# Any size is tested — this script has no 4B-only filter.

# Model types that are not translation models (used by other pipeline stages).
NON_TRANSLATION_TYPES = {"qwen3_asr", "qwen3_tts"}

# Weight layouts accepted by the structural check (mirrors app.py's
# _model_dir_complete): a single model.safetensors, or a sharded index
# whose referenced shards are all present.
SINGLE_WEIGHTS = "model.safetensors"
WEIGHTS_INDEX = "model.safetensors.index.json"

# A tokenizer is considered present if any of these files exists.
TOKENIZER_FILES = ("tokenizer.json", "tokenizer.model", "vocab.json")

PROMPT = "The weather is nice today."
SYSTEM_PROMPT = (
    "You are a professional translator. Translate the user's text into natural, "
    "fluent Russian. Output ONLY the translated Russian text."
)
BACKTRANSLATE_SYSTEM_PROMPT = (
    "You are a professional translator. Translate the user's text into English. "
    "Output ONLY the translated English text."
)


# --- similarity metrics ----------------------------------------------------------
def _words(text: str) -> set[str]:
    """Split text into normalized words (lowercase, stripped of punctuation)."""
    return set(re.findall(r"[\w']+", text.lower()))


def _char_ngrams(text: str, n: int = 3) -> set[str]:
    """Set of character n-grams (default tri-grams) from a string."""
    text = text.lower()
    return {text[i:i + n] for i in range(max(0, len(text) - n + 1))}


def _jaccard(a: set, b: set) -> float:
    """Jaccard similarity between two sets."""
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _dice_on_ngrams(a: str, b: str, n: int = 3) -> float:
    """Sørensen–Dice coefficient on character n-gram sets."""
    na, nb = _char_ngrams(a, n), _char_ngrams(b, n)
    if not na or not nb:
        return 0.0
    inter = len(na & nb)
    return 2.0 * inter / (len(na) + len(nb))


def _similarity(a: str, b: str) -> float:
    """Combined similarity: 60% word overlap + 40% character n-gram Dice.

    Word overlap catches paraphrases and word-order swaps; the n-gram term
    catches affixial / morphology differences that word overlap misses.
    """
    return 0.6 * _jaccard(_words(a), _words(b)) + 0.4 * _dice_on_ngrams(a, b)


def _generate_text(model, tok, messages, device, max_new_tokens=64) -> tuple[str, float, int]:
    """One greedy generate() call; return (text, seconds, generated_tokens)."""
    prompt = tok.apply_chat_template(messages, tokenize=False,
                                      add_generation_prompt=True,
                                      enable_thinking=False)
    # Drop tokenizer extras the model rejects in generate() (e.g. token_type_ids).
    inputs = {k: v for k, v in tok(prompt, return_tensors="pt").to(device).items()
              if k in ("input_ids", "attention_mask")}
    t0 = time.time()
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    seconds = time.time() - t0
    new_ids = output_ids[0][inputs["input_ids"].shape[1]:]
    return tok.decode(new_ids, skip_special_tokens=True).strip(), seconds, int(new_ids.numel())


def _probe_duration(path: Path) -> float:
    """Return the duration (seconds) of a media file via ffprobe."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return float(out) if out else 0.0


def check_functional(d: Path, device: str, dtype: torch.dtype) -> tuple[bool, str, str, dict]:
    """Load the model, translate PROMPT, then back-translate it and score fidelity.

    Scored like the pipeline's QA gate: the cross-lingual embedding similarity
    between the source and the translation decides (SEMANTIC_QA_THRESHOLD); the
    back-translation lexical overlap is kept as a diagnostic and as the
    fallback signal when the embedding model is unavailable
    (BACKTRANSLATE_SIMILARITY_THRESHOLD).

    Returns (ok, translated_text, detail, metrics). A model fails if it
    produces no output, or if the effective score drops below its threshold.
    """
    # Imported lazily: vtlib's import chain prints a third-party banner to
    # stdout at import time, which would pollute --list's one-name-per-line
    # contract (run_tests.sh builds its model menu from that output).
    from vtlib.config import BACKTRANSLATE_SIMILARITY_THRESHOLD, SEMANTIC_QA_THRESHOLD
    from vtlib.translate import _embedding_similarity

    # Load the model
    load_t0 = time.time()
    print(f"  [{d.name}] loading model ...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(d))
    model = AutoModelForCausalLM.from_pretrained(str(d), dtype=dtype, device_map=device)
    load_seconds = time.time() - load_t0
    print(f"  [{d.name}] model loaded in {load_seconds:.2f}s", flush=True)

    try:
        text, translate_seconds, _ = _generate_text(
            model, tok,
            [{"role": "system", "content": SYSTEM_PROMPT},
             {"role": "user", "content": PROMPT}],
            device, max_new_tokens=64,
        )
        if text:
            back_text, back_seconds, _ = _generate_text(
                model, tok,
                [{"role": "system", "content": BACKTRANSLATE_SYSTEM_PROMPT},
                 {"role": "user", "content": text}],
                device, max_new_tokens=64,
            )
    finally:
        del model
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()

    # Primary signal, as the pipeline's QA gate scores it: the cross-lingual
    # embedding similarity between the source and the translation. Computed
    # after the translation model is freed - the embedder is small, but device
    # memory is not endless.
    semantic = _embedding_similarity(PROMPT, text, device) if text else None
    lexical = _similarity(PROMPT, back_text) if text else None

    metrics = {
        "load_seconds": round(load_seconds, 2),
        "translate_seconds": round(translate_seconds, 2),
        "back_translate_seconds": round(back_seconds, 2),
        "source_chars": len(PROMPT),
        "translated_chars": len(text),
        "back_translated_chars": len(back_text),
        "length_ratio": round(len(text) / len(PROMPT), 2) if PROMPT else 0.0,
        "word_jaccard": round(_jaccard(_words(PROMPT), _words(back_text)), 3) if text else 0.0,
        "char_ngram_dice": round(_dice_on_ngrams(PROMPT, back_text), 3) if text else 0.0,
        "similarity": round(lexical, 3) if lexical is not None else 0.0,
        "embedding_similarity": round(semantic, 3) if semantic is not None else None,
    }

    if not text:
        return False, "", "model produced empty output", metrics

    if semantic is not None:
        ok = semantic >= SEMANTIC_QA_THRESHOLD
        metrics["score"] = round(semantic, 3)
        metrics["threshold"] = SEMANTIC_QA_THRESHOLD
        detail = (f"translated {PROMPT!r} -> {text[:80]!r} "
                  f"(back: {back_text[:80]!r}, embedding {semantic:.2f} vs "
                  f"{SEMANTIC_QA_THRESHOLD:.2f}, lexical {lexical:.2f})")
    else:
        ok = lexical >= BACKTRANSLATE_SIMILARITY_THRESHOLD
        metrics["score"] = round(lexical, 3)
        metrics["threshold"] = BACKTRANSLATE_SIMILARITY_THRESHOLD
        detail = (f"translated {PROMPT!r} -> {text[:80]!r} "
                  f"(back: {back_text[:80]!r}, similarity {lexical:.2f} vs "
                  f"{BACKTRANSLATE_SIMILARITY_THRESHOLD:.2f}; embedding model unavailable)")
    return ok, text, detail, metrics


# --- discovery ---------------------------------------------------------------
def discover_translation_models() -> list[Path]:
    """Return the directories under models/ that look like a translation model.

    All model sizes are included (4B, 8B, etc.) — the runner has no size filter.
    """
    if not MODELS_DIR.is_dir():
        return []
    out: list[Path] = []
    for d in sorted(MODELS_DIR.iterdir()):
        if not d.is_dir():
            continue
        cfg_path = d / "config.json"
        if not cfg_path.exists():
            continue
        try:
            with open(cfg_path, encoding="utf-8") as f:
                cfg = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        model_type = (cfg.get("model_type") or "").lower()
        if model_type in NON_TRANSLATION_TYPES:
            continue
        architectures = cfg.get("architectures") or []
        if not any("ForCausalLM" in str(a) for a in architectures):
            continue
        out.append(d)
    return out


# --- structural checks ---------------------------------------------------------
def check_structure(d: Path) -> list[str]:
    """Return a list of structural problems for a model directory (empty = OK)."""
    issues: list[str] = []

    cfg_path = d / "config.json"
    if not cfg_path.exists():
        issues.append("config.json is missing")
        return issues
    try:
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        issues.append(f"config.json is not valid JSON: {exc}")
        return issues
    if not cfg.get("architectures"):
        issues.append("config.json declares no architectures")

    if not any((d / f).exists() for f in TOKENIZER_FILES):
        issues.append("no tokenizer files found "
                      f"(expected one of: {', '.join(TOKENIZER_FILES)})")

    # Weights: single file or a complete sharded set.
    if (d / SINGLE_WEIGHTS).exists():
        pass
    elif (d / WEIGHTS_INDEX).exists():
        try:
            with open(d / WEIGHTS_INDEX, encoding="utf-8") as f:
                weight_map = json.load(f).get("weight_map", {})
        except (json.JSONDecodeError, OSError) as exc:
            issues.append(f"{WEIGHTS_INDEX} is not valid JSON: {exc}")
            weight_map = {}
        shard_files = {v for v in weight_map.values() if isinstance(v, str)}
        if not shard_files:
            issues.append(f"{WEIGHTS_INDEX} references no shard files")
        missing = [s for s in sorted(shard_files) if not (d / s).is_file()]
        if missing:
            issues.append(f"weight index references missing shard(s): {', '.join(missing)}")
    else:
        issues.append("no weights found (neither model.safetensors nor an index)")

    return issues


# --- functional checks ----------------------------------------------------------
def pick_device() -> tuple[str, torch.dtype]:
    """Mirror pipeline.py's device selection."""
    if torch.backends.mps.is_available():
        return "mps", torch.bfloat16
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    return "cpu", torch.float32


def write_model_output(name: str, prompt: str, text: str, seconds: float,
                       device: str, dtype: torch.dtype,
                       error: str | None = None, metrics: dict | None = None) -> None:
    """Write one model's results to its own files under OUTPUTS_DIR/<name>/.

    Each model gets its own subdirectory named after it, so output files are
    always distinct per model and can never collide or overwrite each other:
      tests/outputs/<name>/translated.txt  — the translated text (or the error)
      tests/outputs/<name>/translated.json — machine-readable metadata (prompt,
                                            translation, timing, device, dtype, error)
      tests/outputs/<name>/metrics.json   — quality metrics (similarity, timing, auto-recovery)

    Files are written for every tested model, successful or not, so each
    model leaves a record on disk instead of failing silently.
    """
    out_dir = OUTPUTS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    if error:
        text = ""
    body = f"ERROR: {error}\n" if error else text + "\n"
    (out_dir / "translated.txt").write_text(body, encoding="utf-8")
    payload = {
        "model": name,
        "prompt": prompt,
        "translation": text,
        "seconds": round(seconds, 2),
        "device": device,
        "dtype": str(dtype).replace("torch.", ""),
    }
    if error:
        payload["error"] = error
    (out_dir / "translated.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if metrics:
        (out_dir / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


def _read_stage_timings(video_out: Path) -> dict:
    """Stage durations (seconds) from the pipeline's .stage-timings.json sidecar.

    pipeline.py writes <output stem>.stage-timings.json next to the output on
    every run; reading it here turns the per-model video check from a bare
    total into a measured stage breakdown. Returns {} when the sidecar is
    absent or unreadable (e.g. a run that failed before writing it).
    """
    path = video_out.with_name(f"{video_out.stem}.stage-timings.json")
    try:
        stages = json.load(open(path, encoding="utf-8")).get("stages", {})
    except (OSError, json.JSONDecodeError, AttributeError):
        return {}
    return {str(k): round(float(v), 3) for k, v in stages.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)}


def run_pipeline_video(model_dir: Path, video_out: Path) -> tuple[bool, str, dict]:
    """Translate the bundled test clip end to end with `model_dir` as the
    translation model, writing the result to `video_out`.

    Runs pipeline.py as a subprocess (the same CLI the UI uses), so the
    translated video file is produced by the exact code path under test.
    The original audio is mixed under the translation at TEST_ORIGINAL_VOLUME.
    The full pipeline log is kept as `video_out.parent/pipeline.log` (the run
    is NOT quiet: the QA/glossary/alignment lines are what a human reads to
    diagnose a model's translation behaviour).
    Returns (ok, detail, metrics).
    """
    cmd = [
        sys.executable, str(PROJECT_ROOT / "pipeline.py"),
        str(TEST_INPUT),
        "--translate-model", str(model_dir),
        "--output", str(video_out),
        "--original-volume", str(TEST_ORIGINAL_VOLUME),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    output = (proc.stdout or "") + (proc.stderr or "")
    # Keep the log even on failure: that is exactly when it is needed.
    try:
        (video_out.parent / "pipeline.log").write_text(output, encoding="utf-8")
    except OSError:
        pass
    stages = _read_stage_timings(video_out)
    if proc.returncode != 0:
        tail = [line for line in output.splitlines() if line.strip()]
        return False, tail[-1] if tail else f"pipeline exited with code {proc.returncode}", \
            {"stages": stages}
    if not video_out.exists() or video_out.stat().st_size == 0:
        return False, "pipeline produced no output file", {"stages": stages}
    
    # Parse QA gate scores from the pipeline log. The translation QA gate logs
    # "QA pass/fail (lexical: ..., embedding: X.XX)" per candidate and the fast
    # path logs "passes QA (embedding X.XX)"; --quiet would suppress every such
    # line, which is why the harness must not pass it.
    qa_scores = [float(m) for m in re.findall(r"embedding: (\d+\.\d+)\)", output)]
    qa_scores += [float(m) for m in re.findall(r"passes QA \(embedding (\d+\.\d+)\)", output)]
    qa_retries = output.count("retrying ...")
    qa_passes = output.count("QA pass")
    
    metrics = {
        "output_seconds": round(_probe_duration(video_out), 2),
        "output_bytes": video_out.stat().st_size,
        "qa_gate_scores": qa_scores,
        "qa_retries": qa_retries,
        "qa_passes": qa_passes,
        "stages": stages,
    }
    return True, f"translated {TEST_INPUT.name} -> {video_out.name}", metrics


# --- alignment check ---------------------------------------------------------------
# The translated track is placed at the source segment timing, so its speech-activity
# envelope should track the original's. A misaligned track (e.g. one that was stretched
# the wrong way) drifts out of sync and fails this check.
ALIGNMENT_FRAME_S = 0.05           # seconds per analysis frame
ALIGNMENT_MIN_CORRELATION = 0.60  # fail below this envelope correlation


def _audio_of(stream_spec: str, media: Path) -> np.ndarray:
    """Extract an audio stream from a media file as a mono float32 waveform."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "a.wav"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(media), "-map", stream_spec,
             "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(out)],
            check=True, capture_output=True,
        )
        wav, _ = sf.read(str(out), dtype="float32")
        return np.asarray(wav, dtype=np.float32)


def _envelope(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (frame times, RMS energy) for a waveform."""
    w = int(ALIGNMENT_FRAME_S * sr)
    n = max(0, (len(x) - w) // (w // 2) + 1)
    idx = np.arange(w)[None, :] + np.arange(n)[:, None] * (w // 2)
    frames = x[idx]
    return np.arange(n) * (w / 2) / sr, np.sqrt((frames ** 2).mean(axis=1))


def _speech_seconds(x: np.ndarray, sr: int) -> float:
    """Approximate seconds of speech (frames whose energy exceeds 15% of peak)."""
    if not len(x):
        return 0.0
    peak = float(np.percentile(x, 90))
    active = x > max(1e-4, peak * 0.15)
    return float(np.count_nonzero(active)) * (ALIGNMENT_FRAME_S / 2)


def check_alignment(original_path: Path, translated_path: Path) -> tuple[bool, str, dict]:
    """Compare speech-activity timing between the source and translated audio.

    Both tracks contain the same content spoken at different rates (and the
    translated track is time-stretched to fill each source segment), so the
    check measures how well their speech-activity envelopes correlate and how
    much they overlap in time — not exact phoneme timing.
    Returns (ok, detail, metrics).
    """
    sr = 16000
    _, oe_raw = _envelope(_audio_of("0:a:0", original_path), sr)   # default (original) audio
    _, te_raw = _envelope(_audio_of("0:a:1", translated_path), sr)  # first translated track

    # Keep overlapping frames only: compare the envelopes on a common length.
    n = min(len(oe_raw), len(te_raw))
    if n < 8:
        return False, "audio too short to compare", {}
    oe = oe_raw[:n]
    te = te_raw[:n]
    denom_o = np.sqrt((oe ** 2).sum())
    denom_t = np.sqrt((te ** 2).sum())
    if denom_o <= 0 or denom_t <= 0:
        return False, "one of the tracks is silent", {}
    # Correlate the two energy envelopes directly (same content, same timeline).
    correlation = float((oe * te).sum() / (denom_o * denom_t)) if denom_o > 0 and denom_t > 0 else 0.0

    # Best correlation over a wide lag range, to detect that the translation is
    # offset in time from the source.
    best_lag, best_corr = 0, correlation
    for lag in range(-20, 21):  # ±500ms in 25ms frames
        if lag == 0:
            continue
        a = oe[max(0, -lag):n - max(0, lag)]
        b = te[max(0, lag):n - max(0, -lag)]
        if len(a) < 8:
            continue
        d = np.sqrt((a ** 2).sum() * (b ** 2).sum())
        c = float((a * b).sum() / d) if d > 0 else 0.0
        if c > best_corr:
            best_corr, best_lag = c, lag

    # Overlap of the two speech-time regions (the activity envelopes should cover
    # the same parts of the clip if the translation is aligned with the source).
    o_act = oe_raw > max(1e-4, float(np.percentile(oe_raw, 90)) * 0.15)
    t_act = te_raw > max(1e-4, float(np.percentile(te_raw, 90)) * 0.15)
    both = np.count_nonzero(o_act[:n] & t_act[:n])
    either = np.count_nonzero(o_act[:n] | t_act[:n])
    overlap = float(both / either) if either else 0.0

    worst_lag_s = best_lag * (ALIGNMENT_FRAME_S / 2)
    detail = (f"correlation={correlation:.3f} (peak {best_corr:.3f} at {worst_lag_s:+.2f}s), "
              f"speech-time overlap={overlap:.2f}")
    
    metrics = {
        "source_speech_seconds": round(_speech_seconds(oe_raw, sr), 2),
        "translated_speech_seconds": round(_speech_seconds(te_raw, sr), 2),
        "correlation": round(correlation, 3),
        "peak_lag_seconds": round(worst_lag_s, 2),
        "speech_time_overlap": round(overlap, 2),
    }
    
    # Aligned tracks are best matched at (near) zero offset. A best match at a
    # nonzero lag means the translated track is systematically out of sync.
    ok = abs(best_lag) <= 1 and correlation >= ALIGNMENT_MIN_CORRELATION
    if not ok:
        return False, f"translation not aligned with source: {detail}", metrics
    return True, detail, metrics


# --- runner -------------------------------------------------------------------------
def clean_outputs() -> int:
    """Remove previous model-test outputs so every run starts clean.

    Only removes subdirectories that look like this test's own model output
    directories (they contain a translated.json marker). Files directly in
    tests/outputs/ belong to other suites (e.g. the full pipeline test's
    translated.mkv, SRT, sidecars and logs) and must never be touched: this
    test runs in the middle of run_tests.sh, and deleting pipeline artifacts
    here would break the dubbing-quality / subtitle / speech-rate stages that
    follow it.

    Returns the number of directories removed.
    """
    removed = 0
    if OUTPUTS_DIR.exists():
        for child in OUTPUTS_DIR.iterdir():
            try:
                if child.is_dir() and (child / "translated.json").exists():
                    shutil.rmtree(child)
                    removed += 1
            except OSError:
                pass
    return removed


def run(structural_only: bool, only: list[str] | None) -> int:
    if not MODELS_DIR.is_dir():
        print(f"ERROR: {MODELS_DIR} not found", file=sys.stderr)
        return 2

    # Clean previous outputs
    removed = clean_outputs()
    if removed:
        print(f"Cleaned {removed} previous output item(s) from {OUTPUTS_DIR.name}/.", flush=True)

    # Discover models
    if only:
        wanted = {o.rstrip("/") for o in only}
        dirs = [MODELS_DIR / w for w in wanted]
        missing = [w for w, p in zip(only, dirs) if not p.is_dir()]
        if missing:
            print(f"ERROR: no such model directory/names: {', '.join(missing)}", file=sys.stderr)
            return 2
    else:
        dirs = discover_translation_models()
        if not dirs:
            print(f"ERROR: no translation models found under {MODELS_DIR}", file=sys.stderr)
            print("       Download one first (see README.md), or pass --model.", file=sys.stderr)
            return 2

    device, dtype = pick_device()
    failures = 0

    for d in dirs:
        name = d.name
        model_ok = True
        metrics: dict = {}
        print(f"\n=== {name} ===", flush=True)

        # Structural
        issues = check_structure(d)
        if issues:
            model_ok = False
            print(f"  [FAIL] structural: {'; '.join(issues)}")
        else:
            print("  [ok] structural: config, tokenizer and weights present")

        if not structural_only:
            # Functional
            t0 = time.time()
            text = ""
            f_metrics: dict = {}
            try:
                ok, text, detail, f_metrics = check_functional(d, device, dtype)
            except Exception as exc:  # noqa: BLE001
                ok, text, detail = False, "", f"{type(exc).__name__}: {exc}"
            dt = time.time() - t0
            metrics["functional"] = f_metrics

            # Write this model's results to its own subdirectory (successful or
            # not) so output files are always distinct per model and every tested
            # model leaves a record on disk.
            write_model_output(name, PROMPT, text, dt, device, dtype,
                               error=detail if not ok else None, metrics=f_metrics)

            status = "ok" if ok else "FAIL"
            if not ok:
                model_ok = False
            print(f"  [{status}] functional ({dt:.1f}s): {detail}", flush=True)
            out_dir = OUTPUTS_DIR / name
            print(f"  [{status}] wrote {out_dir / 'translated.txt'} "
                  f"and {out_dir / 'translated.json'}", flush=True)

            # Translate the bundled test clip end to end with this model, so each
            # model's output directory also contains a translated video file.
            video_out = out_dir / "translated.mkv"
            v0 = time.time()
            v_ok, v_detail, v_metrics = run_pipeline_video(d, video_out)
            vdt = time.time() - v0
            metrics["video"] = v_metrics
            v_status = "ok" if v_ok else "FAIL"
            if not v_ok:
                model_ok = False
            print(f"  [{v_status}] video ({vdt:.1f}s): {v_detail}", flush=True)
            if v_metrics.get("stages"):
                ranked = sorted(v_metrics["stages"].items(), key=lambda kv: -kv[1])
                print("  [stages] " + ", ".join(f"{k} {s:.1f}s" for k, s in ranked), flush=True)

            # Verify the translated track is aligned with the source timing.
            if v_ok:
                a0 = time.time()
                try:
                    al_ok, al_detail, al_metrics = check_alignment(TEST_INPUT, video_out)
                except Exception as exc:  # noqa: BLE001
                    al_ok, al_detail, al_metrics = False, f"{type(exc).__name__}: {exc}", {}
                adt = time.time() - a0
                metrics["alignment"] = al_metrics
                al_status = "ok" if al_ok else "FAIL"
                if not al_ok:
                    model_ok = False
                print(f"  [{al_status}] alignment ({adt:.1f}s): {al_detail}", flush=True)

            # Write metrics.json
            metrics_path = out_dir / "metrics.json"
            metrics_path.write_text(
                json.dumps({"model": name, "device": device, "dtype": str(dtype).replace("torch.", ""), "checks": metrics},
                           ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"  [{status}] wrote {metrics_path.name}", flush=True)

        # Free memory before the next model.
        if device == "mps":
            torch.mps.empty_cache()

        # A model counts as failed if any of its checks failed (counted once).
        if not model_ok:
            failures += 1

    total = len(dirs)
    print(f"\nSummary: {total - failures}/{total} model(s) passed.")
    return 1 if failures else 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Test every translation model downloaded into models/ "
                    "(structural + functional checks; any size, e.g. 4B, 8B)."
    )
    p.add_argument("--structural-only", action="store_true",
                   help="run only the structural checks (do not load the models)")
    p.add_argument("--model", action="append", default=None, metavar="NAME",
                   help="test only the given model directory name (repeatable)")
    p.add_argument("--list", action="store_true",
                   help="list the discovered translation models (one name per line) and exit; "
                        "used by run_tests.sh to build its interactive model menu")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.list:
        for model_dir in discover_translation_models():
            print(model_dir.name)
        sys.exit(0)
    sys.exit(run(structural_only=args.structural_only, only=args.model))

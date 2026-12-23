#!/usr/bin/env python3
"""Generate a speech-rate test video (4 tiers, ~1:12) with Qwen3-TTS.

Four tiers of continuous English narration (one topic, one voice) whose pace
rises from ~110 wpm through ~150 and ~200 to ~500 wpm. Speech is
synthesized with the project's Qwen3-TTS CustomVoice model, so the source text
is known exactly and the voice is natural speech (unlike the old `say`-based
ramp). The TTS model has no speed parameter and its natural pace varies widely
between samples of the same text, so each tier synthesizes several takes
(--takes) and keeps the one closest to its target wpm; the residual is
time-stretched (pitch-preserved, librosa phase vocoder), clamped to
MAX_STRETCH. The slow tier uses a slow-pace instruct, the fast and blazing
tiers the repo's fast-pace instruct; the blazing tier is intentionally
stretched far past natural pace (Qwen3-TTS tops out around ~200 wpm) so the
fixture exercises very fast source speech.

Writes:
  tests/test_speech_rate.mkv          test video (H.264 + AAC 48 kHz stereo, ~1:00)
  tests/test_speech_rate.truth.json   ground truth: per-tier text, word count,
                                      start/end on the timeline, measured wpm

Usage:
    .venv/bin/python tests/make_speech_rate_video_tts.py [--out tests/test_speech_rate.mkv]
                                                         [--speaker Ryan]
                                                         [--device auto|mps|cuda|cpu]
                                                         [--no-level-match]

Requires ffmpeg, numpy, soundfile, Pillow, librosa, soxr, and the Qwen3-TTS
model under models/.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vtlib.config import TTS_MODEL_PATH, NEUTRAL_INSTRUCT, FAST_PACE_INSTRUCT
from vtlib.tts import trim_edges

SR = 48000
TOTAL_DURATION = 60.0   # 1:00
LEAD_IN = 1.0           # silence before the first tier
TIER_GAP = 1.2          # silence between tiers (a paragraph break)
WIDTH, HEIGHT = 854, 480

# Test-only slow-pace instruct (the repo's config pins the fast one; the natural
# delivery is NEUTRAL_INSTRUCT). Qwen3-TTS has no speed parameter and its natural
# pace varies a lot between samples of the same text, so each tier synthesizes
# several takes and keeps the one closest to its target wpm; the residual is
# time-stretched, clamped to MAX_STRETCH. The first three tiers stay close to
# natural speech; the blazing tier deliberately stretches past it (Qwen3-TTS
# tops out around ~200 wpm, so 500 wpm needs roughly x2.5-3.5).
SLOW_INSTRUCT = ("Speak slowly and clearly, in a calm neutral tone, "
                 "pausing gently between phrases.")
MAX_STRETCH = 3.5       # clamp for the pitch-preserved fit stretch (either way);
                        # the blazing tier relies on the high end to reach 500 wpm
TARGET_TIER_RMS_DBFS = -20.0  # per-tier loudness match: raw TTS takes vary widely

TIERS = [
    {
        "name": "slow", "target_wpm": 110, "instruct": SLOW_INSTRUCT,
        "text": (
            "Good evening, and welcome. Tonight we take a slow walk through the history "
            "of the lighthouse. For thousands of years, sailors have looked to the shore "
            "for a light in the dark."
        ),
    },
    {
        "name": "normal", "target_wpm": 150,
        "text": (
            "For many centuries, lighthouses changed very little. They burned wood, then "
            "coal, and later oil lamps. The keepers lived lonely lives. Every evening they "
            "climbed the stairs, trimmed the wicks, and cleaned the soot from the glass. "
            "If the flame went out during a storm, a ship could be lost."
        ),
    },
    {
        "name": "fast", "target_wpm": 200, "instruct": FAST_PACE_INSTRUCT,
        "text": (
            "By the end of that century, engineers were building towers in places that had "
            "seemed impossible. They anchored them to bare rocks in the open ocean. Workers "
            "could only land for a few hours at low tide, so a single tower often took many "
            "years to finish. When electricity arrived, the oil lamps were replaced by "
            "bright electric bulbs."
        ),
    },
    {
        "name": "blazing", "target_wpm": 500, "instruct": FAST_PACE_INSTRUCT,
        "text": (
            "Speed is the whole point now. Trains cut the travel time between ports to "
            "hours. Cables carried warnings faster than any ship. The keepers learned to "
            "read the telegraph while they trimmed the wicks. Storms still came, but the "
            "lights never failed. By dawn the channel buoys had shifted, the tugs were "
            "lined up, and the pilots were already aboard. Nothing waits for anyone on a "
            "fast coast. You keep the light burning, you keep the rhythm, and the harbor "
            "keeps its promise. That is the whole job, and it never slows down for "
            "weather, war, or night."
        ),
    },
]

TIER_COLORS = [(24, 60, 110), (40, 110, 80), (160, 70, 30), (140, 40, 110)]


def word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9']+", text))


def synth_tts(model, text: str, instruct: str, speaker: str) -> np.ndarray:
    """Synthesize `text` with Qwen3-TTS; mono float32 @ SR with edge silence trimmed."""
    results, sr = model.generate_custom_voice(
        text=[text], speaker=[speaker], language=["English"],
        instruct=[instruct], non_streaming_mode=True,
    )
    # A glitched MPS generation can come back with an empty result list or a
    # zero sample rate (the resample below would divide by zero); both are
    # retryable - build_tier counts them as failed takes.
    if not results or not sr:
        raise RuntimeError("TTS produced no audio")
    wav = np.asarray(results[0], dtype=np.float32)
    if sr != SR:
        import scipy.signal
        wav = scipy.signal.resample(wav, int(round(len(wav) * SR / sr))).astype(np.float32)
    if wav.size == 0:
        raise RuntimeError("TTS produced empty audio")
    return trim_edges(wav, SR)


def stretch_to_wpm(audio: np.ndarray, words: int, target_wpm: float) -> tuple[np.ndarray, float]:
    """Time-stretch (pitch-preserved) toward `target_wpm`; returns (audio, applied rate).

    rate > 1 speeds up, < 1 slows down (librosa convention: output length scales
    by 1/rate), clamped to MAX_STRETCH so the speech stays natural. Skipped when
    the rendering is already within 3% of the (clamped) target.
    """
    dur = len(audio) / SR
    if dur <= 0:
        return audio, 1.0
    target_dur = words * 60.0 / target_wpm
    rate = min(max(dur / target_dur, 1.0 / MAX_STRETCH), MAX_STRETCH)
    if abs(rate - 1.0) <= 0.03:
        return audio, 1.0
    import librosa
    stretched = librosa.effects.time_stretch(audio, rate=rate)
    # Nudge to the length the (clamped) rate actually implies - librosa quantizes
    # to frames; a sub-1% change, so linear interpolation is pitch-safe. The nudge
    # must NOT force the unclamped target: when MAX_STRETCH binds, the achieved
    # wpm differs from the target and the truth records the measured value.
    expected_samples = max(1, int(round(dur / rate * SR)))
    if len(stretched) > 0 and abs(len(stretched) - expected_samples) > max(1, int(0.005 * SR)):
        xi = np.linspace(0, len(stretched) - 1, expected_samples)
        stretched = np.interp(xi, np.arange(len(stretched)), stretched).astype(np.float32)
    return trim_edges(np.asarray(stretched, dtype=np.float32), SR), rate


def build_tier(model, tier: dict, speaker: str, takes: int, max_takes: int,
               target_rms_db: float | None = TARGET_TIER_RMS_DBFS) -> dict:
    """Synthesize takes of one tier, keep the take whose natural pace is closest
    to the tier's target wpm, and stretch it (clamped) to the target.

    Qwen3-TTS has no speed parameter and its natural pace varies widely between
    samples of the same text, so take selection - not stretching - does most of
    the pace work; the clamped stretch only trims the residual. A take can reach
    the target within the clamp when its natural pace lies in
    [target / MAX_STRETCH, target * MAX_STRETCH]; when the first `takes` samples
    miss that window, more takes are generated (up to `max_takes`) instead of
    stretching past the clamp. If none lands in the window, the closest take is
    kept and the truth records the measured wpm.

    The chosen take is level-matched to `target_rms_db` dB RMS so the tiers do
    not differ in loudness; pass None to keep the raw TTS output level.
    """
    instruct = tier.get("instruct") or NEUTRAL_INSTRUCT
    words = word_count(tier["text"])
    target = tier["target_wpm"]
    lo, hi = target / MAX_STRETCH, target * MAX_STRETCH

    best: tuple[float, np.ndarray, float] | None = None
    attempts = 0
    while attempts < max_takes:
        if attempts >= takes and best is not None and lo <= best[2] <= hi:
            break   # enough takes and one of them can reach the target
        attempts += 1
        try:
            audio = synth_tts(model, tier["text"], instruct, speaker)
        except Exception as e:  # noqa: BLE001 - transient TTS/MPS glitch: retry the take
            print(f"  take {attempts}: synthesis failed ({e}); retrying ...")
            continue
        natural_wpm = words * 60.0 / (len(audio) / SR)
        dist = abs(natural_wpm - target)
        print(f"  take {attempts}: {natural_wpm:5.1f} wpm"
              + ("" if lo <= natural_wpm <= hi else "  (out of stretch reach)"))
        if best is None or dist < best[0]:
            best = (dist, audio, natural_wpm)
    assert best is not None, f"no usable take for tier {tier['name']!r} in {attempts} attempt(s)"
    _, audio, natural_wpm = best

    audio, rate = stretch_to_wpm(audio, words, target)
    if target_rms_db is not None:
        rms = np.sqrt(np.mean(audio ** 2)) + 1e-12
        audio = audio * ((10 ** (target_rms_db / 20)) / rms)
    measured_wpm = words * 60.0 / (len(audio) / SR)
    return {"audio": audio, "words": words, "natural_wpm": natural_wpm,
            "stretch_rate": rate, "measured_wpm": measured_wpm, "instruct": instruct,
            "takes": attempts}


def room_tone(n: int, level_dbfs: float = -62.0, seed: int = 7) -> np.ndarray:
    """Low-level pinkish noise so the track never sits at digital zero."""
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n).astype(np.float32)
    # One-pole low-pass for a darker, room-like spectrum.
    from scipy.signal import lfilter
    noise = lfilter([0.05], [1, -0.95], white).astype(np.float32)
    noise /= np.sqrt(np.mean(noise ** 2)) + 1e-12
    return noise * (10 ** (level_dbfs / 20))


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/SFNS.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def render_frames(tiers: list[dict], frames_dir: Path, total_s: int) -> None:
    """One frame per second: current tier, its pace, and overall progress."""
    f_small, f_big, f_mid = _font(22), _font(54), _font(30)
    label = f"{total_s // 60:02d}:{total_s % 60:02d}"
    for sec in range(total_s):
        t = sec + 0.5
        cur = next((x for x in tiers if x["start_s"] - TIER_GAP <= t < x["end_s"]), None)
        if cur is None:
            cur = tiers[-1] if t >= tiers[-1]["end_s"] else tiers[0]
        idx = cur["index"]
        img = Image.new("RGB", (WIDTH, HEIGHT), TIER_COLORS[idx - 1])
        d = ImageDraw.Draw(img)
        d.text((32, 24), "Speech-rate ramp test  |  source: English (Qwen3-TTS)",
               font=f_small, fill=(220, 220, 220))
        d.text((32, 150), f"Tier {idx}/{len(tiers)}: {cur['name'].upper()}", font=f_big,
               fill=(255, 255, 255))
        d.text((32, 225), f"~{cur['measured_wpm']:.0f} words per minute", font=f_mid,
               fill=(235, 235, 235))
        # Overall progress bar with tier boundaries.
        x0, x1, y = 32, WIDTH - 32, HEIGHT - 70
        d.rectangle([x0, y, x1, y + 14], outline=(255, 255, 255))
        d.rectangle([x0, y, x0 + int((x1 - x0) * t / total_s), y + 14], fill=(255, 255, 255))
        for x in tiers[1:]:
            bx = x0 + int((x1 - x0) * x["start_s"] / total_s)
            d.line([bx, y - 6, bx, y + 20], fill=(255, 255, 255), width=2)
        mm, ss = divmod(sec, 60)
        d.text((32, HEIGHT - 45), f"{mm:02d}:{ss:02d} / {label}", font=f_small,
               fill=(220, 220, 220))
        img.save(frames_dir / f"f{sec:04d}.png")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path,
                    default=Path(__file__).resolve().parent / "test_speech_rate.mkv")
    ap.add_argument("--speaker", type=str, default="Ryan",
                    help="Qwen3-TTS CustomVoice speaker (default: Ryan)")
    ap.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto",
                    help="Compute device (default: auto; prefers the Apple GPU)")
    ap.add_argument("--takes", type=int, default=3,
                    help="Minimum synthesis takes per tier (default: 3)")
    ap.add_argument("--max-takes", type=int, default=10,
                    help="Maximum synthesis takes per tier when none of the first --takes "
                         "can reach the target wpm within the stretch clamp (default: 10)")
    ap.add_argument("--no-level-match", action="store_true",
                    help="Keep the raw Qwen3-TTS output level per tier instead of matching "
                         f"every tier to {TARGET_TIER_RMS_DBFS:.0f} dB RMS (the tiers then "
                         "differ in loudness, as real TTS samples do)")
    args = ap.parse_args()
    if not shutil.which("ffmpeg"):
        print("ERROR: needs ffmpeg on PATH", file=sys.stderr)
        return 2

    out: Path = args.out.resolve()
    truth_path = out.with_suffix(".truth.json")

    import torch
    device = args.device
    if device == "auto":
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
    dtype = torch.float32 if device == "cpu" else torch.bfloat16

    from qwen_tts import Qwen3TTSModel
    print(f"Loading Qwen3-TTS ({TTS_MODEL_PATH.name}) on {device} ...")
    model = Qwen3TTSModel.from_pretrained(str(TTS_MODEL_PATH), device_map=device, dtype=dtype)
    try:
        supported = model.get_supported_speakers()
    except Exception:  # noqa: BLE001
        supported = None
    if supported is not None:
        names = [str(s) for s in supported]
        if args.speaker not in names and args.speaker.lower() not in [n.lower() for n in names]:
            print(f"ERROR: speaker {args.speaker!r} not supported; available: {names}",
                  file=sys.stderr)
            return 2

    print("Level matching: " + ("off (raw TTS levels)" if args.no_level_match
                                else f"{TARGET_TIER_RMS_DBFS:.0f} dB RMS per tier"))
    with tempfile.TemporaryDirectory(prefix="speech_rate_tts_") as tmp:
        work = Path(tmp)
        pieces: list[np.ndarray] = [np.zeros(int(LEAD_IN * SR), dtype=np.float32)]
        cursor = LEAD_IN
        tiers_out = []
        for i, tier in enumerate(TIERS, 1):
            info = build_tier(model, tier, args.speaker, args.takes, args.max_takes,
                              None if args.no_level_match else TARGET_TIER_RMS_DBFS)
            audio = info.pop("audio")
            takes_used = info.pop("takes")
            dur = len(audio) / SR
            if i > 1:
                pieces.append(np.zeros(int(TIER_GAP * SR), dtype=np.float32))
                cursor += TIER_GAP
            pieces.append(audio)
            tiers_out.append({
                "index": i, "name": tier["name"], "target_wpm": tier["target_wpm"],
                "measured_wpm": round(info["measured_wpm"], 1),
                "natural_wpm": round(info["natural_wpm"], 1),
                "stretch_rate": round(info["stretch_rate"], 3),
                "instruct": info["instruct"], "takes": takes_used,
                "start_s": round(cursor, 3), "end_s": round(cursor + dur, 3),
                "duration_s": round(dur, 3), "words": info["words"],
                "text": tier["text"],
            })
            print(f"tier {i} {tier['name']:>7}: {info['words']:3d} words, {dur:5.1f}s, "
                  f"{info['measured_wpm']:5.1f} wpm (natural {info['natural_wpm']:.1f}, "
                  f"stretch x{info['stretch_rate']:.2f}, {takes_used} take(s))")
            cursor += dur

        speech = np.concatenate(pieces)
        total_s = int(np.ceil(max(TOTAL_DURATION, len(speech) / SR)))
        n_total = total_s * int(SR)
        track = np.zeros(n_total, dtype=np.float32)
        track[: len(speech)] = speech
        track += room_tone(n_total)
        peak = np.max(np.abs(track))
        if peak > 0.89:  # keep ~1 dB headroom
            track *= 0.89 / peak
        audio_wav = work / "audio.wav"
        sf.write(str(audio_wav), np.stack([track, track], axis=1), SR, subtype="PCM_16")

        frames = work / "frames"
        frames.mkdir()
        render_frames(tiers_out, frames, total_s)
        subprocess.run([
            "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
            "-framerate", "1", "-i", str(frames / "f%04d.png"),
            "-i", str(audio_wav),
            "-map", "0:v", "-map", "1:a",
            "-c:v", "libx264", "-r", "25", "-pix_fmt", "yuv420p", "-tune", "stillimage",
            "-crf", "28",
            "-c:a", "aac", "-b:a", "160k", "-ar", str(SR), "-ac", "2",
            "-metadata:s:a:0", "language=eng",
            "-t", f"{total_s}",
            str(out),
        ], check=True)

    truth = {
        "voice": args.speaker, "tts_model": TTS_MODEL_PATH.name, "generator": "qwen3-tts",
        "level_match": not args.no_level_match,
        "tier_rms_db": None if args.no_level_match else TARGET_TIER_RMS_DBFS,
        "duration_s": float(total_s), "sample_rate": SR,
        "lead_in_s": LEAD_IN, "tier_gap_s": TIER_GAP, "tiers": tiers_out,
    }
    truth_path.write_text(json.dumps(truth, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out} ({total_s}s) and {truth_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
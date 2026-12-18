#!/usr/bin/env python3
"""Generate a 5-minute speech-rate ramp test video (very slow -> very very fast).

Six tiers of continuous English narration (one topic, one voice) whose pace rises
from ~100 wpm to ~350 wpm, each ~50 s long. Writes:

  tests/test_speech_rate.mkv          test video (H.264 + AAC 48 kHz stereo, 5:00)
  tests/test_speech_rate.truth.json   ground truth: per-tier text, word count,
                                      start/end on the timeline, measured wpm

Speech is synthesized with macOS `say` so the source text is known exactly;
tests/eval_speech_rate.py uses it to score each pipeline stage per tier.
Slow tiers are produced the way slow speakers talk (lowest articulation rate +
longer pauses between phrases); fast tiers raise the articulation rate with no
added pauses. Each tier is calibrated to its target words-per-minute.

Usage:
    .venv/bin/python tests/make_speech_rate_video.py [--out tests/test_speech_rate.mkv]

Requires macOS (`say`), ffmpeg, numpy, soundfile, Pillow.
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

SR = 48000
TOTAL_DURATION = 300.0   # 5:00
LEAD_IN = 1.0            # silence before the first tier
TIER_GAP = 1.2           # silence between tiers (a paragraph break)
VOICE = "Samantha"
MIN_SAY_RATE = 90        # `say` articulation bottoms out around here
WIDTH, HEIGHT = 854, 480

TIERS = [
    {
        "name": "very slow", "target_wpm": 100,
        "text": (
            "Good evening, and welcome. Tonight, we will take a slow walk through the history "
            "of the lighthouse. For thousands of years, sailors have looked to the shore for a "
            "light in the dark. The first lighthouses were simple fires, burning on hilltops "
            "near busy harbors. The most famous of them stood in Alexandria, in Egypt. It was "
            "more than one hundred meters tall, and it guided ships for over a thousand years. "
            "Nothing of it remains today."
        ),
    },
    {
        "name": "slow", "target_wpm": 130,
        "text": (
            "For many centuries after that, lighthouses changed very little. They burned wood, "
            "then coal, and later candles and oil lamps. The keepers who tended them lived "
            "lonely lives. Every evening they climbed the stairs, trimmed the wicks, and cleaned "
            "the soot from the glass. If the flame went out during a storm, a ship could be "
            "lost. So the keeper stayed awake through the night, listening to the wind and "
            "watching the water. Many of them kept a diary, and some of those diaries still "
            "survive. They describe long winters, broken windows, and the quiet pride of a job "
            "done well. It was hard and honest work."
        ),
    },
    {
        "name": "normal", "target_wpm": 160,
        "text": (
            "Everything changed in the early nineteenth century, when a French physicist named "
            "Augustin Fresnel designed a new kind of lens. Instead of one heavy piece of curved "
            "glass, he arranged rings of prisms around a single lamp. The prisms bent the "
            "scattered light into one powerful beam. A Fresnel lens could throw a light more "
            "than thirty kilometers, using a flame no brighter than an ordinary household lamp. "
            "Within a few decades, his design was installed in lighthouses all over the world. "
            "Each lighthouse was also given its own pattern of flashes, so that a captain could "
            "tell exactly which stretch of coast he was looking at, even in the middle of the "
            "night. A long flash, two short ones, a pause, and the navigator knew precisely "
            "where he was."
        ),
    },
    {
        "name": "fast", "target_wpm": 200,
        "text": (
            "By the end of that century, engineers were building towers in places that had "
            "seemed impossible. They anchored them to bare rocks in the open ocean, where storm "
            "waves could rise higher than a house. Workers could only land on those rocks for a "
            "few hours at low tide, so a single tower often took many years to finish. Every "
            "stone was cut on the mainland, numbered, shipped out one by one, and locked into "
            "its neighbors like a giant puzzle. When electricity arrived, the oil lamps were "
            "replaced by bright electric bulbs, and the heavy clockwork that turned the lens was "
            "replaced by small electric motors. Radio beacons followed, then radar, and suddenly "
            "a ship did not need to see the light at all to know where it was. The keepers "
            "began to wonder how long their jobs would last. Some of them trained as radio "
            "operators, some moved back to the mainland, and a few stayed on their rocks until "
            "the very last day."
        ),
    },
    {
        "name": "very fast", "target_wpm": 260,
        "text": (
            "Today, almost every lighthouse in the world is automatic. There are no keepers "
            "anymore, no diaries, and nobody climbing the stairs at sunset. A small computer "
            "switches the lamp on and off, a solar panel charges the batteries, and a technician "
            "visits a couple of times a year to check that everything still works. Satellite "
            "navigation has made most of these towers unnecessary for large ships, which now "
            "follow a dot on a screen instead of a light on the horizon. And yet many countries "
            "have decided to keep their lighthouses running anyway. Small fishing boats and "
            "sailing yachts still rely on them when their electronics fail, and the towers have "
            "become symbols of safety, of patience, and of people who watched over strangers "
            "they would never meet. Some lighthouses have been turned into museums, some into "
            "small hotels, and a few into homes for artists and writers who want to live at the "
            "very edge of the sea. Volunteers repaint them, historians collect the old logbooks, "
            "and photographers travel across whole continents just to capture one of them in a "
            "storm. In some places, you can even spend a night in the keeper's cottage and "
            "switch on the light yourself."
        ),
    },
    {
        "name": "very very fast", "target_wpm": 350,
        "text": (
            "Now, I promised to finish on time, so here is everything else, as quickly as I can "
            "possibly say it. The tallest traditional lighthouse in Europe stands on a tiny "
            "island off the coast of Brittany in France, and climbing it means more than three "
            "hundred and sixty steps. The oldest lighthouse that still works is a Roman tower in "
            "the north of Spain, built nearly two thousand years ago and still shining every "
            "single night. On a remote island in Scotland, three keepers vanished without a "
            "trace more than a century ago, and nobody has ever fully explained what happened to "
            "them. In America, one famous lighthouse was moved almost a kilometer inland on "
            "rails, because the sea was eating away the beach beneath it. Some keepers raised "
            "whole families on rocks so small that the children were tied to a rope whenever "
            "they played outside. Others grew vegetables in boxes of soil carried from the "
            "mainland, kept goats and chickens, and taught their kids to read by lamplight. "
            "Lighthouses have appeared in countless novels, paintings, songs, and films, and "
            "every summer thousands of tourists climb them just to stand at the top and look at "
            "the view. Engineers still study their designs, because a tower that survives two "
            "hundred years of storms has a lot to teach us about building things that last. So "
            "the next time you see a light blinking far away on a dark coast, remember the fire "
            "on the hill, the keeper with his lamp, the lens of prisms, and the quiet machines "
            "that keep the light turning tonight. Thank you very much for listening, and good "
            "night."
        ),
    },
]

TIER_COLORS = [(24, 60, 110), (30, 90, 120), (40, 110, 80), (140, 110, 30), (160, 70, 30), (150, 30, 40)]


def word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9']+", text))


def _say_markup(text: str, pause_ms: int) -> str:
    """Insert explicit silences: full pause after sentences, a third of it after commas."""
    if pause_ms <= 0:
        return text
    text = re.sub(r"([.!?])\s+", rf"\1 [[slnc {pause_ms}]] ", text)
    return re.sub(r",\s+", f", [[slnc {max(1, pause_ms // 3)}]] ", text)


def synth(text: str, rate: int, pause_ms: int, work: Path) -> np.ndarray:
    """Synthesize `text` with `say`, return mono float32 @ SR with edge silence trimmed."""
    aiff = work / "tier.aiff"
    wav = work / "tier.wav"
    subprocess.run(["say", "-v", VOICE, "-r", str(rate), "-o", str(aiff), _say_markup(text, pause_ms)],
                   check=True)
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(aiff),
                    "-ac", "1", "-ar", str(SR), "-c:a", "pcm_f32le", str(wav)], check=True)
    audio, _ = sf.read(str(wav), dtype="float32")
    above = np.flatnonzero(np.abs(audio) > 10 ** (-50 / 20))
    if above.size:
        audio = audio[max(0, above[0] - int(0.02 * SR)): above[-1] + int(0.05 * SR)]
    return audio


def calibrate(tier: dict, work: Path) -> tuple[np.ndarray, int, int, float]:
    """Find the say rate / pause length that hits the tier's target wpm (within ~2%)."""
    words = word_count(tier["text"])
    target = tier["target_wpm"]

    def wpm(audio: np.ndarray) -> float:
        return words * 60.0 / (len(audio) / SR)

    base = synth(tier["text"], MIN_SAY_RATE, 0, work)
    if wpm(base) > target:
        # Slower than the voice can articulate: keep the lowest rate, add pauses.
        lo, hi = 0, 3000
        best = (base, MIN_SAY_RATE, 0)
        for _ in range(10):
            mid = (lo + hi) // 2
            audio = synth(tier["text"], MIN_SAY_RATE, mid, work)
            best = (audio, MIN_SAY_RATE, mid)
            if abs(wpm(audio) - target) / target < 0.02:
                break
            if wpm(audio) > target:
                lo = mid
            else:
                hi = mid
        return best[0], best[1], best[2], wpm(best[0])

    lo, hi = MIN_SAY_RATE, 720
    best = (base, MIN_SAY_RATE, 0)
    for _ in range(12):
        mid = (lo + hi) // 2
        audio = synth(tier["text"], mid, 0, work)
        best = (audio, mid, 0)
        if abs(wpm(audio) - target) / target < 0.02:
            break
        if wpm(audio) < target:
            lo = mid
        else:
            hi = mid
    return best[0], best[1], best[2], wpm(best[0])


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


def render_frames(tiers: list[dict], frames_dir: Path) -> None:
    """One frame per second: current tier, its pace, and overall progress."""
    f_small, f_big, f_mid = _font(22), _font(54), _font(30)
    for sec in range(int(TOTAL_DURATION)):
        t = sec + 0.5
        cur = next((x for x in tiers if x["start_s"] - TIER_GAP <= t < x["end_s"]), None)
        if cur is None:
            cur = tiers[-1] if t >= tiers[-1]["end_s"] else tiers[0]
        idx = cur["index"]
        img = Image.new("RGB", (WIDTH, HEIGHT), TIER_COLORS[idx - 1])
        d = ImageDraw.Draw(img)
        d.text((32, 24), "Speech-rate ramp test  |  source: English", font=f_small, fill=(220, 220, 220))
        d.text((32, 150), f"Tier {idx}/{len(tiers)}: {cur['name'].upper()}", font=f_big, fill=(255, 255, 255))
        d.text((32, 225), f"~{cur['measured_wpm']:.0f} words per minute", font=f_mid, fill=(235, 235, 235))
        # Overall progress bar with tier boundaries.
        x0, x1, y = 32, WIDTH - 32, HEIGHT - 70
        d.rectangle([x0, y, x1, y + 14], outline=(255, 255, 255))
        d.rectangle([x0, y, x0 + int((x1 - x0) * t / TOTAL_DURATION), y + 14], fill=(255, 255, 255))
        for x in tiers[1:]:
            bx = x0 + int((x1 - x0) * x["start_s"] / TOTAL_DURATION)
            d.line([bx, y - 6, bx, y + 20], fill=(255, 255, 255), width=2)
        mm, ss = divmod(sec, 60)
        d.text((32, HEIGHT - 45), f"{mm:02d}:{ss:02d} / 05:00", font=f_small, fill=(220, 220, 220))
        img.save(frames_dir / f"f{sec:04d}.png")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "test_speech_rate.mkv")
    args = ap.parse_args()
    if not shutil.which("say") or not shutil.which("ffmpeg"):
        print("ERROR: needs macOS `say` and ffmpeg on PATH", file=sys.stderr)
        return 2

    out: Path = args.out.resolve()
    truth_path = out.with_suffix(".truth.json")
    with tempfile.TemporaryDirectory(prefix="speech_rate_") as tmp:
        work = Path(tmp)
        pieces: list[np.ndarray] = [np.zeros(int(LEAD_IN * SR), dtype=np.float32)]
        cursor = LEAD_IN
        tiers_out = []
        for i, tier in enumerate(TIERS, 1):
            audio, rate, pause, wpm = calibrate(tier, work)
            dur = len(audio) / SR
            if i > 1:
                pieces.append(np.zeros(int(TIER_GAP * SR), dtype=np.float32))
                cursor += TIER_GAP
            pieces.append(audio)
            tiers_out.append({
                "index": i, "name": tier["name"], "target_wpm": tier["target_wpm"],
                "measured_wpm": round(wpm, 1), "say_rate": rate, "pause_ms": pause,
                "start_s": round(cursor, 3), "end_s": round(cursor + dur, 3),
                "duration_s": round(dur, 3), "words": word_count(tier["text"]),
                "text": tier["text"],
            })
            print(f"tier {i} {tier['name']:>15}: {word_count(tier['text']):3d} words, "
                  f"{dur:5.1f}s, {wpm:5.1f} wpm (say -r {rate}, pause {pause} ms)")
            cursor += dur

        speech = np.concatenate(pieces)
        n_total = int(TOTAL_DURATION * SR)
        if len(speech) > n_total:
            print(f"WARNING: speech runs {len(speech) / SR:.1f}s, longer than {TOTAL_DURATION:.0f}s",
                  file=sys.stderr)
            n_total = len(speech)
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
        render_frames(tiers_out, frames)
        subprocess.run([
            "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
            "-framerate", "1", "-i", str(frames / "f%04d.png"),
            "-i", str(audio_wav),
            "-map", "0:v", "-map", "1:a",
            "-c:v", "libx264", "-r", "25", "-pix_fmt", "yuv420p", "-tune", "stillimage", "-crf", "28",
            "-c:a", "aac", "-b:a", "160k", "-ar", str(SR), "-ac", "2",
            "-metadata:s:a:0", "language=eng",
            "-t", f"{n_total / SR:.3f}",
            str(out),
        ], check=True)

    truth = {
        "voice": VOICE, "duration_s": round(n_total / SR, 3), "sample_rate": SR,
        "lead_in_s": LEAD_IN, "tier_gap_s": TIER_GAP, "tiers": tiers_out,
    }
    truth_path.write_text(json.dumps(truth, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out} ({n_total / SR:.1f}s) and {truth_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

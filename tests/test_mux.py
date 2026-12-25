#!/usr/bin/env python3
"""Regression test: the translated track must be the primary audio track.

step_mux used to append the translated track as the LAST audio stream and
rely on the Matroska default flag alone. Players that pick the first audio
stream and ignore FlagDefault then played the original. The translated track
must now be the first audio stream AND the sole default.

Synthetic inputs are generated with ffmpeg (no models); the output is
probed with ffprobe. Skips cleanly when ffmpeg/ffprobe are unavailable.

Run: .venv/bin/python tests/test_mux.py
Exit code is 0 only if every check passed.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vtlib.mux import step_mux  # noqa: E402

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok  ' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def _make_input(tmp: Path, name: str, n_audio: int) -> Path:
    """Video + n_audio sine tracks; the first audio track starts as default."""
    path = tmp / name
    inputs: list[str] = []
    for freq in (440, 880, 660)[:n_audio]:
        inputs += ["-f", "lavfi", "-i", f"sine=frequency={freq}:duration=2"]
    cmd = ["ffmpeg", "-y", "-v", "error",
           "-f", "lavfi", "-i", "testsrc=duration=2:size=320x240:rate=10",
           *inputs, "-map", "0:v"]
    for i in range(n_audio):
        cmd += ["-map", f"{i + 1}:a"]
    cmd += ["-c:v", "libx264", "-c:a", "aac", str(path)]
    _run(cmd)
    return path


def _probe(path: Path) -> list[dict]:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
                         check=True, capture_output=True, text=True).stdout
    return json.loads(out)["streams"]


def _check_primary(out: Path, n_original: int, has_subtitle: bool) -> None:
    streams = _probe(out)
    audio = [s for s in streams if s["codec_type"] == "audio"]
    check(f"output has {n_original + 1} audio track(s)", len(audio) == n_original + 1,
          repr([(s["index"], s.get("tags", {})) for s in audio]))
    if len(audio) != n_original + 1:
        return
    first = audio[0]
    check("translated track is the first audio stream",
          first.get("tags", {}).get("language") == "rus", repr(first.get("tags")))
    check("translated track is default",
          first.get("disposition", {}).get("default") == 1, repr(first.get("disposition")))
    check("original tracks are non-default, in order",
          all(s.get("disposition", {}).get("default") == 0
              and s.get("tags", {}).get("language") == "eng" for s in audio[1:]),
          repr([(s.get("tags"), s.get("disposition")) for s in audio[1:]]))
    if has_subtitle:
        subs = [s for s in streams if s["codec_type"] == "subtitle"]
        check("subtitle track embedded with target language",
              len(subs) == 1 and subs[0].get("tags", {}).get("language") == "rus",
              repr(subs))


def main() -> int:
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        print("ffmpeg/ffprobe not found: skipping")
        return 0
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        _run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
              "-i", "sine=frequency=220:duration=2", "-c:a", "pcm_s16le",
              str(tmp / "translated.wav")])
        (tmp / "subs.srt").write_text(
            "1\n00:00:00,000 --> 00:00:02,000\nHello\n", encoding="utf-8")

        print("two original audio tracks, with subtitles:")
        step_mux(_make_input(tmp, "in2.mkv", 2), tmp / "translated.wav",
                 tmp / "out2.mkv", tmp, "English", "Russian", False, tmp / "subs.srt")
        _check_primary(tmp / "out2.mkv", 2, True)

        print("one original audio track, no subtitles:")
        step_mux(_make_input(tmp, "in1.mkv", 1), tmp / "translated.wav",
                 tmp / "out1.mkv", tmp, "English", "Russian", False)
        _check_primary(tmp / "out1.mkv", 1, False)

    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {', '.join(FAILURES)}")
        return 1
    print("All mux checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

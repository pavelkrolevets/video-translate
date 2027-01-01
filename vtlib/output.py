"""Output module."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from .config import SUBTITLE_LINE_MAX_CHARS, SUBTITLE_LINES_PER_CUE
from .util import log
from .text import _format_srt_time
from .units import subtitle_cues, wrap_cue_lines


def _write_text_atomic(path: Path, text: str) -> None:
    """Write via a unique sibling tmp file + rename (a kill mid-write never
    leaves a truncated durable sidecar), creating the parent dir first."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp",
                                    dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def step_write_timestamps(asr_result, output_path: Path, verbose: bool,
                          speaker_segments: list[tuple[float, float, str]] | None = None,
                          repaired_runs: int = 0,
                          sidecar_dir: Path | None = None) -> Path | None:
    """Write word/segment-level timestamps next to the output (sidecar JSON).

    Args:
        asr_result: ASR result with word-level timestamps
        output_path: Path where the output video will be written (used to derive sidecar name)
        verbose: Print progress messages
        speaker_segments: Optional list of (start, end, speaker) tuples from diarization

    Returns the sidecar path, or None if there is nothing to write.
    """
    items = asr_result.time_stamps.items if asr_result.time_stamps is not None else []
    if not items:
        log("No timestamps to write.", verbose)
        return None
    # Alignment coverage: how much of the transcript the aligner actually timed.
    # Character-based (script-agnostic: whitespace word splits undercount CJK);
    # residual zero-length items are the ones timing repair could not spread.
    transcript_chars = len("".join(asr_result.text.split()))
    aligned_chars = sum(len("".join(str(it.text).split())) for it in items)
    payload = {
        "language": asr_result.language,
        "text": asr_result.text,
        "asr_coverage": {
            "aligned_tokens": len(items),
            "transcript_chars": transcript_chars,
            "aligned_chars": aligned_chars,
            "coverage": round(aligned_chars / transcript_chars, 4) if transcript_chars else 0.0,
            "repaired_zero_length_runs": repaired_runs,
            "zero_length_items": sum(1 for it in items if it.end_time - it.start_time < 0.02),
        },
        "items": [
            {"text": it.text, "start_time": it.start_time, "end_time": it.end_time}
            for it in items
        ],
    }
    # Add speaker segments if available
    if speaker_segments:
        payload["speakers"] = {
            "segments": [
                {"start_time": start, "end_time": end, "speaker": speaker}
                for start, end, speaker in speaker_segments
            ]
        }
    sidecar = (Path(sidecar_dir) if sidecar_dir else output_path.parent) / (output_path.stem + ".timestamps.json")
    _write_text_atomic(sidecar, json.dumps(payload, ensure_ascii=False, indent=2))
    log(f"Wrote timestamps: {sidecar} ({len(items)} items)", verbose)
    return sidecar

def step_write_translated(translated: list[str], chunk_ranges: list[tuple[float, float]],
                          output_path: Path, language: str, verbose: bool,
                          extra: list[dict] | None = None,
                          sidecar_dir: Path | None = None) -> Path | None:
    """Write translated text with per-chunk timing next to the output (sidecar JSON).

    `extra`, when given, is merged into each chunk's entry (e.g. the source text and
    where the dub was placed). Returns the sidecar path, or None if there is nothing
    to write.
    """
    entries = []
    for i, text in enumerate(translated):
        if not text.strip():
            continue
        start, end = chunk_ranges[i] if i < len(chunk_ranges) else (0.0, 0.0)
        # `id` is the unit's position in the kept order - the same index the dubcache
        # manifest uses - so an edited sidecar entry can be mapped back to its cached
        # audio by update mode. Empty units are skipped, so ids may be non-contiguous.
        entry = {"id": i, "text": text, "start_time": start, "end_time": end}
        if extra and i < len(extra) and extra[i]:
            entry.update(extra[i])
        entries.append(entry)
    if not entries:
        log("No translated text to write.", verbose)
        return None
    payload = {
        "language": language,
        "text": " ".join(t for t in translated if t.strip()),
        "items": entries,
    }
    sidecar = (Path(sidecar_dir) if sidecar_dir else output_path.parent) / (output_path.stem + ".translated.json")
    _write_text_atomic(sidecar, json.dumps(payload, ensure_ascii=False, indent=2))
    log(f"Wrote translated text: {sidecar} ({len(entries)} chunks)", verbose)
    return sidecar

def step_write_subtitles(translated: list[str], chunk_ranges: list[tuple[float, float]],
                         output_path: Path, language: str, verbose: bool,
                         sidecar_dir: Path | None = None) -> Path | None:
    """Write an SRT file with timing ranges next to the output.

    Each cue's text is word-wrapped into lines of at most SUBTITLE_LINE_MAX_CHARS
    (cues of up to 2 x SUBTITLE_LINE_MAX_CHARS characters fit SUBTITLE_LINES_PER_CUE
    lines; see step_write_unit_subtitles for splitting long units into such cues).

    Returns the subtitle path, or None if there are no entries.
    """
    has_content = any(t.strip() for t in translated)
    if not has_content:
        log("No subtitle entries to write.", verbose)
        return None

    srt_lines: list[str] = []
    cue_number = 0

    for (text, (start, end)) in zip(translated, chunk_ranges):
        if not text.strip():
            continue

        cue_number += 1
        srt_lines.append(f"{cue_number}")
        srt_lines.append(f"{_format_srt_time(start)} --> {_format_srt_time(end)}")
        srt_lines.extend(wrap_cue_lines(" ".join(text.split()), SUBTITLE_LINE_MAX_CHARS))
        srt_lines.append("")

    if not srt_lines:
        log("No subtitle text to write.", verbose)
        return None

    subtitle_path = ((Path(sidecar_dir) if sidecar_dir else output_path.parent)
                     / (output_path.stem + ".srt"))
    _write_text_atomic(subtitle_path, "\n".join(srt_lines))
    log(f"Wrote subtitles: {subtitle_path} ({cue_number} entries)", verbose)
    return subtitle_path


def step_write_unit_subtitles(translated: list[str], spans: list[tuple[float, float]],
                              output_path: Path, language: str, verbose: bool,
                              phrase_timings: list | None = None,
                              sidecar_dir: Path | None = None) -> Path | None:
    """Write subtitles for dubbing units: each unit's translation split into readable cues.

    A unit (a whole sentence) is split into cues of at most two lines, cutting at
    sentence/clause punctuation where possible, and the cues share the unit's span
    (where its dub plays) in proportion to their length.

    `phrase_timings[k]`, when given, holds the measured (text, start_s, end_s) spans
    of unit k's phrases relative to the unit start (as recorded by phrase-level
    synthesis). Those real boundaries are used as cue boundaries instead of
    proportional estimates; phrases too long for one cue are split within their
    own span. Units without recorded phrase spans fall back to proportional cues.
    """
    max_cue_chars = SUBTITLE_LINE_MAX_CHARS * SUBTITLE_LINES_PER_CUE
    cues: list[tuple[str, float, float]] = []
    for k, (text, (start, end)) in enumerate(zip(translated, spans)):
        if not text.strip():
            continue
        ph = phrase_timings[k] if phrase_timings and k < len(phrase_timings) else None
        if ph:
            # Only trust recorded spans when they describe exactly this text: a unit
            # re-synthesized later (e.g. by the track QA loop) keeps spans from an
            # earlier rendition, and showing those would put stale words on screen.
            joined = " ".join(" ".join(pt.split()) for pt, _, _ in ph if pt.strip())
            if joined == " ".join(text.split()):
                # Phrase spans are recorded on the natural (unstretched) synthesis
                # timebase; scale them onto the unit's placed span so a stretched
                # unit does not show cues longer than the dub that plays them
                # (the last phrase then ends exactly at the unit's dub_end).
                span = end - start
                natural = max((pe for _, _, pe in ph if pe > 0), default=0.0)
                scale = span / natural if span > 0 and natural > 0 else 1.0
                placed = False
                for ptext, ps, pe in ph:
                    ptext = " ".join(ptext.split())
                    if not ptext or pe <= ps:
                        continue
                    cs, ce = start + ps * scale, start + pe * scale
                    if len(ptext) <= max_cue_chars:
                        cues.append((ptext, cs, ce))
                    else:
                        cues.extend(subtitle_cues(ptext, cs, ce, max_cue_chars))
                    placed = True
                if placed:
                    continue
        cues.extend(subtitle_cues(text, start, end, max_cue_chars))
    return step_write_subtitles([c[0] for c in cues], [(c[1], c[2]) for c in cues],
                                output_path, language, verbose, sidecar_dir=sidecar_dir)


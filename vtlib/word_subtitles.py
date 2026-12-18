"""Word-level subtitle generation.

Provides word-by-word subtitle synchronization where each word appears
exactly when it's spoken, similar to karaoke-style subtitles.
"""

from __future__ import annotations

from pathlib import Path
from .config import SUBTITLE_LINE_MAX_CHARS, SUBTITLE_LINES_PER_CUE
from .util import log


def step_write_word_subtitles(word_timings: list[tuple[str, float, float]],
                             output_path: Path, language: str, verbose: bool) -> Path | None:
    """Write word-by-word subtitles in multiple formats.
    
    Args:
        word_timings: List of (word, start, end) tuples from ASR
        output_path: Path where the output video will be written
        language: Language code for subtitles
        verbose: Print progress messages
    
    Returns:
        Path to the generated subtitle file, or None if there are no entries
    """
    if not word_timings:
        log("No word timings to write.", verbose)
        return None
    
    # Generate multiple subtitle formats for maximum compatibility
    formats = {
        'srt': _write_srt_subtitles,
        'vtt': _write_vtt_subtitles,
        'ass': _write_ass_subtitles,
        'json': _write_json_subtitles,
    }
    
    # Write subtitle files
    subtitle_files = {}
    temp_dir = output_path.parent / f"{output_path.stem}_subtitles"
    temp_dir.mkdir(exist_ok=True)
    
    for fmt, writer in formats.items():
        filepath = temp_dir / f"translated.{fmt}"
        writer(word_timings, filepath, language)
        subtitle_files[fmt] = filepath
        log(f"Wrote {fmt.upper()}: {filepath.name}", verbose)
    
    return subtitle_files['srt'] if 'srt' in subtitle_files else None


def _write_srt_subtitles(word_timings: list[tuple[str, float, float]],
                        filepath: Path, lang: str) -> None:
    """Write subtitles in SubRip (SRT) format."""
    lines = []
    
    for i, (word, start, end) in enumerate(word_timings, start=1):
        # Clean word text
        word = word.strip()
        if not word:
            continue
        
        start_ts = _format_srt_time(start)
        end_ts = _format_srt_time(end)
        
        lines.append(f"{i}")
        lines.append(f"{start_ts} --> {end_ts}")
        lines.append(word)
        lines.append("")
    
    filepath.write_text("\n".join(lines), encoding="utf-8")


def _write_vtt_subtitles(word_timings: list[tuple[str, float, float]],
                        filepath: Path, lang: str) -> None:
    """Write subtitles in WebVTT format."""
    lines = ["WEBVTT", ""]
    
    for word, start, end in word_timings:
        word = word.strip()
        if not word:
            continue
        
        start_ts = _format_vtt_time(start)
        end_ts = _format_vtt_time(end)
        
        lines.append(f"{start_ts} --> {end_ts}")
        lines.append(word)
        lines.append("")
    
    filepath.write_text("\n".join(lines), encoding="utf-8")


def _write_ass_subtitles(word_timings: list[tuple[str, float, float]],
                       filepath: Path, lang: str) -> None:
    """Write subtitles in Advanced SubStation Alpha (ASS) format with karaoke effects."""
    
    # Create ASS file with proper karaoke timing
    header = """[Script Info]
Title: Translated Subtitles
ScriptType: v4.00+
Collisions: Normal
PlayResX: 1920
PlayResY: 1080
Timer: 100.0000

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,48,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,10,10,10,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    
    lines = [header]
    
    for word, start, end in word_timings:
        word = word.strip()
        if not word:
            continue
        
        start_ass = _format_ass_time(start)
        end_ass = _format_ass_time(end)
        
        # Create karaoke timing effect
        # \k (karaoke mode) - \k40 means 40ms per character
        # \kf (karaoke fixed) - same but fixed timing
        duration = end - start
        word_length = len(word)
        
        # Generate karaoke timing (typical karaoke is ~10-15 chars per second)
        # We'll use progressive reveal
        karaoke_term = f"{{\\k{int(duration * 100 / word_length) if word_length > 0 else 50}}}"
        
        # Create text with karaoke timing
        styled_text = f"{karaoke_term}{word}"
        
        lines.append(f"Dialogue: 0,{start_ass},{end_ass},Default,,0,0,0,,{styled_text}")
    
    filepath.write_text("\n".join(lines), encoding="utf-8")


def _write_json_subtitles(word_timings: list[tuple[str, float, float]],
                        filepath: Path, lang: str) -> None:
    """Write subtitles in JSON format."""
    import json
    
    data = {
        "language": lang,
        "words": [
            {"text": word, "start": start, "end": end}
            for word, start, end in word_timings
        ],
        "timing": {
            "total_words": len(word_timings),
            "total_duration": sum(end - start for _, start, end in word_timings),
            "average_word_duration": sum(end - start for _, start, end in word_timings) / len(word_timings) if word_timings else 0
        }
    }
    
    filepath.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _format_srt_time(seconds: float) -> str:
    """Format seconds as SRT timestamp (HH:MM:SS,mmm)."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _format_vtt_time(seconds: float) -> str:
    """Format seconds as WebVTT timestamp (HH:MM:SS.mmm)."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def _format_ass_time(seconds: float) -> str:
    """Format seconds as ASS timestamp (H:MM:SS.cc)."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    cs = int((seconds - int(seconds)) * 100)  # centiseconds
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _generate_karaoke_effects(text: str, start: float, duration: float) -> str:
    """Generate karaoke timing effects for a word."""
    # Simple karaoke effect: word appears and stays
    return f"{{\\k40}}{text}{{\\k0}}"


def format_word_timestamp(seconds: float, use_colon: bool = True) -> str:
    """Format seconds as timestamp string."""
    if use_colon:
        return _format_srt_time(seconds)
    else:
        return _format_vtt_time(seconds)
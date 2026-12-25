"""Mux module."""

from __future__ import annotations

import os
from pathlib import Path
from .config import DEFAULT_AAC_BITRATE
from .util import log, run_cmd
from .media import probe_audio_stream_count


# ISO 639-2 codes for the languages the pipeline produces / detects.
_LANGUAGE_ISO = {
    "english": "eng",
    "russian": "rus",
    "chinese": "zho",
    "german": "deu",
    "french": "fra",
    "italian": "ita",
    "japanese": "jpn",
    "korean": "kor",
    "portuguese": "por",
    "spanish": "spa",
    "dutch": "nld",
    "arabic": "ara",
    "hindi": "hin",
    "turkish": "tur",
    "indonesian": "ind",
    "malay": "msa",
    "vietnamese": "vie",
    "polish": "pol",
    "ukrainian": "ukr",
    "czech": "ces",
    "romanian": "ron",
    "hungarian": "hun",
    "swedish": "swe",
    "norwegian": "nor",
    "danish": "dan",
    "finnish": "fin",
    "greek": "ell",
    "catalan": "cat",
    "bulgarian": "bul",
    "croatian": "hrv",
    "serbian": "srp",
    "slovak": "slk",
    "slovenian": "slv",
    "lithuanian": "lit",
    "latvian": "lav",
    "estonian": "est",
    "albanian": "sqi",
    "macadonian": "mkd",
    "bosnian": "bos",
    "montenegrin": "cnr",
    "welsh": "cym",
    "irish": "gle",
    "icelandic": "isl",
    "maltese": "mlt",
    "belarusian": "bel",
    "kazakh": "kaz",
    "uzbek": "uzb",
    "azerbaijani": "aze",
    "armenian": "hye",
    "georgian": "kat",
    "mongolian": "mon",
    "nepali": "nep",
    "sinhala": "sin",
    "urdu": "urd",
    "pashto": "pus",
    "balochi": "bal",
    "tajik": "tgk",
    "kyrgyz": "kir",
    "turkmen": "tuk",
    "uyghur": "uig",
    "tibetan": "bod",
    "dzongkha": "dzo",
    "sindhi": "snd",
    "kashmiri": "kas",
    "luri": "lrc",
}


def _iso_639_3(language_name: str) -> str:
    """Map a language name (e.g. 'English') to an ISO 639-2 code, or the name itself."""
    if not language_name:
        return "und"
    # The ASR may return a merged string like "Chinese,English" — take the first.
    first = language_name.split(",")[0].strip().lower()
    return _LANGUAGE_ISO.get(first, first[:3] if len(first) >= 3 else "und")


def step_mux(input_path: Path, translated_wav: Path, output_path: Path, temp_dir: Path,
             original_language: str, translated_language: str, verbose: bool,
             subtitle_path: Path | None = None) -> None:
    """Mux the original video + all original audio + the translated audio track (and optionally subtitles).

    Inputs without a video stream (audio-only files such as wav/mp3) produce an
    audio-only output: the video map is optional.

    The translated track is added as the FIRST audio stream (AAC, tagged with its
    language) and marked as the sole default track. Every original audio track is
    kept as-is (stream copy) but marked non-default. Both matter: a default flag
    alone is not enough, since many players pick the first audio stream and
    ignore FlagDefault, which made the original track play despite the flag.
    Video streams are copied, not re-encoded.

    If subtitle_path is provided, the subtitle file is embedded as a soft subtitle track.

    The result is written to a temp file and then atomically moved to output_path,
    so the input file only changes when it IS the output (in-place mode) and never
    if the mux fails.
    """
    orig_iso = _iso_639_3(original_language)
    tgt_iso = _iso_639_3(translated_language)
    n_audio = probe_audio_stream_count(input_path)
    log(f"Muxing translated audio track into MKV ({n_audio} original audio track(s)) ...", verbose)
    if subtitle_path and subtitle_path.exists():
        log(f"  Embedding subtitle file: {subtitle_path.name}", verbose)
    temp_output = temp_dir / "_mux_output.mkv"
    cmd = [
        "ffmpeg", "-y",
        "-i", str(input_path),
        "-i", str(translated_wav),
    ]
    # Add subtitle input if provided
    has_subtitle = subtitle_path and subtitle_path.exists()
    if has_subtitle:
        cmd += ["-i", str(subtitle_path)]
    cmd += [
        "-c:v", "copy",
        # Optional map ('?'): audio-only inputs (wav/mp3/... uploaded via the UI)
        # have no video stream; without the '?' ffmpeg refuses to start.
        "-map", "0:v?",
    ]
    
    # Map translated audio track first (re-encode to AAC, marked as default):
    # the translated audio is the second input (index 1). It must be output
    # audio stream 0, not just flagged default - players that pick the first
    # audio stream and ignore FlagDefault would otherwise play the original.
    cmd += [
        "-map", "1:a",
        "-c:a:0", "aac",
        "-b:a:0", DEFAULT_AAC_BITRATE,
        "-metadata:s:a:0", f"language={tgt_iso}",
        "-disposition:a:0", "default",
    ]

    # Map all original audio tracks (copy as-is, non-default, with language
    # tag); output audio indices are shifted by one for the translated track.
    for i in range(n_audio):
        out_idx = i + 1
        cmd += [
            "-map", "0:a:%d" % i,
            "-c:a:%d" % out_idx, "copy",
            "-metadata:s:a:%d" % out_idx, "language=%s" % orig_iso,
            "-disposition:a:%d" % out_idx, "-default",
        ]

    # Map subtitle stream if present
    if has_subtitle:
        cmd += [
            "-map", "2:0",  # subtitle stream from third input (index 2)
            "-c:s", "srt",
            "-metadata:s:s:0", f"language={tgt_iso}",
        ]

    cmd += [str(temp_output)]

    run_cmd(cmd, verbose)
    # Atomically move the muxed file into place (the input itself when in-place).
    output_path.parent.mkdir(parents=True, exist_ok=True)
    os.replace(temp_output, output_path)
    in_place = output_path.resolve() == input_path.resolve()
    log(f"Wrote output: {output_path} (original {orig_iso} + translated {tgt_iso}, translated = primary)", verbose)
    if in_place:
        log(f"  (input file replaced in place)", verbose)


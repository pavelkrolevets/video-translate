"""Dubbing units: sentence-level segments of the source speech.

The forced aligner returns words without punctuation, and its timings are sometimes
degenerate (runs of zero-length words stacked on one timestamp). Dubbing whole
sentences needs both fixed, so this module:

  1. restores the ASR text's punctuation onto the aligned words
     (restore_punctuation), by scanning the text character by character - which
     also works for scripts written without spaces;
  2. repairs zero-length runs by spreading them over the voiced part of the gap
     they sit in (repair_word_timings);
  3. groups the words into dubbing units: whole sentences, long ones split at a
     clause boundary or pause, tiny ones merged into a neighbour (build_dub_units);
  4. splits a translated unit back into subtitle-sized cues (subtitle_cues).
"""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass, field

import numpy as np

from .config import (
    UNIT_MIN_SECONDS, UNIT_MAX_SECONDS, UNIT_MIN_WORDS, UNIT_PAUSE_SPLIT_SECONDS,
    SUBTITLE_LINE_MAX_CHARS, SUBTITLE_LINES_PER_CUE,
)

SENTENCE_PUNCT = set(".!?。！？")
CLAUSE_PUNCT = set(",;:，、；：—–…")
# A period after these is not a sentence end ("Mr. Smith").
ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "prof", "st", "vs", "jr", "sr", "inc", "ltd", "approx",
                 "fig", "vol", "mt", "eg", "ie"}


@dataclass
class Word:
    """An aligned word with the punctuation that follows it in the ASR text."""
    text: str               # aligner token (letters/digits/apostrophes only)
    start: float
    end: float
    boundary: str = "none"  # "sentence" | "clause" | "none": punctuation after the word
    char_start: int = -1    # span of the word in the ASR text (incl. trailing punctuation)
    char_end: int = -1
    index: int = 0          # position in the aligner's item list


@dataclass
class DubUnit:
    """One dubbing unit: a sentence (or part of a long one) and its timing."""
    text: str               # source text with punctuation
    start: float            # first word start
    end: float              # last word end
    next_start: float       # start of the next unit (or the end of the media)
    first: int              # index of the first / last word in the aligner's item list
    last: int
    words: list[Word] = field(default_factory=list, repr=False)

    @property
    def window(self) -> float:
        return max(0.0, self.end - self.start)


def _kept(ch: str) -> bool:
    """Characters the forced aligner keeps in its tokens (letters, digits, apostrophe)."""
    return ch == "'" or unicodedata.category(ch)[0] in "LN"


def _is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (0x3040 <= cp <= 0x30FF or 0x3400 <= cp <= 0x9FFF or 0xAC00 <= cp <= 0xD7AF
            or 0xF900 <= cp <= 0xFAFF or 0x20000 <= cp <= 0x2FA1F)


def _match_token(low: str, pos: int, tok: str) -> tuple[int, int] | None:
    """Match `tok` in `low` from `pos`, skipping characters the aligner drops.

    Returns (start, end) of the match in `low`, or None. For scripts written with
    spaces the match must end at a word boundary (so "a" does not match "and").
    """
    i, n = pos, len(low)
    while i < n and not _kept(low[i]):
        i += 1
    if (i > 0 and _kept(low[i - 1]) and not _is_cjk(low[i - 1])
            and tok and not _is_cjk(tok[0])):
        return None         # would start mid-word ("nd" inside "and")
    start, j = i, 0
    while j < len(tok) and i < n:
        if not _kept(low[i]):
            if low[i].isspace():
                return None
            i += 1          # e.g. a hyphen inside "twenty-one"
            continue
        if low[i] != tok[j]:
            return None
        i += 1
        j += 1
    if j < len(tok):
        return None
    if not _is_cjk(tok[-1]) and i < n and _kept(low[i]) and not _is_cjk(low[i]):
        return None
    return start, i


def restore_punctuation(text: str, items) -> list[Word]:
    """Map the ASR text's punctuation onto the aligner's (punctuation-free) words.

    `items` are the aligner items (objects with .text/.start_time/.end_time, or
    (text, start, end) tuples). Each item is located in the text by a forward
    character scan that skips what the aligner drops; the punctuation between the
    item and the next aligned character marks a sentence or clause boundary.
    Unmatched items (rare: ASR/aligner token mismatches) get no boundary.
    """
    low = text.lower()
    words: list[Word] = []
    pos = 0
    for idx, it in enumerate(items):
        if isinstance(it, tuple):
            tok_text, start, end = it
        elif isinstance(it, dict):          # sidecar JSON items
            tok_text, start, end = it["text"], it["start_time"], it["end_time"]
        else:
            tok_text, start, end = it.text, it.start_time, it.end_time
        tok = (tok_text or "").strip().lower()
        w = Word(text=(tok_text or "").strip(), start=float(start), end=float(end), index=idx)
        if tok:
            span = None
            # Resync: if the token is not next in the text, look a little further ahead.
            for p in range(pos, min(len(low), pos + 60)):
                span = _match_token(low, p, tok)
                if span:
                    break
            if span:
                k = span[1]
                while k < len(low) and not _kept(low[k]):
                    k += 1
                tail = text[span[1]:k]
                punct = tail.strip()
                if any(c in "!?。！？" for c in punct) or ("." in punct and "..." not in punct):
                    w.boundary = "sentence"
                    if tok.replace("'", "") in ABBREVIATIONS and punct.startswith(".") and len(punct) == 1:
                        w.boundary = "none"
                elif any(c in CLAUSE_PUNCT for c in punct) or "..." in punct:
                    w.boundary = "clause"
                w.char_start = span[0]
                w.char_end = span[1] + len(tail) - len(tail.lstrip()) + len(punct) if punct else span[1]
                pos = span[1]
        words.append(w)
    return words


def _voiced_span(audio: np.ndarray, sr: int, a: float, b: float) -> tuple[float, float] | None:
    """First/last voiced 20 ms frame inside [a, b] of `audio` (None if silent)."""
    i0, i1 = max(0, int(a * sr)), min(len(audio), int(b * sr))
    hop = max(1, int(0.02 * sr))
    if i1 - i0 < hop:
        return None
    seg = audio[i0:i1]
    m = len(seg) // hop * hop
    rms = np.sqrt((seg[:m].reshape(-1, hop).astype(np.float64) ** 2).mean(axis=1))
    loud = float(np.percentile(np.sqrt((audio[: len(audio) // hop * hop].reshape(-1, hop).astype(np.float64) ** 2)
                                       .mean(axis=1)), 90)) if len(audio) >= hop else 0.0
    voiced = np.flatnonzero(rms > max(10 ** (-45 / 20), 0.1 * loud))
    if voiced.size == 0:
        return None
    return a + voiced[0] * hop / sr, a + (voiced[-1] + 1) * hop / sr


def repair_word_timings(words: list[Word], audio: np.ndarray | None = None, sr: int = 16000,
                        min_dur: float = 0.02) -> tuple[list[Word], int]:
    """Spread runs of zero-length words over the gap they sit in.

    The aligner sometimes stacks several words on one timestamp with no duration,
    leaving a fake silent gap before them (speech in the audio, no words in the
    timing). Each run of such words is spread, proportionally to word length, over
    the voiced part of [previous word end, next word start] - using `audio` (the
    voice track) when given - so units and slot capacities see the real speaking time.
    A single short word squeezed between close neighbours is left alone.
    Returns (repaired words, number of runs repaired).
    """
    out = [Word(**vars(w)) for w in words]
    n = len(out)
    repaired = 0
    i = 0
    while i < n:
        if out[i].end - out[i].start >= min_dur:
            i += 1
            continue
        j = i
        while j + 1 < n and out[j + 1].end - out[j + 1].start < min_dur:
            j += 1
        prev_end = out[i - 1].end if i > 0 else max(0.0, out[i].start - 0.5)
        next_start = out[j + 1].start if j + 1 < n else out[j].end + 0.5
        if j == i and next_start - prev_end < 0.35:
            i = j + 1
            continue
        a, b = prev_end, max(prev_end, next_start)
        if audio is not None and b - a > 0.05:
            span = _voiced_span(audio, sr, a, b)
            if span and span[1] - span[0] > 0.05:
                a, b = span
        if b - a > 0.02:
            lens = [max(1, len(out[k].text)) for k in range(i, j + 1)]
            total = float(sum(lens))
            t = a
            for k, ln in zip(range(i, j + 1), lens):
                d = (b - a) * ln / total
                out[k].start, out[k].end = t, t + d
                t += d
            repaired += 1
        i = j + 1
    return out, repaired


def _split_long(group: list[Word], max_s: float) -> list[list[Word]]:
    """Split a word group longer than max_s at the best clause boundary / pause."""
    dur = group[-1].end - group[0].start
    if dur <= max_s or len(group) < 4:
        return [group]
    best_k, best_score = None, -1e9
    for k in range(2, len(group) - 1):          # split after group[k-1]; keep >= 2 words per side
        gap = group[k].start - group[k - 1].end
        t = group[k - 1].end - group[0].start
        score = (2.0 if group[k - 1].boundary == "clause" else 0.0) + 2.0 * min(gap, 1.0) \
            - abs(t - dur / 2) / dur
        if score > best_score:
            best_k, best_score = k, score
    if best_k is None:
        return [group]
    return _split_long(group[:best_k], max_s) + _split_long(group[best_k:], max_s)


def _unit_text(text: str, ws: list[Word]) -> str:
    if ws[0].char_start >= 0 and ws[-1].char_end >= 0:
        return " ".join(text[ws[0].char_start: ws[-1].char_end].split())
    sep = "" if ws and ws[0].text and _is_cjk(ws[0].text[0]) else " "
    return sep.join(w.text for w in ws)


def build_dub_units(words: list[Word], text: str, media_end: float,
                    min_s: float = UNIT_MIN_SECONDS, max_s: float = UNIT_MAX_SECONDS,
                    min_words: int = UNIT_MIN_WORDS,
                    pause_split_s: float = UNIT_PAUSE_SPLIT_SECONDS) -> list[DubUnit]:
    """Group aligned words into sentence-level dubbing units.

    Breaks at sentence ends and at long pauses; splits sentences longer than
    `max_s` at the best clause boundary or pause; merges units shorter than
    `min_s` (or with fewer than `min_words` words) into the neighbour across the
    smaller gap, as long as the result stays within `max_s`.
    """
    words = [w for w in words if w.text]
    if not words:
        return []
    groups: list[list[Word]] = [[]]
    for i, w in enumerate(words):
        groups[-1].append(w)
        nxt_gap = words[i + 1].start - w.end if i + 1 < len(words) else 0.0
        if w.boundary == "sentence" or nxt_gap >= pause_split_s:
            groups.append([])
    groups = [g for g in groups if g]
    groups = [part for g in groups for part in _split_long(g, max_s)]

    def dur(g):
        return g[-1].end - g[0].start

    def small(g):
        return dur(g) < min_s or len(g) < min_words

    changed = True
    while changed and len(groups) > 1:
        changed = False
        for i, g in enumerate(groups):
            if not small(g):
                continue
            cands = []
            if i > 0:
                cands.append((g[0].start - groups[i - 1][-1].end, i - 1))
            if i + 1 < len(groups):
                cands.append((groups[i + 1][0].start - g[-1].end, i + 1))
            for gap, j in sorted(cands):
                a, b = (groups[j], g) if j < i else (g, groups[j])
                if b[-1].end - a[0].start <= max_s or gap < 0.3:
                    lo = min(i, j)
                    groups[lo:lo + 2] = [a + b]
                    changed = True
                    break
            if changed:
                break

    units: list[DubUnit] = []
    for k, g in enumerate(groups):
        nxt = groups[k + 1][0].start if k + 1 < len(groups) else max(media_end, g[-1].end)
        units.append(DubUnit(text=_unit_text(text, g), start=g[0].start, end=g[-1].end,
                             next_start=nxt, first=g[0].index, last=g[-1].index, words=g))
    return units


def _split_cue_text(text: str, max_chars: int, line_chars: int = SUBTITLE_LINE_MAX_CHARS,
                    max_lines: int = SUBTITLE_LINES_PER_CUE) -> list[str]:
    """Split text into cues that each wrap into <= max_lines lines of <= line_chars.

    Cuts at spaces, preferring sentence then clause punctuation, near equal lengths
    (max_chars ~ line_chars * max_lines sets how many cues to aim for).
    """
    def fits(piece: str) -> bool:
        return len(wrap_cue_lines(piece, line_chars)) <= max_lines

    if fits(text):
        return [text]
    n = max(2, math.ceil(len(text) / max_chars))
    target = len(text) / n                      # length of the first piece
    earliest = len(text) - (n - 1) * max_chars - 1   # the rest should fit in n-1 pieces
    best, best_score = None, -1e9
    for i in range(max(1, earliest), min(len(text), max_chars + 1)):
        if text[i] != " " or not fits(text[:i]):
            continue
        prev = text[i - 1]
        score = (3.0 if prev in SENTENCE_PUNCT else 1.5 if prev in CLAUSE_PUNCT else 0.0) \
            - abs(i - target) / max_chars * 4
        if score > best_score:
            best, best_score = i, score
    if best is None:                            # nothing wraps well: cut at the last space that fits
        spaces = [i for i in range(1, min(len(text), max_chars + 1)) if text[i] == " "]
        best = spaces[-1] if spaces else None
    if best is None:                            # no space at all: hard cut
        return [text[:max_chars]] + _split_cue_text(text[max_chars:].strip(), max_chars,
                                                    line_chars, max_lines)
    return [text[:best].strip()] + _split_cue_text(text[best + 1:].strip(), max_chars,
                                                   line_chars, max_lines)


def wrap_cue_lines(text: str, line_chars: int = SUBTITLE_LINE_MAX_CHARS) -> list[str]:
    """Greedy word wrap of a cue into lines of <= line_chars (one word may exceed it)."""
    lines: list[str] = []
    cur = ""
    for w in text.split():
        if cur and len(cur) + 1 + len(w) > line_chars:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}" if cur else w
    if cur:
        lines.append(cur)
    return lines


def subtitle_cues(text: str, start: float, end: float,
                  max_chars: int = SUBTITLE_LINE_MAX_CHARS * SUBTITLE_LINES_PER_CUE
                  ) -> list[tuple[str, float, float]]:
    """Split a (translated) unit into subtitle cues of at most `max_chars`.

    Cuts prefer sentence ends, then clause punctuation, then spaces, aiming for
    equal-length cues; each cue gets a share of [start, end] proportional to its
    length.
    """
    text = " ".join(text.split())
    if not text:
        return []
    if end <= start:
        return [(text, start, end)]
    pieces = _split_cue_text(text, max_chars)
    total = float(sum(len(p) for p in pieces)) or 1.0
    out, t = [], start
    for p in pieces:
        d = (end - start) * len(p) / total
        out.append((p, t, t + d))
        t += d
    return out

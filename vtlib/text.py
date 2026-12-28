"""Text module."""

from __future__ import annotations

import re
from .config import LANG_CHARS_PER_SECOND, FALLBACK_CHARS_PER_SECOND, BUDGET_SAFETY_FACTOR


def word_spans(text: str) -> list[tuple[str, int, int]]:
    """Extract word-level spans: (word, start_char, end_char)."""
    spans = []
    for m in re.finditer(r"[\w'’-]+", text):
        spans.append((m.group(0), m.start(), m.end()))
    return spans

def chunk_char_ranges(text: str, chunks: list[str]) -> list[tuple[int, int]]:
    """Find each chunk's (start_char, length) within the source text.

    Searches forward from the previous chunk's end so repeated sentences are
    matched in order. Falls back to the first occurrence if not found.
    """
    ranges: list[tuple[int, int]] = []
    pos = 0
    for chunk in chunks:
        offset = text.find(chunk, pos)
        if offset == -1:
            offset = text.find(chunk)
        if offset == -1:
            offset = pos
        ranges.append((offset, len(chunk)))
        pos = offset + len(chunk)
    return ranges

def chunk_time_ranges(text: str, word_timings: list[tuple[str, float, float]],
                      chunks: list[str]) -> list[tuple[float, float]]:
    """Map each chunk to its source (start_time, end_time) using word-level timestamps.

    `word_timings` is a list of (word, start, end) tuples.
    Falls back to uniform distribution of the speech span if the word/item counts mismatch.
    """
    spans = word_spans(text)
    ranges = chunk_char_ranges(text, chunks)
    n = len(word_timings)
    if len(spans) == n:
        # 1:1 correspondence between text words and aligned items.
        out: list[tuple[float, float]] = []
        for (start, length) in ranges:
            first = None
            last = None
            for i, (_w, ws, we) in enumerate(spans):
                if ws >= start and ws < start + length:
                    if first is None:
                        first = i
                    last = i
            if first is None:
                # No word matched this chunk; fall back to speech start.
                out.append((word_timings[0][1] if n else 0.0,
                            word_timings[-1][2] if n else 0.0))
                continue
            out.append((word_timings[first][1], word_timings[last][2]))
        return out

    # Fallback: uniform distribution across the speech span.
    if not word_timings:
        return [(0.0, 0.0) for _ in chunks]
    total = word_timings[-1][2] - word_timings[0][1]
    # Distribute the speech span evenly by chunk length.
    lengths = [len(c) for c in chunks]
    total_len = sum(lengths) or 1
    out = []
    pos = word_timings[0][1]
    for i, c in enumerate(chunks):
        frac = lengths[i] / total_len
        dur = total * frac
        out.append((pos, pos + dur))
        pos += dur
    return out

def split_text_for_subtitles(text: str, word_timings: list[tuple[str, float, float]],
                              max_chars: int) -> list[tuple[str, float, float]]:
    """Split text into subtitle-sized cues, each bound to its source time range.

    Unlike `split_text` (which targets the dubbing chunk size), this groups words
    into short, readable cues: it breaks at sentence punctuation and at pauses of
    300ms or more between words, and hard-caps each cue at `max_chars` so it fits
    the configured line count. Each cue's (start, end) come straight from the
    ASR word timings, so subtitle timing follows the spoken audio by construction.

    Returns a list of (cue_text, start, end) tuples.
    """
    if not word_timings:
        # No timing information: fall back to a single cue over the whole text.
        stripped = " ".join(text.split())
        return [(stripped, 0.0, 0.0)] if stripped else []

    cues: list[tuple[str, float, float]] = []
    cur_words: list[str] = []
    cur_start: float | None = None
    cur_end: float = 0.0

    def _flush() -> None:
        nonlocal cur_words, cur_start, cur_end
        if cur_words:
            cues.append((" ".join(cur_words), cur_start if cur_start is not None else 0.0, cur_end))
        cur_words = []
        cur_start = None
        cur_end = 0.0

    for i, (word, start, end) in enumerate(word_timings):
        word = word.strip()
        if not word:
            continue
        
        # Check if adding this word would exceed the character limit or duration.
        # If so, flush the current cue and start a new one with this word.
        prospective = " ".join(cur_words + [word]) if cur_words else word
        prospective_duration = (end - cur_start) if cur_words else 0.0
        
        if (len(prospective) > max_chars and cur_words) or (prospective_duration > 7.0 and cur_words):
            _flush()
            # Start a new cue with this word
            cur_words = [word]
            cur_start = start
            cur_end = end
        else:
            # Add the word to the current cue
            if not cur_words:
                cur_start = start
            cur_words.append(word)
            cur_end = end
        
        candidate = " ".join(cur_words)
        
        # Prefer breaking at a sentence boundary or a real pause between words.
        if i < len(word_timings) - 1:
            next_start = word_timings[i + 1][1]
            gap = next_start - end
            if gap >= 0.3:  # a pause of 300ms+ is a natural cue boundary
                _flush()
                continue
        
        # Break at sentence-ending punctuation.
        if re.search(r'[.!?。！？]$', candidate):
            _flush()
            continue

    _flush()

    # Merge cues that are too short (< 1s) into the previous cue when possible,
    # so we don't get a flicker of a single-word cue.
    merged: list[tuple[str, float, float]] = []
    for cue_text, start, end in cues:
        # Only merge if the combined text fits within the character limit
        if (merged and (end - start) < 1.0 and 
            len(merged[-1][0]) + 1 + len(cue_text) <= max_chars):
            prev_text, prev_start, _ = merged[-1]
            merged[-1] = (f"{prev_text} {cue_text}", prev_start, end)
        else:
            merged.append((cue_text, start, end))

    # Enforce a minimum 100ms gap between consecutive cues.
    result: list[tuple[str, float, float]] = []
    for cue_text, start, end in merged:
        if result and start < result[-1][2] + 0.1:
            start = result[-1][2] + 0.1
        if end <= start:
            end = start + 0.5
        result.append((cue_text, start, end))

    return result if result else [(" ".join(text.split()), 0.0, 0.0)]


def split_text(text: str, max_chars: int, word_timings: list[tuple[str, float, float]] | None = None) -> list[str]:
    """Split text into chunks of at most ~max_chars, preferring sentence boundaries and pauses.

    - Splits on sentence-ending punctuation (. ! ? and CJK equivalents).
    - Accumulates whole sentences until the next one would overflow max_chars.
    - If a single sentence is longer than max_chars, it is hard-split on a word boundary.
    - If word_timings is provided, prefers to split at pauses >300ms between words.
    """
    text = text.strip()
    if not text:
        return []

    # If we have word timings, use pause-aware chunking
    if word_timings:
        return _split_text_pause_aware(text, max_chars, word_timings)

    # Fallback to sentence-based chunking
    # Find sentence boundaries.
    sentence_re = re.compile(r'(?<=[.!?。！？])\s+')
    sentences = [s.strip() for s in sentence_re.split(text) if s.strip()]

    chunks: list[str] = []
    cur = ""
    for sent in sentences:
        # If the sentence alone exceeds max_chars, flush current and hard-split it.
        if len(sent) > max_chars:
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.extend(_hard_split(sent, max_chars))
            continue
        candidate = (cur + " " + sent).strip() if cur else sent
        if len(candidate) <= max_chars:
            cur = candidate
        else:
            if cur:
                chunks.append(cur)
            cur = sent
    if cur:
        chunks.append(cur)
    return chunks

def _split_text_pause_aware(text: str, max_chars: int, word_timings: list[tuple[str, float, float]]) -> list[str]:
    """Split text into chunks preferring pauses between words as break points.

    Longer breaks between words are more likely to be natural chunk boundaries,
    so we prefer breaking at pauses >300ms between words.
    """
    if not word_timings:
        return [text] if text.strip() else []

    chunks: list[str] = []
    cur: list[str] = []

    for i, (word, start, dur) in enumerate(word_timings):
        candidate = (" ".join(cur) + " " + word).strip() if cur else word

        is_last_word = (i == len(word_timings) - 1)

        # Should we break at this word because of length?
        must_break = len(candidate) > max_chars

        # Look ahead 2 words to determine if this is a natural break point
        # (longer pause than the 2 following words)
        if not must_break and i < len(word_timings) - 1:
            next_start = word_timings[i + 1][1]
            gap = next_start - (start + dur)

            # Pause of 300ms or longer is a natural chunk boundary
            if gap >= 0.3:
                must_break = True

            # Unlikely to be a sentence boundary
            next_word = word_timings[i + 1][0]
            if not next_word or not next_word[0].isupper():
                # Lowercase next word: not a sentence boundary
                must_break = False

        # For last word, break with punctuation if we have good context
        if not must_break and is_last_word:
            # Check if the previous word has a sentence-ending punctuation
            if i > 0:
                prev_word = word_timings[i - 1][0]
                if prev_word.endswith(('.', '!', '?', '。', '！', '？')):
                    # Mark the previous word as end of sentence
                    # (we'll it as a separate chunk)
                    pass

        # Try to find a sentence boundary within the next 5 words
        if not must_break and i < len(word_timings) - 1:
            # Look ahead 5 words to find a sentence boundary
            look_ahead = " ".join(w[0] for w in word_timings[i:i+5])
            if re.search(r'[.!?。！？]\s*$', look_ahead):
                # Sentence ends within the next 5 words
                must_break = True

        # Determine if we should break or accumulate
        if must_break:
            if cur:
                chunks.append(" ".join(cur))
                cur = [word]
            else:
                cur = [word]
        else:
            # Don't start a new chunk with punctuation from the previous sentence
            if cur and not cur[-1].endswith(('.', '!', '?', '。', '！', '？')):
                cur.append(word)
            else:
                cur = [word]

    if cur:
        chunks.append(" ".join(cur))

    return chunks if chunks else [text]

def _hard_split(sentence: str, max_chars: int) -> list[str]:
    """Split an over-long sentence on word boundaries."""
    words = sentence.split()
    out: list[str] = []
    cur = ""
    for w in words:
        candidate = (cur + " " + w).strip() if cur else w
        if len(candidate) <= max_chars:
            cur = candidate
            continue
        if cur:
            out.append(cur)
            cur = w
        else:
            # A single word longer than max_chars: emit as-is.
            out.append(w)
            cur = ""
    if cur:
        out.append(cur)
    return out

def clean_translation(text: str) -> str:
    """Strip thinking blocks, wrapping quotes, markdown fences, and whitespace."""
    text = text.strip()
    # Remove chain-of-thought blocks emitted by thinking-mode models,
    # including blocks truncated by the token limit.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<think>.*", "", text, flags=re.DOTALL)
    # Remove markdown code fences.
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    # Remove timestamp tags and voice tags that models hallucinate into output.
    text = re.sub(r"\[\d{2}:\d{2}<\d{2}:\d{2}\]", "", text)
    text = re.sub(r"<v\s+[A-Z0-9\s]+>", "", text)
    text = text.strip()
    # Strip surrounding quotes (single, double, curly).
    text = re.sub(r'^["\'«»""'']+|["\'«»""'']+$', "", text).strip()
    return text

def _fix_repeated_words(text: str) -> str:
    """Collapse degenerate repetition runs in translation output.

    Small models can fall into repetition loops, emitting the same word three or
    more times in a row. Runs of 3+ are collapsed to a single word. Doubles are
    kept: legitimate speech uses them ("да, да", a name called twice).
    """
    words = text.split()
    if len(words) < 3:
        return text

    out: list[str] = []
    prev_key = None
    run = 0
    for word in words:
        key = word.lower().strip(".,!?;:«»\"'()[]")
        run = run + 1 if key and key == prev_key else 1
        prev_key = key
        if run <= 2:
            out.append(word)
    return " ".join(out)

def _words(text: str) -> set:
    """Split text into normalized words (lowercase, stripped of punctuation)."""
    return set(re.findall(r"[\w']+", text.lower()))

def _char_ngrams(text: str, n: int = 3) -> set:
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

def _text_similarity(a: str, b: str) -> float:
    """Combined similarity: 60% word overlap + 40% character n-gram Dice.

    Word overlap catches paraphrases and word-order swaps; the n-gram term
    catches affixial / morphology differences that word overlap misses.
    Kept for translation QA (back-translation overlap); speech QA uses the
    order-sensitive WER/CER metrics below instead.
    """
    return 0.6 * _jaccard(_words(a), _words(b)) + 0.4 * _dice_on_ngrams(a, b)


def _edit_distance(a: list, b: list) -> int:
    """Levenshtein distance between two token/character sequences."""
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def _word_tokens(text: str) -> list[str]:
    """Ordered, duplicate-preserving word tokens (lowercase, punctuation stripped)."""
    return re.findall(r"[\w']+", text.lower())


def _word_error_rate(reference: str, hypothesis: str) -> float:
    """Word error rate: (substitutions + deletions + insertions) / reference words.

    Order- and duplicate-sensitive, unlike the set-based _text_similarity. Returns
    0.0 when both are empty, 1.0 when the reference is empty but the hypothesis
    is not, and 1.0 when the hypothesis is empty but the reference is not.
    """
    ref, hyp = _word_tokens(reference), _word_tokens(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return _edit_distance(ref, hyp) / len(ref)


def _char_error_rate(reference: str, hypothesis: str) -> float:
    """Character error rate over punctuation-stripped, whitespace-collapsed text."""
    def _norm(text: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()
    ref, hyp = _norm(reference), _norm(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return _edit_distance(list(ref), list(hyp)) / len(ref)


def _qa_metrics(reference: str, hypothesis: str) -> dict:
    """ASR round-trip evidence for one unit: WER/CER (primary) + similarity."""
    return {"wer": round(_word_error_rate(reference, hypothesis), 4),
            "cer": round(_char_error_rate(reference, hypothesis), 4),
            "similarity": round(_text_similarity(reference, hypothesis), 4)}

def _chars_per_second(language: str) -> float:
    """Return the assumed maximum spoken rate (chars/sec) for a language name."""
    return LANG_CHARS_PER_SECOND.get(language.strip().lower(), FALLBACK_CHARS_PER_SECOND)

def _char_budget(duration_sec: float, language: str) -> int:
    """Character budget for a translation: dur * rate * safety factor, min 20."""
    if duration_sec <= 0:
        return 0
    return max(20, int(duration_sec * _chars_per_second(language) * BUDGET_SAFETY_FACTOR))

def _split_into_phrases(text: str, max_phrase_chars: int = 120) -> list[str]:
    """Split translated text into synthesis phrases, preferring natural breaks.
    
    Longer patches produce less natural prosody, so we break on natural language boundaries.
    """
    text = " ".join(text.split())
    if not text:
        return []
    
    if len(text) <= max_phrase_chars:
        return [text]
    
    sentences = re.split(r'(?<=[.!?。！？])\s+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    phrases: list[str] = []
    for sent in sentences:
        if len(sent) <= max_phrase_chars:
            phrases.append(sent)
        else:
            phrases.extend(_split_by_comma(sent, max_phrase_chars))
    
    return phrases

def _split_by_comma(text: str, max_chars: int) -> list[str]:
    """Split on commas, then semicolons, then colons."""
    parts = text.split(',')
    result: list[str] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        while len(part) > max_chars:
            mid = len(part) // 2
            # Cut at the last word boundary at or before mid, never mid-word.
            cut = part.rfind(" ", 0, mid + 1)
            if cut <= 0:
                cut = mid
            result.append(part[:cut].strip())
            part = part[cut:].strip()
        if part:
            result.append(part)
    return result if result else [text]

def _format_srt_time(seconds: float) -> str:
    """Format seconds as SRT timestamp (HH:MM:SS,mmm), rounded to the nearest millisecond."""
    total_ms = int(round(max(0.0, seconds) * 1000))
    h, rem = divmod(total_ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


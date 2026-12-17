"""Adaptive chunk sizing for dubbing.

Instead of using a fixed chunk size (e.g., 800 chars), this module calculates
the optimal chunk size dynamically based on:

1. Source language character density (chars/sec)
2. Target language character density (chars/sec)
3. Available time per source segment
4. Linguistic complexity (word length, sentence structure)
5. Speaking rate adaptation (faster → shorter chunks)

The goal is to maximize chunk size (fewer chunks = less context loss) while
ensuring the translated text can be spoken at the same speed as the source.
"""

from __future__ import annotations

from .config import LANG_CHARS_PER_SECOND, FALLBACK_CHARS_PER_SECOND


# ---------------------------------------------------------------------------
# Language complexity metrics
# ---------------------------------------------------------------------------

def get_lang_chars_per_second(lang: str) -> float:
    """Get average characters per second for a language (speech rate)."""
    lang_lower = lang.lower()
    # Map common language codes to language names
    lang_map = {
        "en": "english", "ru": "russian", "de": "german", "fr": "french",
        "es": "spanish", "it": "italian", "pt": "portuguese", "nl": "dutch",
        "pl": "polish", "uk": "ukrainian", "cs": "czech", "ro": "romanian",
        "hu": "hungarian", "tr": "turkish", "sv": "swedish", "no": "norwegian",
        "da": "danish", "fi": "finnish", "el": "greek", "he": "hebrew",
        "ja": "japanese", "ko": "korean", "zh": "chinese", "ar": "arabic",
        "hi": "hindi", "id": "indonesian", "ms": "malay", "vi": "vietnamese",
    }
    # Try direct code lookup
    if lang_lower in lang_map:
        lang_name = lang_map[lang_lower]
    else:
        lang_name = lang_lower  # already lowercase
    
    # Lookup in constants (which use English names)
    for key, value in LANG_CHARS_PER_SECOND.items():
        if key.lower() == lang_name:
            return value
    
    return FALLBACK_CHARS_PER_SECOND


def estimate_text_speech_rate(text: str, lang: str) -> float:
    """Estimate how fast a person reads this text (chars per minute).
    
    Rate depends on:
    - Language
    - Word length (avg chars per word)
    - Sentence structure (complexity)
    - Rare words (many multi-syllable words → slower)
    - Characters per word
    """
    if not text:
        return 0.0
    
    # Calculate base rate from language data
    chars_per_second = get_lang_chars_per_second(lang)
    words_per_minute = chars_per_second * 60 * 0.8  # 80% efficiency ratio
    
    # Adjust for text complexity
    words = text.split()
    if not words:
        return 0.0
    
    avg_word_length = sum(len(w) for w in words) / len(words)
    long_words = sum(1 for w in words if len(w) > 6)  # multisyllabic
    rare_words = sum(1 for w in words if len(w) >= 9)  # complex
    
    # Base rate from language
    rate = words_per_minute
    
    # Penalty for long words
    if avg_word_length > 6:
        rate *= 0.9  # 10% slower
    
    # Penalty for multiple long words
    if len(long_words) > len(words) * 0.2:
        rate *= 0.9  # 10% slower
    
    # Penalty for rare words
    if rare_words:
        rate *= 0.85  # 15% slower (more thinking when reading)
    
    return rate


def calculate_optimal_chunk_size(
    text: str,
    lang: str,
    max_seconds: float = 0.0,
    base_chunk_size: int = 800,
    security_factor: float = 0.8,
) -> int:
    """Calculate optimal chunk size for a language.
    
    Goal: Maximize chunk size (fewer chunks = less translation loss)
    but ensure it can be spoken at the same speed as the source.
    
    Args:
        text: Source text to analyze
        lang: Language code (e.g., "ru", "en")
        max_seconds: Maximum seconds for that segment
        base_chunk_size: Base chunk size for the language
        security_factor: Safety margin
    
    Returns:
        Optimal chunk size (always ≤ base_chunk_size)
    """
    if not text:
        return base_chunk_size
    
    # Step 1: Estimate natural speech length for the text
    word_count = len(text.split())
    if word_count == 0:
        return base_chunk_size
    
    # Step 2: Find the maximum word count that fits in time
    if max_seconds <= 0:
        # No time constraint → return base
        return base_chunk_size
    
    # Estimate words per second (use params for this language)
    chars_per_second = get_lang_chars_per_second(lang)
    words_per_second = chars_per_second / 5  # avg word length ≈ 5 chars
    
    max_words_in_time = int(max_seconds * words_per_second)
    if max_words_in_time < 3:
        max_words_in_time = 3  # minimum 3 words
    
    if word_count <= max_words_in_time:
        # Text fits completely
        return base_chunk_size
    
    # Step 3: Reduce proportionally
    reduction = max_words_in_time / word_count
    new_size = int(base_chunk_size * reduction)
    
    # Step 4: Apply security factor
    new_size = int(new_size * security_factor)
    
    # Step 5: Enforce safety limits
    new_size = max(150, new_size)  # minimum 150 chars
    new_size = min(base_chunk_size, new_size)  # never exceed original
    
    return new_size


def _estimate_syllables_in_word(word: str) -> int:
    """Estimate syllables in a word."""
    if not word:
        return 0
    
    # Count vowel groups
    vowels = "aeiouAEIOU"
    count = 0
    prev_vowel = False
    
    for char in word.lower():
        is_vowel = char in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    
    # Minimum one syllable
    return max(1, count)


def chunk_text(text: str, lang: str, time_per_chunk: float = 0.0,
               base_chunk_size: int = 800, security_factor: float = 0.8) -> list[str]:
    """Split text into chunks with adaptive sizing.
    
    Args:
        text: Text to chunk
        lang: Language code
        time_per_chunk: Target seconds per chunk (0 = no time constraint)
        base_chunk_size: Base chunk size for the language
        security_factor: Safety margin
    
    Returns:
        List of text chunks
    """
    if not text:
        return []
    
    # If time constraint given, calculate max words per chunk
    if time_per_chunk > 0:
        # Get language-specific character rate
        chars_per_second = get_lang_chars_per_second(lang)
        words_per_second = chars_per_second / 5
        
        max_words_per_chunk = int(time_per_chunk * words_per_second)
        
        if max_words_per_chunk < 3:
            max_words_per_chunk = 3
        word_count = len(text.split())
        
        if word_count <= max_words_per_chunk:
            max_words_per_chunk = word_count
        
        # Reduce max words if too high
        if max_words_per_chunk > 20:
            max_words_per_chunk = 20
        
        # Calculate max chars for same
        max_chars = int(max_words_per_chunk * 5)
        
        # Use min(base_size, calculated) - no overlap
        size = min(base_chunk_size, max_chars)
    else:
        size = base_chunk_size
    
    # Then chunk the text
    return _split_at_space(text, size)


def _split_at_space(text: str, max_len: int) -> list[str]:
    """Split text into chunks at word boundaries."""
    if not text:
        return []
    
    chunks = []
    current = ""
    
    for word in text.split():
        candidate = (current + " " + word).strip() if current else word
        
        if len(candidate) <= max_len:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = word
    
    if current:
        chunks.append(current)
    
    return chunks
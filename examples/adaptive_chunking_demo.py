#!/usr/bin/env python3
"""Demonstration of adaptive chunk sizing for dubbing.

This script shows how to automatically calculate optimal chunk sizes based on:
1. Source language character density
2. Target language character density
3. Available time per segment
4. Linguistic complexity

Usage:
    python examples/adaptive_chunking_demo.py
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vtlib import get_lang_chars_per_second, estimate_text_speech_rate, calculate_optimal_chunk_size
from vtlib.text import split_text

# Language codes used in the samples below -> display names.
LANG_NAMES = {
    "en": "English", "ru": "Russian", "de": "German", "fr": "French",
    "es": "Spanish", "zh": "Chinese", "ja": "Japanese",
}


def demo_language_comparison():
    """Compare chunk sizes for different languages."""
    
    # Sample text in different languages
    samples = {
        "en": "The quick brown fox jumps over the lazy dog. This is a classic sentence that contains all the letters of the alphabet.",
        "ru": "Быстрая коричневая лиса перепрыгивает ленивую собаку. Это классическое предложение содержит все буквы английского алфавита.",
        "de": "Der schnelle braune Fuchs springt über die faule Hund. Das ist ein klassischer Satz, der alle Buchstaben des englischen Alphabets enthält.",
        "fr": "Le rapide renard brun saute par-dessus le chien paresseux. C'est une phrase classique qui contient tous les letras de l'alphabet.",
        "es": "El rápido zorro marrón salta sobre el perro perezoso. Este es un clásico que contiene todas las letras del alfabeto.",
        "zh": "The quick brown fox jumps over the lazy dog. Chinese is a highly analytic and isolating language.",
        "ja": "The quick brown fox jumps over the lazy dog. Japanese is an agglutinative language with morphemes.",
    }
    
    print("=" * 80)
    print("LANGUAGE COMPARISON: Characters per second (speech rate)")
    print("=" * 80)
    print()
    
    for lang, text in samples.items():
        chars_per_sec = get_lang_chars_per_second(lang)
        
        print(f"{lang.upper()} ({LANG_NAMES.get(lang, lang)}):")
        print(f"  Characters per second: {chars_per_sec:.1f}")
        print(f"  Sample text: {text[:50]}...")
        
        # Calculate words per minute
        words_per_minute = chars_per_sec * 60 * 0.8  # 80% efficiency
        print(f"  Words per minute: {words_per_minute:.0f}")
        
        # Estimate for our sample text
        words = len(text.split())
        chars = len(text)
        estimate = (chars / chars_per_sec) * 60  # seconds
        print(f"  Sample text has {words} words, ~{estimate:.1f} seconds")
        print()


def demo_time_constraint():
    """Show how time constraints affect chunk selection."""
    
    print("\n" + "=" * 80)
    print("TIME CONSTRAINT ANALYSIS")
    print("=" * 80)
    print()
    
    # Example: fast-paced action scene
    action_text = """
    The hero enters the room. He looks around. He sees the villain. 
    The villain turns around with a look of evil. The hero charges. 
    They fight. The hero wins. 
    """
    
    print(f"Action scene: {len(action_text.split())} words, {len(action_text)} chars")
    print()
    
    # Calculate how many chars can fit in 2 seconds
    # Average German has 13 chars/sec
    chars_per_second = 13.0
    max_chars_for_2s = int(2.0 * chars_per_second)
    print(f"Max chars for 2.0 seconds: {max_chars_for_2s}")
    print()
    
    # Show how that translates to word/sentence splits
    words = action_text.split()
    if len(words) > 0:
        # Simple model: 5 chars per word
        words_per_second = chars_per_second / 5
        max_words_in_2s = int(2.0 * words_per_second)
        print(f"Max words for 2.0 seconds: {max_words_in_2s}")
        print()
        
        # Calculate optimal chunk size
        optimal_size = calculate_optimal_chunk_size(
            action_text,
            "de",  # German
            max_seconds=2.0,
            base_chunk_size=800,
            security_factor=0.9
        )
        print(f"Optimal chunk size: {optimal_size} chars")
        print()


def demo_chunk_sizes():
    """Show chunk size variations."""
    
    print("\n" + "=" * 80)
    print("CHUNK SIZE SCENARIOS")
    print("=" * 80)
    print()
    
    # Longer text
    text = """
    This is a longer document with multiple sentences. Each sentence adds a bit more 
    context. This allows the translator to have more context. The translation can 
    thus maintain the original intent and formality.
    """
    
    print(f"Text: {len(text.split())} words, {len(text)} chars")
    print()
    
    # Different chunk sizes
    scenarios = [
        ("Very short (50 chars)", 50),
        ("Short (200 chars)", 200),
        ("Medium (800 chars)", 800),
        ("Long (2000 chars)", 2000),
    ]
    
    for name, max_chars in scenarios:
        # Simple split by char limit
        chunks = []
        current = ""
        
        for word in text.split():
            candidate = (current + " " + word).strip() if current else word
            
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = word
        
        if current:
            chunks.append(current)
        
        print(f"{name}:")
        print(f"  Chunks: {len(chunks)}")
        print(f"  Words per chunk: {[len(c.split()) for c in chunks]}")
        print(f"  First chunk: {chunks[0][:50]}..." if chunks else "None")
        print()


def demo_adaptive_chunking():
    """Demonstrate adaptive chunking."""
    
    print("\n" + "=" * 80)
    print("ADAPTIVE CHUNKING DEMO")
    print("=" * 80)
    print()
    
    # Sample text in different languages
    samples = {
        "en": "Hello world, this is a test.",
        "ru": "Привет мир, это тест.",
        "de": "Hallo Welt, das ist ein Test.",
        "fr": "Bonjour le monde, ceci est un test.",
        "es": "Hola mundo, esto es una prueba.",
    }
    
    # Target chunk size
    target_chunk_size = 800
    
    print(f"Target chunk size: {target_chunk_size} chars\n")
    
    for lang, text in samples.items():
        lang_name = get_lang_chars_per_second(lang)
        
        # Calculate optimal chunk size
        optimal_size = calculate_optimal_chunk_size(
            text,
            lang,
            max_seconds=0.0,  # No time constraint
            base_chunk_size=target_chunk_size,
            security_factor=0.9
        )
        
        print(f"{lang.upper()} ({LANG_NAMES.get(lang, lang)}):")
        print(f"  Original text: {text[:30]}...")
        print(f"  Optimal chunk: {optimal_size} chars")
        print(f"  Chunks needed: {len(text) / optimal_size:.1f}")
        print()


def main():
    """Run all demos."""
    print("\n" + "=" * 80)
    print("ADAPTIVE CHUNKING DEMONSTRATION")
    print("=" * 80)
    print()
    
    try:
        demo_language_comparison()
        demo_time_constraint()
        demo_chunk_sizes()
        demo_adaptive_chunking()
        
        print("\n" + "=" * 80)
        print("SUMMARY")
        print("=" * 80)
        print()
        print("Adaptive chunking adjusts chunk sizes based on:")
        print("  • Language character density")
        print("  • Word length and complexity")
        print("  • Available time for recording")
        print("  • Speaking pace (faster = smaller chunks)")
        print()
        print("Key principle: Match chunk size to recording time,")
        print("not length of translation.")
        print()
        print("For detailed results, see tests/test_translation_models.py")
        print()
        
        return 0
        
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
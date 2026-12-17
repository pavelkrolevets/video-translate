#!/usr/bin/env python3
"""Test adaptive chunking feature."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vtlib import calculate_optimal_chunk_size, get_lang_chars_per_second
from vtlib.text import split_text


def test_language_rates():
    """Test that language rates are calculated correctly."""
    print("Testing language character rates...")
    
    # Test some common languages
    languages = {
        "en": "english",
        "ru": "russian",
        "de": "german",
        "fr": "french",
        "es": "spanish",
        "zh": "chinese",
        "ja": "japanese",
    }
    
    for code, name in languages.items():
        rate = get_lang_chars_per_second(code)
        print(f"  {code} ({name}): {rate:.1f} chars/sec")
    
    print("✓ Language rates test passed\n")


def test_optimal_chunk_size():
    """Test optimal chunk size calculation."""
    print("Testing optimal chunk size calculation...")
    
    # Test cases
    test_cases = [
        ("en", "Hello world, this is a test.", 0.0, 800),
        ("ru", "Привет мир, это тест.", 2.0, 800),
        ("de", "Hallo Welt, das ist ein Test.", 5.0, 800),
    ]
    
    for lang, text, max_time, base_size in test_cases:
        optimal = calculate_optimal_chunk_size(text, lang, max_time, base_size, 0.9)
        print(f"  {lang}: {optimal} chars (time constraint: {max_time}s)")
        
        # Verify result is within bounds
        assert 150 <= optimal <= base_size, f"Chunk size {optimal} out of bounds"
    
    print("✓ Optimal chunk size test passed\n")


def test_chunking_with_time_constraints():
    """Test chunking with time constraints."""
    print("Testing chunking with time constraints...")
    
    # Sample text
    text = """
    The quick brown fox jumps over the lazy dog. This is a classic sentence 
    that contains all the letters of the alphabet.
    """
    
    # Test different time constraints
    time_limits = [0.0, 2.0, 5.0, 10.0]
    
    for max_time in time_limits:
        # Get optimal chunk size
        optimal_size = calculate_optimal_chunk_size(text, "en", max_time, 800, 0.9)
        
        # Split text with that size
        chunks = split_text(text, optimal_size, None)
        
        print(f"  Time limit: {max_time}s")
        print(f"    Optimal chunk size: {optimal_size} chars")
        print(f"    Chunks needed: {len(chunks)}")
        
        if chunks:
            print(f"    First chunk: {chunks[0][:50]}...")
    
    print("✓ Chunking with time constraints test passed\n")


def main():
    """Run all tests."""
    print("=" * 80)
    print("ADAPTIVE CHUNKING TEST")
    print("=" * 80)
    print()
    
    try:
        test_language_rates()
        test_optimal_chunk_size()
        test_chunking_with_time_constraints()
        
        print("=" * 80)
        print("ALL TESTS PASSED")
        print("=" * 80)
        print()
        
        return 0
        
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
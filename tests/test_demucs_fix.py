#!/usr/bin/env python3
"""Quick test of the fixed Demucs integration."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vtlib.separate import separate_vocals


def test_demucs_command():
    """Test that the Demucs command is constructed correctly."""
    print("Testing Demucs command construction...")
    
    # Create a test audio file (longer, 3 seconds)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        test_audio = Path(f.name)
        # Create a simple 3-second test tone
        import numpy as np
        import soundfile as sf
        
        fs = 16000
        duration = 3.0  # Longer duration for better separation
        t = np.linspace(0, duration, int(fs * duration), False)
        tone = 0.3 * np.sin(2 * np.pi * 440 * t)
        sf.write(str(test_audio), tone, fs)
    
    try:
        # Try to run the separation
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir) / "output"
            
            print(f"  Input: {test_audio}")
            print(f"  Output dir: {output_dir}")
            
            # This should not raise an exception about --wav
            vocals, accompaniment = separate_vocals(test_audio, output_dir, verbose=True)
            
            print(f"  ✓ Vocals: {vocals}")
            print(f"  ✓ Accompaniment: {accompaniment}")
            
            # Check files exist
            assert vocals.exists(), f"Vocals file not found: {vocals}"
            assert accompaniment.exists(), f"Accompaniment file not found: {accompaniment}"
            
            print("✓ Demucs command test passed!")
            
    except Exception as e:
        print(f"✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    finally:
        # Cleanup
        test_audio.unlink(missing_ok=True)
    
    return 0


if __name__ == "__main__":
    sys.exit(test_demucs_command())
#!/usr/bin/env python3
"""Test script for 3D-Speaker diarization integration."""

import argparse
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))

from vtlib.diarize import step_diarize, segments_to_speaker_map, assign_speaker_to_text


def main():
    parser = argparse.ArgumentParser(description="Test 3D-Speaker diarization")
    parser.add_argument("--audio", required=True, help="Path to audio file (wav, mp3, etc.)")
    parser.add_argument("--num-speakers", type=int, default=None, help="Number of speakers (if known)")
    parser.add_argument("--verbose", action="store_true", help="Print verbose output")
    
    args = parser.parse_args()
    
    audio_path = Path(args.audio)
    if not audio_path.exists():
        print(f"ERROR: Audio file not found: {audio_path}")
        return 1
    
    print(f"Testing 3D-Speaker diarization on: {audio_path}")
    print(f"  File size: {audio_path.stat().st_size / 1024:.1f} KB")
    
    try:
        # Run diarization
        print("\nRunning diarization...")
        segments = step_diarize(audio_path, verbose=True, num_speakers=args.num_speakers)
        
        print(f"\n{'='*60}")
        print(f"Results")
        print(f"{'='*60}")
        
        if not segments:
            print("No segments found!")
            return 1
        
        # Extract speaker IDs
        unique_speakers = sorted(set(s for _, _, s in segments))
        print(f"\nUnique speakers ({len(unique_speakers)}): {', '.join(unique_speakers)}")
        print(f"Number of segments: {len(segments)}")
        print(f"Total duration: {sum(end - start for start, end, _ in segments):.2f}s")
        
        # Show speaker distribution
        speaker_times: dict[str, float] = {}
        for start, end, speaker in segments:
            if speaker not in speaker_times:
                speaker_times[speaker] = 0.0
            speaker_times[speaker] += (end - start)
        
        print("\nSpeaker time distribution:")
        for speaker in sorted(speaker_times.keys()):
            time = speaker_times[speaker]
            print(f"  {speaker}: {time:.2f}s")
        
        # Show segments
        print("\nSegments:")
        for seg in segments:
            print(f"  {seg[0]:.2f}s - {seg[1]:.2f}s: {seg[2]}")
        
        # Create speaker map
        speaker_map = segments_to_speaker_map(segments)
        print(f"\nSpeaker map: {speaker_map}")
        
        return 0
        
    except Exception as e:
        print(f"\nERROR: Diarization failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
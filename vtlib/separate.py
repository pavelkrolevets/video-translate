"""Voice separation using Demucs.

Separates audio into vocals and accompaniment (instrumental) tracks using
Facebook's Demucs source separation model.
"""

from __future__ import annotations

import subprocess
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from .config import DEFAULT_AUDIO_SR, DEMUCS_MODEL, DEMUCS_TIMEOUT_SECONDS
from .util import log


def _check_stem(path: Path, input_duration: float, name: str) -> None:
    """Validate a Demucs stem: present, readable, duration-matched, and non-silent.

    A zero-byte or wrong-length stem from a partially failed separation must not
    reach ASR/the mix silently - raise so the caller falls back to the original.
    """
    if not path.exists() or path.stat().st_size == 0:
        raise RuntimeError(f"Demucs did not produce a usable {name} stem: {path}")
    info = sf.info(str(path))
    if info.frames <= 0 or info.samplerate <= 0:
        raise RuntimeError(f"Demucs {name} stem is unreadable: {path}")
    duration = info.frames / info.samplerate
    if input_duration > 0 and not (0.5 * input_duration <= duration <= 1.5 * input_duration):
        raise RuntimeError(
            f"Demucs {name} stem duration {duration:.1f}s does not match the input "
            f"({input_duration:.1f}s): {path}")
    wav, _sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if len(wav) == 0 or not np.isfinite(wav).all() or float(np.sqrt(np.mean(wav ** 2))) <= 1e-6:
        raise RuntimeError(f"Demucs {name} stem is silent: {path}")


def separate_vocals(audio_path: Path, output_dir: Path, model: str = DEMUCS_MODEL,
                    verbose: bool = True,
                    timeout: float | None = None) -> tuple[Path, Path]:
    """Separate audio into vocals and accompaniment using Demucs.

    Args:
        audio_path: Path to the input audio file
        output_dir: Directory where separated tracks will be written
        model: Demucs model to use (default: from config)
               Available: htdemucs, htdemucs_ft, htdemucs_6s, mdx_extra, mdx

    Returns:
        Tuple of (vocals_path, accompaniment_path)

    Raises:
        RuntimeError: If separation fails
    """
    log(f"Separating vocals using Demucs ({model})...", verbose)

    try:
        import demucs.separate
        import demucs.pretrained
    except ImportError as e:
        raise RuntimeError(
            f"Demucs is not installed. Install it with: pip install demucs\n{e}"
        )

    # Create output directory if it doesn't exist
    output_dir.mkdir(parents=True, exist_ok=True)

    # Demucs outputs to: output_dir/<model>/<track_name>/<stem>.wav
    # We'll use a temporary structure and then move the files
    demucs_output = output_dir / "demucs_temp"

    try:
        # Run demucs separation
        # demucs CLI: demucs --two-stems=vocals -o <output_dir> <input_file>
        # But we'll use the Python API for more control

        log(f"  Running Demucs separation...", verbose)

        # Run demucs using the Python module directly
        # This ensures we use the correct Python environment
        cmd = [
            sys.executable,
            "-m", "demucs.separate",
            "-n", model,
            "--two-stems=vocals",
            "-o", str(demucs_output),
            str(audio_path),
        ]

        log(f"  $ {' '.join(cmd)}", verbose)
        try:
            result = subprocess.run(cmd, capture_output=True, text=True,
                                    timeout=timeout if timeout is not None else DEMUCS_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            raise RuntimeError(
                f"Demucs timed out after {timeout if timeout is not None else DEMUCS_TIMEOUT_SECONDS:.0f}s")

        if result.returncode != 0:
            raise RuntimeError(f"Demucs failed: {result.stderr}")

        # Demucs outputs to: demucs_output/<model>/<track_name>/vocals.wav
        # and: demucs_output/<model>/<track_name>/accompaniment.wav (or no_accompaniment.wav)

        # Find the output files
        track_dir = demucs_output / model / audio_path.stem

        vocals_path = track_dir / "vocals.wav"
        accompaniment_path = track_dir / "accompaniment.wav"

        # If accompaniment doesn't exist, demucs might use "no_vocals" or similar
        if not accompaniment_path.exists():
            # Try alternative names
            for alt_name in ["no_vocals.wav", "instrumental.wav", "accompaniment.wav"]:
                alt_path = track_dir / alt_name
                if alt_path.exists():
                    accompaniment_path = alt_path
                    break

        if not vocals_path.exists():
            raise RuntimeError(f"Demucs did not produce vocals file: {vocals_path}")

        if not accompaniment_path.exists():
            raise RuntimeError(f"Demucs did not produce accompaniment file: {accompaniment_path}")

        try:
            input_info = sf.info(str(audio_path))
            input_duration = input_info.frames / input_info.samplerate if input_info.samplerate else 0.0
        except Exception:  # noqa: BLE001
            input_duration = 0.0
        _check_stem(vocals_path, input_duration, "vocals")
        _check_stem(accompaniment_path, input_duration, "accompaniment")

        log(f"  Separation complete: {vocals_path.name}, {accompaniment_path.name}", verbose)

        # Move to final names in the output directory
        final_vocals = output_dir / "vocals.wav"
        final_accompaniment = output_dir / "accompaniment.wav"

        # Remove old files if they exist
        for f in [final_vocals, final_accompaniment]:
            if f.exists():
                f.unlink()

        # Move the separated files
        import shutil
        shutil.move(str(vocals_path), str(final_vocals))
        shutil.move(str(accompaniment_path), str(final_accompaniment))

        log(f"  Output files: {final_vocals.name}, {final_accompaniment.name}", verbose)

        return final_vocals, final_accompaniment

    except Exception as e:
        raise RuntimeError(f"Vocal separation failed: {e}")


def separate_vocals_fallback(audio_path: Path, output_dir: Path,
                            verbose: bool = True) -> tuple[Path, Path]:
    """Fallback separation using frequency band filtering (when Demucs is not available).

    This is a basic fallback that uses frequency filtering to approximate vocal separation.
    For high-quality separation, install Demucs: pip install demucs
    """
    log(f"Using fallback frequency-based vocal separation (install Demucs for better results)", verbose)

    try:
        import scipy.signal
    except ImportError:
        raise RuntimeError("scipy not available for fallback separation")

    # Load audio
    data, sr = sf.read(str(audio_path), dtype='float32')

    if data.ndim > 1:
        # Convert stereo to mono if needed
        data = np.mean(data, axis=1)

    # Design a bandpass filter to approximate vocal frequency range (300Hz - 3400Hz)
    # This is where most vocal energy exists
    nyquist = sr / 2
    low = 300 / nyquist
    high = 3400 / nyquist

    # Design butterworth bandpass filter
    b, a = scipy.signal.butter(4, [low, high], btype='band')

    # Apply filter
    separated = scipy.signal.filtfilt(b, a, data)

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Write vocals (the filtered version)
    vocals_path = output_dir / "vocals.wav"
    sf.write(str(vocals_path), separated, sr)

    # Create accompaniment by subtracting vocals from original
    # This isn't perfect but gives a rough "instrumental" version
    accompaniment = data - separated
    accompaniment_path = output_dir / "accompaniment.wav"
    sf.write(str(accompaniment_path), accompaniment, sr)

    log(f"  Fallback separation complete: {vocals_path.name}, {accompaniment_path.name}", verbose)
    log(f"  Note: Install Demucs for higher quality separation", verbose)

    return vocals_path, accompaniment_path


def get_demucs_model_info() -> dict[str, str]:
    """Get information about available Demucs models."""
    return {
        "htdemucs": "Hybrid Transformer Demucs -- default, good quality",
        "htdemucs_ft": "Fine-tuned Hybrid Transformer -- better quality, slower",
        "htdemucs_6s": "6-stem Hybrid Transformer (adds guitar & piano) -- nice for multi-instrument",
        "mdx_extra": "MDX Extra model -- great quality (from the MDX challenge)",
    }
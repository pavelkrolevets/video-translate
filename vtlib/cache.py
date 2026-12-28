"""Per-run dubbing cache that enables incremental `--update` rebuilds.

Phase 1 (this module): written during a normal run so a later `--update` can
re-synthesize only the units whose editable fields changed, instead of redoing
ASR, translation, diarization, Demucs and TTS for the whole video. Opt out with
`--no-unit-cache`.

Layout of `<output_stem>.dubcache/`:

    manifest.json        per-unit records + run metadata (see build_manifest)
    unit_000000.wav      synthesized dub audio per unit, natural pace, pre-placement
    vocals.wav           copy of the (separated) voice stem
    background.wav       copy of the accompaniment stem (only when separated)

The manifest stores a content hash over each unit's user-editable fields
(`text`, `speaker`, slot timing). Update mode diffs the edited sidecar against
these hashes to decide per unit: re-synthesize (text/voice changed), re-place
only (timing changed), or reuse the cached audio (nothing changed).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

from .util import log

CACHE_VERSION = 1
_UNIT_WAV_SUBTYPE = "FLOAT"


def _norm(text: str) -> str:
    return " ".join((text or "").split())


def _sha(text: str) -> str:
    return hashlib.sha256(_norm(text).encode("utf-8")).hexdigest()


def unit_hashes(text: str, speaker: str, slot: tuple[float, float]) -> dict:
    """Content hashes over a unit's user-editable fields (text, voice, slot timing).

    Returned separately so update mode can tell *which* field changed and pick the
    cheapest repair: text/voice -> re-synthesize, slot -> re-place only.
    """
    start, end = float(slot[0]), float(slot[1])
    return {
        "text_hash": _sha(text),
        "speaker_hash": _sha(speaker or ""),
        "slot_hash": _sha(f"{start:.3f}-{end:.3f}"),
    }


def _record_hash(hashes: dict) -> str:
    blob = json.dumps(hashes, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def input_fingerprint(input_path) -> dict:
    """Identity record for the source video: path, size and mtime.

    Stored in the manifest under "input" so the automatic incremental update can
    tell that the input file changed since the cached run and do a full re-render
    instead of silently dubbing old audio over a new video.
    """
    st = Path(input_path).stat()
    return {"path": str(Path(input_path)), "size": st.st_size, "mtime": st.st_mtime}


def input_content_hash(input_path) -> str | None:
    """SHA-256 over the input file's bytes (None on any read error).

    Path/size/mtime alone miss in-place re-encodes with identical metadata; the
    content hash is the fingerprint field that catches those.
    """
    try:
        h = hashlib.sha256()
        with open(input_path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def build_fingerprint(*, demucs_model=None, max_tempo_shift=None, phrase_level=None,
                      qa_mode=None, ducking=None, original_volume=None,
                      input_hash=None) -> dict:
    """Run-settings fingerprint stored in the manifest under "fingerprint".

    Recorded for every setting that shapes the cached unit audio or stems. Update
    mode refuses a cache whose *synthesis-affecting* fields (Demucs model, phrase
    level, input content hash) differ; mix-time fields (ducking, original volume,
    tempo cap, QA mode) are re-applied on rebuild and only warn. Legacy manifests
    without a fingerprint are accepted as-is.
    """
    fp = {"demucs_model": demucs_model, "max_tempo_shift": max_tempo_shift,
          "phrase_level": phrase_level, "qa_mode": qa_mode, "ducking": ducking,
          "original_volume": original_volume, "input_sha256": input_hash}
    return {k: v for k, v in fp.items() if v is not None}


def _unit_wav_name(k: int) -> str:
    return f"unit_{k:06d}.wav"


def unit_cache_refs(k: int, text: str, speaker: str, slot: tuple[float, float],
                    cache_rel: str | None = None) -> dict:
    """Hash block + cached-audio pointer for unit `k`, mirroring build_manifest.

    Embedded in each `.translated.json` entry so a sidecar record can be diffed
    against the dubcache manifest by content and pointed at its cached WAV. The
    hashes use the same inputs as the manifest (normalized text / speaker / slot),
    so sidecar and manifest always agree for an unedited run. `audio` (a path
    relative to the output directory) is included only when `cache_rel` is given,
    i.e. when the cache is actually being written - never a dangling pointer.
    """
    hashes = unit_hashes(text, speaker, slot)
    refs = {**hashes, "record_hash": _record_hash(hashes)}
    if cache_rel:
        refs["audio"] = f"{cache_rel}/{_unit_wav_name(k)}"
    return refs


def build_manifest(*, units, translated, chunk_audios, placements, unit_meta,
                   slots, chunk_ranges, unit_speakers, speaker, vocals_path,
                   background_path, source_language, target_language,
                   total_duration, input_record=None, fingerprint=None) -> dict:
    """Assemble the manifest dict (no disk I/O) so it can be tested model-free."""
    unit_records = []
    n = len(translated)
    for k in range(n):
        audio = chunk_audios[k] if k < len(chunk_audios) else None
        if audio is None:
            continue  # kept units always have audio; skip defensively
        wav, wav_sr = audio
        meta = unit_meta[k] if k < len(unit_meta) and unit_meta[k] else {}
        spk = unit_speakers[k] if unit_speakers and k < len(unit_speakers) else speaker
        slot = chunk_ranges[k] if k < len(chunk_ranges) else (0.0, 0.0)
        p = placements[k] if k < len(placements) else {}
        hashes = unit_hashes(translated[k], spk, slot)
        unit_records.append({
            "id": k,
            "source": units[k].text if k < len(units) else "",
            "words": [units[k].first, units[k].last] if k < len(units) else [-1, -1],
            "text": translated[k],
            "speaker": spk,
            "slot": {"start": round(float(slot[0]), 3), "end": round(float(slot[1]), 3)},
            "slot_duration": round(float(slots[k]), 3) if k < len(slots) else 0.0,
            "next_start": round(float(units[k].next_start), 3) if k < len(units) else 0.0,
            "wav": _unit_wav_name(k),
            "sr": int(wav_sr),
            "natural_s": round(float(meta.get("natural", len(wav) / max(1, wav_sr))), 3),
            "fast": bool(meta.get("fast", False)),
            "condensed": int(meta.get("condensed", 0)),
            # ASR round-trip evidence for the kept version (None when the QA
            # loops did not verify it); read-only, never part of the hashes.
            "qa": {"wer": meta.get("wer"), "cer": meta.get("cer"),
                   "similarity": meta.get("similarity"),
                   "verified": bool(meta.get("verified", False))},
            "phrases": meta.get("phrases"),
            "placement": {
                "start": round(float(p.get("start", slot[0])), 3),
                "end": round(float(p.get("end", slot[1])), 3),
                "speed": round(float(p.get("speed", 1.0)), 3),
                "drift": round(float(p.get("drift", 0.0)), 3),
            },
            **hashes,
            "record_hash": _record_hash(hashes),
        })
    manifest = {
        "version": CACHE_VERSION,
        "source_language": source_language,
        "target_language": target_language,
        "speaker": speaker,
        "separated": background_path is not None,
        "vocals": "vocals.wav" if vocals_path is not None else None,
        "background": "background.wav" if background_path is not None else None,
        "total_duration": round(float(total_duration), 3),
        "units": unit_records,
    }
    if input_record is not None:
        manifest["input"] = input_record
    if fingerprint:
        manifest["fingerprint"] = fingerprint
    return manifest


def write_dub_cache(cache_dir: Path, *, units, translated, chunk_audios, placements,
                    unit_meta, slots, chunk_ranges, unit_speakers, speaker,
                    vocals_path, background_path, source_language, target_language,
                    total_duration, input_path=None, verbose,
                    demucs_model=None, max_tempo_shift=None, phrase_level=None,
                    qa_mode=None, ducking=None, original_volume=None) -> Path | None:
    """Persist the dubbing cache for `cache_dir`. Returns the manifest path, or None.

    Writes one WAV per kept unit (the synthesized dub audio, natural pace, before
    placement), copies the vocal/accompaniment stems so update mode need not re-run
    Demucs, and writes manifest.json with per-unit content hashes.
    """
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        log(f"  WARNING: could not create dub cache dir ({e}); skipping cache", verbose)
        return None

    manifest = build_manifest(
        units=units, translated=translated, chunk_audios=chunk_audios,
        placements=placements, unit_meta=unit_meta, slots=slots,
        chunk_ranges=chunk_ranges, unit_speakers=unit_speakers, speaker=speaker,
        vocals_path=vocals_path, background_path=background_path,
        source_language=source_language, target_language=target_language,
        total_duration=total_duration,
        input_record=input_fingerprint(input_path) if input_path is not None else None,
        fingerprint=build_fingerprint(
            demucs_model=demucs_model, max_tempo_shift=max_tempo_shift,
            phrase_level=phrase_level, qa_mode=qa_mode, ducking=ducking,
            original_volume=original_volume,
            input_hash=input_content_hash(input_path) if input_path is not None else None))

    written = 0
    try:
        for rec in manifest["units"]:
            k = rec["id"]
            wav, wav_sr = chunk_audios[k]
            sf.write(str(cache_dir / rec["wav"]), np.asarray(wav), int(wav_sr),
                     subtype=_UNIT_WAV_SUBTYPE)
            written += 1
        if vocals_path is not None and Path(vocals_path).exists():
            shutil.copy2(vocals_path, cache_dir / "vocals.wav")
        if background_path is not None and Path(background_path).exists():
            shutil.copy2(background_path, cache_dir / "background.wav")
    except OSError as e:
        log(f"  WARNING: dub cache write failed ({e}); removing partial cache", verbose)
        shutil.rmtree(cache_dir, ignore_errors=True)
        return None

    manifest_path = cache_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                             encoding="utf-8")
    size_mb = sum(f.stat().st_size for f in cache_dir.rglob("*") if f.is_file()) / 1e6
    log(f"Wrote dub cache: {manifest_path} ({written} unit(s), {size_mb:.1f} MB)", verbose)
    return manifest_path


def load_manifest(cache_dir: Path) -> dict | None:
    """Read a previously written manifest.json (used by update mode and tests)."""
    manifest_path = Path(cache_dir) / "manifest.json"
    if not manifest_path.exists():
        return None
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
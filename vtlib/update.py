"""Update mode: rebuild a dub from an edited sidecar, reusing cached audio.

Phase 3 (this module): load the edited `.translated.json` sidecar and the dubcache
`manifest.json`, diff them by content hash, and classify each unit as:

  - reuse   nothing changed (or only the slot timing) -> reuse the cached WAV;
            placement re-runs globally anyway, so a slot edit needs no new audio
  - resynth the text or the voice changed            -> re-synthesize with TTS
  - delete  the unit was removed from the sidecar     -> drop it from the rebuild

Phase 4 consumes this plan to re-synthesize only the edited units, then re-assemble
and re-mux the track - skipping ASR, translation, diarization and Demucs entirely.

The diff is driven by the same per-unit content hashes the cache and the sidecar
both store (see vtlib.cache.unit_hashes), so an unedited sidecar classifies every
unit as `reuse` and the hashes always agree between sidecar and manifest.
"""

from __future__ import annotations

import json
from pathlib import Path

import soundfile as sf

from .cache import unit_hashes, load_manifest, CACHE_VERSION

RESYNTH = "resynth"   # text or voice edited -> re-synthesize with TTS
REUSE = "reuse"       # unchanged / slot-only edit -> reuse the cached WAV


class UpdateError(Exception):
    """Raised when update mode cannot proceed (missing cache, malformed sidecar)."""


def auto_update_decision(sidecar_path, cache_dir, *, input_path, speaker: str,
                         language: str, source_language: str | None = None
                         ) -> tuple[bool, str]:
    """Decide whether a normal run should reuse the previous run's dub via update mode.

    Update mode is the fast path for repeated runs: it skips ASR, translation,
    diarization and Demucs and re-synthesizes only the units whose text or voice
    changed. It is only safe when the cached audio still matches what the user
    would get from a full run now, so this returns (use_update, note):

      (True, "")               - sidecar + cache exist and every setting that
                                 shapes the cached audio still matches
      (False, "")              - first run: nothing to reuse (the caller stays
                                 quiet instead of explaining the obvious)
      (False, "<explanation>") - artifacts exist but cannot be reused (the input
                                 file changed, a voice/language setting changed,
                                 the cache is stale or corrupt); the caller logs
                                 the note and does a full re-render instead

    The note is empty whenever there is simply nothing there, so a first run adds
    no noise to the log.
    """
    sidecar_path = Path(sidecar_path)
    manifest = load_manifest(cache_dir)

    if not sidecar_path.exists():
        if manifest is not None:
            return False, (f"no sidecar ({sidecar_path.name}) next to an existing "
                           "dub cache")
        return False, ""
    if manifest is None:
        return False, (f"sidecar ({sidecar_path.name}) found but no readable dub "
                       "cache manifest")
    if manifest.get("version") != CACHE_VERSION:
        return False, (f"dub cache version {manifest.get('version')!r} != "
                       f"{CACHE_VERSION}")

    recorded = manifest.get("input") or {}
    if not recorded:
        return False, ("dub cache has no input record (written by an older run); "
                       "one full re-render will refresh it")
    try:
        st = Path(input_path).stat()
    except OSError:
        return False, f"input {input_path} is not readable"
    if recorded.get("size") != st.st_size or recorded.get("mtime") != st.st_mtime:
        return False, "input file changed since the cached run"

    if manifest.get("speaker") != speaker:
        return False, (f"--speaker changed since the cached run "
                       f"({manifest.get('speaker')!r} -> {speaker!r})")
    if manifest.get("target_language") != language:
        return False, (f"--language changed since the cached run "
                       f"({manifest.get('target_language')!r} -> {language!r})")
    if source_language and manifest.get("source_language") not in (None, source_language):
        return False, (f"--source-language changed since the cached run "
                       f"({manifest.get('source_language')!r} -> {source_language!r})")
    return True, ""


def load_sidecar(sidecar_path) -> dict:
    """Read a `.translated.json` sidecar (the user-editable record of a run)."""
    path = Path(sidecar_path)
    if not path.exists():
        raise UpdateError(f"sidecar not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        raise UpdateError(f"could not read sidecar {path}: {e}") from e
    if not isinstance(data, dict) or "items" not in data:
        raise UpdateError(f"sidecar {path} is not a translated sidecar (no 'items' key)")
    return data


def classify_update(sidecar_items, manifest) -> dict:
    """Diff an edited sidecar against the dubcache manifest.

    Each sidecar item is matched to a manifest record by its stable `id`. The item's
    current editable fields (text, speaker, slot timing) are re-hashed and compared
    with the hashes stored in the manifest record:

      text or speaker hash differs -> RESYNTH (re-synthesize with TTS)
      only the slot hash differs   -> REUSE   (reuse cached audio; re-place only)
      nothing differs              -> REUSE
      id absent from the manifest  -> RESYNTH (a new unit; there is no cached audio)

    Manifest ids absent from the sidecar are treated as deletions.

    Returns a dict:
      "units":   plans for the surviving units in sidecar order, each
                 {id, action, text, speaker, slot, record, reason}; `record` is the
                 manifest record (cached wav / sr / phrases) or None for a new unit
      "resynth": ids whose action is RESYNTH, in sidecar order
      "deleted": manifest ids that are no longer in the sidecar

    Raises UpdateError if the manifest is empty or a sidecar item lacks an `id`.
    """
    if not manifest or "units" not in manifest:
        raise UpdateError("manifest has no units - is the dubcache complete?")
    manifest_by_id = {rec["id"]: rec for rec in manifest["units"]}

    units: list[dict] = []
    resynth_ids: list[int] = []
    seen_ids: set = set()
    for item in sidecar_items:
        if "id" not in item:
            raise UpdateError(
                "sidecar entry is missing 'id' - it was written before dubcache "
                "support; re-run the pipeline once to produce a cache and an "
                "id-tagged sidecar")
        uid = item["id"]
        seen_ids.add(uid)
        rec = manifest_by_id.get(uid)
        text = item.get("text", "")

        if rec is None:
            # A unit the manifest has never seen: synthesize it from the sidecar's
            # own text/voice/slot (there is no cached audio and no source to align).
            units.append({
                "id": uid, "action": RESYNTH, "text": text,
                "speaker": item.get("speaker", manifest.get("speaker", "")),
                "slot": (item.get("start_time", 0.0), item.get("end_time", 0.0)),
                "record": None, "reason": "new unit (not in manifest)",
            })
            resynth_ids.append(uid)
            continue

        speaker = item.get("speaker", rec.get("speaker", ""))
        slot = (item.get("start_time", rec["slot"]["start"]),
                item.get("end_time", rec["slot"]["end"]))
        cur = unit_hashes(text, speaker, slot)
        text_changed = cur["text_hash"] != rec["text_hash"]
        speaker_changed = cur["speaker_hash"] != rec["speaker_hash"]
        slot_changed = cur["slot_hash"] != rec["slot_hash"]

        if text_changed or speaker_changed:
            action = RESYNTH
            reason = "text edited" if text_changed else "voice edited"
            resynth_ids.append(uid)
        else:
            action = REUSE
            reason = "slot edited (re-place only)" if slot_changed else "unchanged"

        units.append({
            "id": uid, "action": action, "text": text, "speaker": speaker,
            "slot": slot, "record": rec, "reason": reason,
        })

    deleted = [rid for rid in manifest_by_id if rid not in seen_ids]
    return {"units": units, "resynth": resynth_ids, "deleted": deleted,
            "manifest": manifest}


def plan_update(sidecar_path, cache_dir) -> dict:
    """Load an edited sidecar + dubcache manifest and return the update plan.

    Raises UpdateError if either file is missing or malformed.
    """
    sidecar = load_sidecar(sidecar_path)
    manifest = load_manifest(cache_dir)
    if manifest is None:
        raise UpdateError(
            f"no dubcache manifest at {Path(cache_dir) / 'manifest.json'} - re-run "
            "the pipeline once (without --no-unit-cache) to build the cache")
    return classify_update(sidecar.get("items", []), manifest)


def assemble_update_audios(plan, cache_dir, synthesize, *, total_duration):
    """Build the audio + timing inputs for an update rebuild.

    `plan` is the result of `classify_update`; `cache_dir` holds the per-unit WAVs.
    REUSE units load their cached WAV; RESYNTH units are produced by a single
    batched call to `synthesize(resynth_units) -> [(wav, sr), ...]` (in production
    this wraps the TTS model; tests pass a fake so the orchestration is checkable
    without a GPU). `total_duration` bounds the timeline.

    Returns `(chunk_audios, translated, unit_starts, unit_ends, unit_next)` in plan
    (timeline) order, ready for `place_dub_units`. Raises UpdateError on an
    incomplete cache or a synthesize result that does not match the plan.
    """
    units = plan.get("units", [])
    if not units:
        return [], [], [], [], []

    cache_dir = Path(cache_dir)
    chunk_audios: list = [None] * len(units)
    translated: list[str] = []
    resynth_units: list[dict] = []
    resynth_positions: list[int] = []

    for pos, u in enumerate(units):
        translated.append(u["text"])
        if u["action"] == RESYNTH:
            resynth_positions.append(pos)
            resynth_units.append(u)
        else:  # REUSE
            rec = u["record"]
            if rec is None:
                raise UpdateError(f"unit {u['id']} is marked reuse but has no cached record")
            wav_path = cache_dir / rec["wav"]
            if not wav_path.exists():
                raise UpdateError(
                    f"cached audio for unit {u['id']} is missing: {wav_path} - the "
                    "dubcache is incomplete; re-run the pipeline to rebuild it")
            wav, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
            chunk_audios[pos] = (wav, int(sr))

    if resynth_positions:
        results = synthesize(resynth_units)
        if len(results) != len(resynth_positions):
            raise UpdateError(
                f"synthesize returned {len(results)} clip(s) for "
                f"{len(resynth_positions)} unit(s)")
        for pos, res in zip(resynth_positions, results):
            chunk_audios[pos] = res

    unit_starts = [float(u["slot"][0]) for u in units]
    unit_ends = [float(u["slot"][1]) for u in units]
    unit_next = [unit_starts[k + 1] if k + 1 < len(units) else float(total_duration)
                 for k in range(len(units))]
    return chunk_audios, translated, unit_starts, unit_ends, unit_next
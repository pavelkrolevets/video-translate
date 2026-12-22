#!/usr/bin/env python3
"""Model-free unit tests for the per-run dubbing cache (vtlib/cache.py).

No models load and no GPU is touched; everything here is pure logic plus a little
signal math over synthetic audio, so the suite runs even when device memory is
tight.

Covers:
  - unit_hashes: determinism, whitespace normalisation, and sensitivity to each
    editable field (text / speaker / slot) independently
  - build_manifest: per-unit record shape, None-audio skip, single-speaker fallback
  - write_dub_cache + load_manifest: round-trip in a temp dir (per-unit wavs, stem
    copies, manifest readable), background=None handling, missing-stem tolerance
  - the edit->hash diff that update mode relies on: changing text moves text_hash +
    record_hash but leaves speaker_hash / slot_hash untouched (and likewise for the
    other fields)

Run: .venv/bin/python tests/test_dub_cache.py
Exit code is 0 only if every check passed.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vtlib.cache import (unit_hashes, build_manifest, write_dub_cache, load_manifest,
                         unit_cache_refs, _record_hash, _unit_wav_name)

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok  ' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


class FakeUnit:
    """Stand-in for units.DubbingUnit with just the fields build_manifest reads."""

    def __init__(self, text, start, end, next_start, first, last):
        self.text = text
        self.start = start
        self.end = end
        self.next_start = next_start
        self.first = first
        self.last = last


def make_inputs(n=3, with_speakers=True):
    units = [FakeUnit(f"source {i}", i * 2.0, i * 2.0 + 1.5, (i + 1) * 2.0, i, i + 4)
             for i in range(n)]
    translated = [f"translated {i}" for i in range(n)]
    chunk_audios = [(np.zeros(1600, dtype=np.float32), 16000) for _ in range(n)]
    placements = [{"start": i * 2.0, "end": i * 2.0 + 1.4, "speed": 1.0 + 0.01 * i,
                   "natural": 1.5, "drift": 0.05 * i} for i in range(n)]
    unit_meta = [{"fast": i == 1, "natural": 1.5, "condensed": 0, "similarity": 0.9,
                  "phrases": None} for i in range(n)]
    slots = [1.7] * n
    chunk_ranges = [(u.start, u.end) for u in units]
    unit_speakers = [f"spk{i % 2}" for i in range(n)] if with_speakers else None
    return dict(units=units, translated=translated, chunk_audios=chunk_audios,
                placements=placements, unit_meta=unit_meta, slots=slots,
                chunk_ranges=chunk_ranges, unit_speakers=unit_speakers)


def test_unit_hashes() -> None:
    print("unit_hashes:")
    h1 = unit_hashes("Hello world", " Uncle_Fu ", (1.0, 2.5))
    h2 = unit_hashes("Hello  world", "Uncle_Fu", (1.0, 2.5))
    check("whitespace-normalised text + speaker give equal hashes",
          h1["text_hash"] == h2["text_hash"] and h1["speaker_hash"] == h2["speaker_hash"],
          f"{h1} vs {h2}")
    check("deterministic", unit_hashes("a", "b", (0.0, 1.0)) == unit_hashes("a", "b", (0.0, 1.0)))
    check("text change moves text_hash only",
          unit_hashes("a", "b", (0.0, 1.0))["text_hash"] != unit_hashes("c", "b", (0.0, 1.0))["text_hash"]
          and unit_hashes("a", "b", (0.0, 1.0))["speaker_hash"] == unit_hashes("c", "b", (0.0, 1.0))["speaker_hash"]
          and unit_hashes("a", "b", (0.0, 1.0))["slot_hash"] == unit_hashes("c", "b", (0.0, 1.0))["slot_hash"])
    check("speaker change moves speaker_hash only",
          unit_hashes("a", "b", (0.0, 1.0))["speaker_hash"] != unit_hashes("a", "d", (0.0, 1.0))["speaker_hash"]
          and unit_hashes("a", "b", (0.0, 1.0))["text_hash"] == unit_hashes("a", "d", (0.0, 1.0))["text_hash"])
    check("slot change moves slot_hash only",
          unit_hashes("a", "b", (0.0, 1.0))["slot_hash"] != unit_hashes("a", "b", (0.0, 2.0))["slot_hash"]
          and unit_hashes("a", "b", (0.0, 1.0))["text_hash"] == unit_hashes("a", "b", (0.0, 2.0))["text_hash"])
    check("empty speaker hashes stably", unit_hashes("a", "", (0.0, 1.0))["speaker_hash"]
          == unit_hashes("a", None, (0.0, 1.0))["speaker_hash"])


def test_build_manifest() -> None:
    print("build_manifest:")
    kw = make_inputs(n=3)
    m = build_manifest(vocals_path=Path("v.wav"), background_path=Path("b.wav"),
                       source_language="en", target_language="ru", total_duration=12.34,
                       speaker="Uncle_Fu", **kw)
    check("version + languages + separation flags",
          m["version"] == 1 and m["source_language"] == "en" and m["target_language"] == "ru"
          and m["separated"] is True and m["vocals"] == "vocals.wav" and m["background"] == "background.wav",
          str({k: m[k] for k in ("version", "source_language", "target_language", "separated")}))
    check("one record per unit", len(m["units"]) == 3, str(len(m["units"])))
    u0 = m["units"][0]
    check("record shape + wav name",
          u0["id"] == 0 and u0["wav"] == _unit_wav_name(0) and u0["sr"] == 16000
          and u0["text"] == "translated 0" and u0["source"] == "source 0"
          and u0["speaker"] == "spk0" and u0["slot"] == {"start": 0.0, "end": 1.5},
          str(u0))
    check("record_hash present and 64 hex", len(u0["record_hash"]) == 64
          and all(c in "0123456789abcdef" for c in u0["record_hash"]))
    check("placement echoed", u0["placement"]["start"] == 0.0 and u0["placement"]["speed"] == 1.0,
          str(u0["placement"]))

    # None audio is skipped (defensive; kept units always have audio)
    kw2 = make_inputs(n=3)
    kw2["chunk_audios"][1] = None
    m2 = build_manifest(vocals_path=Path("v.wav"), background_path=None,
                        source_language="en", target_language="ru", total_duration=6.0,
                        speaker="S", **kw2)
    check("None-audio unit skipped, ids preserved",
          len(m2["units"]) == 2 and [u["id"] for u in m2["units"]] == [0, 2]
          and m2["background"] is None and m2["separated"] is False,
          str([u["id"] for u in m2["units"]]))

    # single-speaker fallback: unit_speakers=None -> speaker defaults to args.speaker
    kw3 = make_inputs(n=2, with_speakers=False)
    m3 = build_manifest(vocals_path=Path("v.wav"), background_path=None,
                        source_language="en", target_language="ru", total_duration=4.0,
                        speaker="Default", **kw3)
    check("unit_speakers=None falls back to run speaker",
          all(u["speaker"] == "Default" for u in m3["units"]),
          str([u["speaker"] for u in m3["units"]]))


def test_write_and_load_roundtrip() -> None:
    print("write_dub_cache + load_manifest:")
    with tempfile.TemporaryDirectory() as td:
        cache_dir = Path(td) / "out.dubcache"
        # Real stem files so copy2 has something to copy.
        vocals = Path(td) / "vocals_src.wav"
        background = Path(td) / "bg_src.wav"
        sf.write(str(vocals), np.zeros(1600, dtype=np.float32), 16000)
        sf.write(str(background), np.zeros(1600, dtype=np.float32), 16000)

        kw = make_inputs(n=3)
        # Give each unit a distinct, non-zero waveform so we can verify it round-trips.
        for i in range(3):
            kw["chunk_audios"][i] = (np.full(1600, 0.1 * (i + 1), dtype=np.float32), 16000)

        path = write_dub_cache(cache_dir, vocals_path=vocals, background_path=background,
                               source_language="en", target_language="ru", total_duration=6.0,
                               speaker="Uncle_Fu", verbose=False, **kw)
        check("write_dub_cache returns manifest path", path is not None and path.exists(),
              str(path))
        check("per-unit wavs written",
              all((cache_dir / _unit_wav_name(i)).exists() for i in range(3)))
        check("stems copied", (cache_dir / "vocals.wav").exists() and (cache_dir / "background.wav").exists())
        loaded = load_manifest(cache_dir)
        check("manifest round-trips", loaded is not None and len(loaded["units"]) == 3)
        if loaded:
            wav, sr = sf.read(str(cache_dir / loaded["units"][2]["wav"]))
            check("unit audio round-trips (value + sr)",
                  sr == 16000 and abs(float(np.mean(wav)) - 0.3) < 1e-4,
                  f"sr={sr} mean={float(np.mean(wav)):.4f}")

        # Missing background (separation disabled) still writes a usable cache.
        cache_dir2 = Path(td) / "nosep.dubcache"
        kw_nb = make_inputs(n=2)
        p2 = write_dub_cache(cache_dir2, vocals_path=vocals, background_path=None,
                             source_language="en", target_language="ru", total_duration=4.0,
                             speaker="S", verbose=False, **kw_nb)
        m2 = load_manifest(cache_dir2)
        check("no-background cache written + loadable",
              p2 is not None and m2 is not None and m2["separated"] is False
              and not (cache_dir2 / "background.wav").exists())

        # A nonexistent stem path is tolerated (skipped, not fatal).
        cache_dir3 = Path(td) / "missing.dubcache"
        kw_m = make_inputs(n=1)
        p3 = write_dub_cache(cache_dir3, vocals_path=Path(td) / "does_not_exist.wav",
                             background_path=None, source_language="en", target_language="ru",
                             total_duration=2.0, speaker="S", verbose=False, **kw_m)
        check("missing stem tolerated", p3 is not None and load_manifest(cache_dir3) is not None)


def test_edit_hash_diff() -> None:
    """The core update-mode invariant: an edit moves exactly the hashes it should."""
    print("edit -> hash diff:")
    base_text, base_spk, base_slot = "Hello world", "Uncle_Fu", (1.0, 3.0)
    base = unit_hashes(base_text, base_spk, base_slot)
    base_rec = _record_hash(base)

    edited_text = unit_hashes("Hello there", base_spk, base_slot)
    check("text edit: text_hash + record_hash move, others hold",
          edited_text["text_hash"] != base["text_hash"]
          and edited_text["speaker_hash"] == base["speaker_hash"]
          and edited_text["slot_hash"] == base["slot_hash"]
          and _record_hash(edited_text) != base_rec)

    edited_spk = unit_hashes(base_text, "Lishu", base_slot)
    check("voice edit: speaker_hash + record_hash move, others hold",
          edited_spk["speaker_hash"] != base["speaker_hash"]
          and edited_spk["text_hash"] == base["text_hash"]
          and edited_spk["slot_hash"] == base["slot_hash"]
          and _record_hash(edited_spk) != base_rec)

    edited_slot = unit_hashes(base_text, base_spk, (1.0, 4.0))
    check("slot edit: slot_hash + record_hash move, others hold",
          edited_slot["slot_hash"] != base["slot_hash"]
          and edited_slot["text_hash"] == base["text_hash"]
          and edited_slot["speaker_hash"] == base["speaker_hash"]
          and _record_hash(edited_slot) != base_rec)

    check("no edit: record_hash stable", _record_hash(unit_hashes(base_text, base_spk, base_slot)) == base_rec)


def test_unit_cache_refs() -> None:
    print("unit_cache_refs:")
    refs = unit_cache_refs(3, "Hello", "Uncle_Fu", (1.0, 3.0), cache_rel="out.dubcache")
    h = unit_hashes("Hello", "Uncle_Fu", (1.0, 3.0))
    check("hashes match unit_hashes + record_hash",
          all(refs[k] == h[k] for k in h) and refs["record_hash"] == _record_hash(h),
          str(refs))
    check("audio pointer present with cache_rel",
          refs.get("audio") == f"out.dubcache/{_unit_wav_name(3)}", str(refs.get("audio")))
    refs2 = unit_cache_refs(3, "Hello", "Uncle_Fu", (1.0, 3.0), cache_rel=None)
    check("audio omitted without cache_rel", "audio" not in refs2, str(refs2))
    check("id is not part of refs (the sidecar writer owns id)", "id" not in refs2)

    # Mirrors the manifest for the same unit: same inputs -> same hashes.
    kw = make_inputs(n=4)
    m = build_manifest(vocals_path=Path("v.wav"), background_path=None,
                       source_language="en", target_language="ru", total_duration=8.0,
                       speaker="S", **kw)
    rec = m["units"][2]
    slot = (kw["chunk_ranges"][2][0], kw["chunk_ranges"][2][1])
    refs3 = unit_cache_refs(2, kw["translated"][2], rec["speaker"], slot, cache_rel="x.dubcache")
    check("sidecar refs mirror the manifest record hashes",
          all(refs3[k] == rec[k] for k in ("text_hash", "speaker_hash", "slot_hash", "record_hash")),
          f"{refs3} vs {rec}")


def test_sidecar_id() -> None:
    print("step_write_translated id:")
    import json
    from vtlib.output import step_write_translated
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "out.mkv"
        translated = ["one", "   ", "three"]  # the middle one is empty -> skipped
        chunk_ranges = [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)]
        step_write_translated(translated, chunk_ranges, out, "ru", False)
        data = json.loads((Path(td) / "out.translated.json").read_text())
        ids = [it["id"] for it in data["items"]]
        check("ids are kept-order indices, empties skipped", ids == [0, 2], str(ids))
        check("entries keep text + timing",
              data["items"][0]["text"] == "one" and data["items"][0]["start_time"] == 0.0
              and data["items"][1]["text"] == "three")


def test_sidecar_id_pin() -> None:
    # Update mode rewrites the sidecar with each unit's MANIFEST id pinned via `extra`,
    # so a sidecar rebuilt after deletions keeps stable ids instead of a fresh
    # positional 0,1,2 index that would mis-map the next --update against the cache.
    print("step_write_translated id pin (update mode):")
    import json
    from vtlib.output import step_write_translated
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "out.mkv"
        # Surviving units whose manifest ids are 0, 2, 5 (ids 1, 3, 4 were deleted).
        translated = ["alpha", "gamma", "delta"]
        chunk_ranges = [(0.0, 1.0), (2.0, 3.0), (5.0, 6.0)]
        extra = [{"id": 0, "speaker": "A"},
                 {"id": 2, "speaker": "B"},
                 {"id": 5, "speaker": "A"}]
        step_write_translated(translated, chunk_ranges, out, "ru", False, extra=extra)
        data = json.loads((Path(td) / "out.translated.json").read_text())
        ids = [it["id"] for it in data["items"]]
        check("pinned manifest ids survive deletions (not positional 0,1,2)",
              ids == [0, 2, 5], str(ids))
        check("text/timing still come from the positional entry, id is overridden",
              data["items"][1]["text"] == "gamma" and data["items"][1]["start_time"] == 2.0
              and data["items"][2]["id"] == 5)


def main() -> int:
    test_unit_hashes()
    test_build_manifest()
    test_write_and_load_roundtrip()
    test_edit_hash_diff()
    test_unit_cache_refs()
    test_sidecar_id()
    test_sidecar_id_pin()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED: {FAILURES}")
        return 1
    print("All dub-cache checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
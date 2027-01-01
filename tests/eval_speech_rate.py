#!/usr/bin/env python3
"""Evaluate a pipeline run on the speech-rate ramp video, tier by tier.

Reads the ground truth written by tests/make_speech_rate_video.py plus the
pipeline's outputs (sidecars + timestamped log) and reports, per speech-rate tier:

  source ASR   WER of the transcript vs the known script
  cues         number of dubbing cues, their length/duration, and whether cue
               boundaries fall at a sentence end, a clause end, or mid-clause
  translation  RU/EN length ratio, char budget vs actual, budget overruns,
               translation-QA outcomes
  placement    TTS natural length vs source window, required tempo, clamped
               chunks, seconds of dub audio overwritten by the next chunk
  dub ASR      (optional) Qwen3-ASR transcript of the dubbed track vs the text
               the pipeline meant to speak: word recall, tail recall, CER
  timing       wall-clock time per pipeline stage (from the log timestamps)

The log must carry "[HH:MM:SS] " prefixes, e.g.:
    (.venv/bin/python -u pipeline.py IN --output OUT --keep-temp; echo PIPELINE_EXIT=$?) 2>&1 \
      | perl -MPOSIX -ne 'BEGIN{$|=1} print strftime("[%H:%M:%S] ", localtime), $_' > run/pipeline.log

Usage:
    .venv/bin/python tests/eval_speech_rate.py --truth tests/test_speech_rate.truth.json \
        --run-dir tests/outputs/speech_rate [--temp-dir <pipeline temp dir>] [--no-asr] [--json report.json]

With --temp-dir (the run's --keep-temp directory) the Russian dub stem is rebuilt by
subtracting the blended original voice; the dub ASR then scores the dub itself instead
of the mix, and the dub-vs-bleed level and TTS edge silence are reported per tier.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TIER_PAD = 0.6  # half the inter-tier gap; assigns words/cues to the nearest tier

# ----------------------------------------------------------------------------- text utils
_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
         "fourteen fifteen sixteen seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _num_words(n: int) -> list[str]:
    if n < 20:
        return [_ONES[n]]
    if n < 100:
        t, o = divmod(n, 10)
        return [_TENS[t]] + ([_ONES[o]] if o else [])
    if n < 1000:
        h, r = divmod(n, 100)
        return [_ONES[h], "hundred"] + (["and"] + _num_words(r) if r else [])
    if n < 1_000_000:
        th, r = divmod(n, 1000)
        return _num_words(th) + ["thousand"] + (_num_words(r) if r else [])
    return [str(n)]


def norm_en(text: str) -> list[str]:
    text = text.lower().replace("’", "'").replace("-", " ")
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    out: list[str] = []
    for tok in re.sub(r"[^a-z0-9' ]+", " ", text).split():
        tok = tok.strip("'")
        if not tok:
            continue
        out.extend(_num_words(int(tok)) if tok.isdigit() else [tok])
    return out


def norm_ru(text: str) -> list[str]:
    text = text.lower().replace("ё", "е").replace("-", " ")
    return re.sub(r"[^0-9a-zа-я ]+", " ", text).split()


def ref_tokens_with_punct(text: str) -> list[tuple[str, str]]:
    """Tokenize the ground-truth script; tag each token with the boundary after it."""
    out: list[tuple[str, str]] = []
    for m in re.finditer(r"[A-Za-z0-9'’]+(?:-[A-Za-z0-9'’]+)*", text):
        after = text[m.end():m.end() + 2].lstrip()
        tag = "sentence" if after[:1] in (".", "!", "?") else "clause" if after[:1] in (",", ";", ":") else "none"
        toks = norm_en(m.group(0))
        for k, t in enumerate(toks):
            out.append((t, tag if k == len(toks) - 1 else "none"))
    return out


def align(ref: list[str], hyp: list[str]) -> tuple[int, list[tuple[int | None, int | None]]]:
    """Levenshtein alignment; returns (edit distance, [(ref_idx|None, hyp_idx|None), ...])."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        row, prev = d[i], d[i - 1]
        for j in range(1, m + 1):
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (ri != hyp[j - 1]))
    pairs: list[tuple[int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            pairs.append((i - 1, None)); i -= 1
        else:
            pairs.append((None, j - 1)); j -= 1
    pairs.reverse()
    return d[n][m], pairs


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def bag_recall(ref: list[str], hyp: list[str]) -> float:
    if not ref:
        return float("nan")
    rc, hc = Counter(ref), Counter(hyp)
    return sum(min(c, hc[w]) for w, c in rc.items()) / len(ref)


# ----------------------------------------------------------------------------- log parsing
TS_RE = re.compile(r"^\[(\d\d:\d\d:\d\d)\] (.*)$")


def parse_log(path: Path) -> dict:
    lines: list[tuple[datetime | None, str]] = []
    day = datetime(2000, 1, 1)
    last = None
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = TS_RE.match(raw)
        if not m:
            # Current pipeline logs are untimestamped ("[pipeline] ..."):
            # keep the text for the per-chunk parsers below; only stage
            # wall-clock (which needs timestamps) is unavailable from them.
            lines.append((None, raw))
            continue
        t = datetime.strptime(m.group(1), "%H:%M:%S").replace(year=2000)
        t = t.replace(month=day.month, day=day.day)
        if last and t < last - timedelta(hours=1):   # crossed midnight
            day += timedelta(days=1)
            t += timedelta(days=1)
        last = t
        lines.append((t, m.group(2)))

    milestones = [
        ("extract+separate", r"Stage 1: Extracting"),
        ("diarize", r"Performing speaker diarization"),
        ("asr", r"Transcribing audio \(Qwen3-ASR"),
        ("translate", r"Stage 2: Chunking"),
        ("speech_qa", r"Stage 3: Synthesizing"),
        ("track_qa", r"Stage 4: Assembling"),
        ("finalize", r"blended original audio|mixed the dub over the original soundtrack"),
        ("end", r"PIPELINE_EXIT=|Done\.|Temp dir removed|Keeping temp dir"),
    ]
    marks: dict[str, datetime] = {}
    for name, pat in milestones:
        for t, s in lines:
            if t is not None and re.search(pat, s):
                marks.setdefault(name, t)
                if name != "end":
                    break
        if name == "end":
            ends = [t for t, s in lines if t is not None and re.search(pat, s)]
            if ends:
                marks["end"] = ends[-1]
    order = [n for n, _ in milestones if n in marks]
    stage_s = {a: (marks[b] - marks[a]).total_seconds() for a, b in zip(order, order[1:])}
    timed = [t for t, _ in lines if t is not None]
    total_s = (timed[-1] - timed[0]).total_seconds() if timed else 0.0
    exit_code = None
    for _, s in lines:
        m = re.search(r"PIPELINE_EXIT=(\d+)", s)
        if m:
            exit_code = int(m.group(1))

    # Per-chunk translation outcomes.
    trans: dict[int, dict] = {}
    cur = None
    section = None
    speech_qa: dict[int, list[float]] = {}
    track_qa: dict[int, list[float]] = {}
    assembly: list[dict] = []
    segments: dict[int, tuple[float, float]] = {}
    for _, s in lines:
        if m := re.search(r"\[(\d+)/(\d+)\] source segment ([\d.]+)s -> ([\d.]+)s", s):
            segments[int(m.group(1))] = (float(m.group(3)), float(m.group(4)))
            continue
        if re.search(r"Translating \d+ chunk\(s\)", s):
            section = "translate"
        if m := re.search(r"\[(\d+)/(\d+)\] translating \((\d+) chars, budget (\d+)\)", s):
            cur = int(m.group(1))
            trans[cur] = {"src_chars": int(m.group(3)), "budget": int(m.group(4)), "rephrases": 0,
                          "still_over": False, "qa": [], "draft": None}
            section = "translate"
            continue
        # Current pipeline: per-chunk outcome lines, e.g. "[9/53] passes QA
        # (embedding 0.98)", "[10/53] reviewing translation ...",
        # "[10/53] 65 chars vs capacity 65: stretch", "condensing to <= 97".
        if m := re.search(r"\[(\d+)/(\d+)\] (?:passes QA|reviewing translation|"
                          r"\d+ chars vs capacity|violation\(s\) in draft)", s):
            cur = int(m.group(1))
            trans.setdefault(cur, {"src_chars": 0, "budget": 0, "rephrases": 0,
                                   "still_over": False, "qa": [], "draft": None})
            if "passes QA" in s:
                trans[cur]["qa"].append("pass")
            section = "translate"
            # Fall through: the section handling below records budget /
            # still_over for "chars vs capacity" and "condensing" lines.
        if re.search(r"Speech QA round \d+", s):
            section = "speech_qa"
        elif re.search(r"Track QA round \d+", s):
            section = "track_qa"
        if re.search(r"assembling \d+ chunk\(s\)", s):
            assembly = []
            continue
        if m := re.search(r"chunk (\d+): ([\d.]+)s -> ([\d.]+)s \(tempo x([\d.]+)( \(clamped\))?\)", s):
            assembly.append({"k": int(m.group(1)), "natural": float(m.group(2)),
                             "placed": float(m.group(3)), "tempo": float(m.group(4)),
                             "clamped": bool(m.group(5))})
            continue
        if section == "translate" and cur is not None:
            if m := re.search(r"(\d+) chars vs capacity ([\d.]+)", s):
                trans[cur]["budget"] = int(float(m.group(2)))
            elif m := re.search(r"condensing to <= (\d+) chars", s):
                trans[cur]["budget"] = int(m.group(1))
            if "suspect (window bleed)" in s or "condensing to <=" in s:
                trans[cur]["still_over"] = True
            if "line exceeds budget" in s:
                trans[cur]["rephrases"] += 1
            elif "still over budget" in s:
                trans[cur]["still_over"] = True
            elif re.search(r"condensed \d+ -> \d+ chars", s):
                trans[cur]["rephrases"] += 1
            elif re.search(r"QA pass \(", s):
                trans[cur]["qa"].append("pass")
            elif re.search(r"QA fail \(", s):
                trans[cur]["qa"].append("fail")
            elif "retry generated identical" in s or "retry produced the same text" in s:
                trans[cur]["qa"].append("identical")
            elif "kept best candidate" in s:
                trans[cur]["qa"].append("best")
        if section in ("speech_qa", "track_qa"):
            if m := re.search(r"\[chunk (\d+)/(\d+)\] round-trip similarity: ([\d.]+)", s):
                (speech_qa if section == "speech_qa" else track_qa).setdefault(
                    int(m.group(1)), []).append(float(m.group(3)))
            elif m := re.search(r"\[chunk (\d+)/(\d+)\] round-trip WER=[\d.]+% CER=[\d.]+% "
                                r"similarity=([\d.]+)", s):
                (speech_qa if section == "speech_qa" else track_qa).setdefault(
                    int(m.group(1)), []).append(float(m.group(3)))
    for v in trans.values():
        q = v["qa"]
        v["qa_outcome"] = ("pass" if "pass" in q else "best-of" if "best" in q
                           else "identical-retry" if "identical" in q
                           else "no-qa" if not q else "exhausted")
    return {"stage_s": stage_s, "total_s": total_s, "exit_code": exit_code, "translation": trans,
            "speech_qa": speech_qa, "track_qa": track_qa, "assembly": assembly, "segments": segments}


# ----------------------------------------------------------------------------- dub ASR
def extract_dub_track(mkv: Path, out_wav: Path) -> None:
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                            "stream=index:stream_tags=language", "-of", "json", str(mkv)],
                           capture_output=True, text=True, check=True)
    streams = json.loads(probe.stdout)["streams"]
    pick = next((s for s in streams if s.get("tags", {}).get("language") == "rus"), streams[-1])
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(mkv), "-map",
                    f"0:{pick['index']}", "-ac", "1", "-ar", "16000", str(out_wav)], check=True)


def reconstruct_dub_stem(temp_dir: Path, spans: list[tuple[float, float]], volume: float,
                         out_wav: Path) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Undo the pipeline's blend to get the Russian dub alone.

    translated.wav = G * (dub + volume * original_voice), where original_voice is the
    Demucs vocals stem (or the extracted audio when separation was off), resampled the
    same way blend_original_track does, and G is the loudness-normalization gain. G is
    estimated by least squares over regions where no dub chunk is placed (dub == 0).
    Returns (dub, bleed, sr, G) with both stems at the final output scale.
    """
    import scipy.signal
    import soundfile as sf

    mix, sr = sf.read(str(temp_dir / "translated.wav"), dtype="float32")
    src = temp_dir / "separated" / "vocals.wav"
    if not src.exists():
        src = temp_dir / "audio.wav"
    orig, osr = sf.read(str(src), dtype="float32", always_2d=False)
    if orig.ndim > 1:
        orig = orig.mean(axis=1)
    if osr != sr:
        orig = scipy.signal.resample(orig, int(round(len(orig) * sr / osr))).astype(np.float32)
    bleed = np.zeros_like(mix)
    n = min(len(mix), len(orig))
    bleed[:n] = volume * orig[:n]
    mask = np.ones(len(mix), dtype=bool)
    for a, b in spans:
        mask[max(0, int(a * sr)): int(b * sr)] = False
    g = float(mix[mask] @ bleed[mask] / max(1e-12, float(bleed[mask] @ bleed[mask])))
    dub = mix - g * bleed
    sf.write(str(out_wav), dub, sr, subtype="FLOAT")
    return dub, g * bleed, sr, g


def active_db(x: np.ndarray, sr: int) -> float:
    """RMS level (dBFS) over 50 ms frames within 30 dB of the loudest frame (speech-active)."""
    f = int(0.05 * sr)
    m = len(x) // f * f
    if m == 0:
        return float("-inf")
    e = (x[:m].reshape(-1, f) ** 2).mean(axis=1)
    e = e[e > e.max() * 1e-3]
    return float(10 * np.log10(e.mean() + 1e-20))


def edge_silence(x: np.ndarray, sr: int) -> tuple[float, float]:
    """(leading, trailing) silence in seconds: 10 ms frames more than 35 dB below the peak frame."""
    f = int(0.01 * sr)
    m = len(x) // f * f
    if m == 0:
        return 0.0, 0.0
    e = (x[:m].reshape(-1, f) ** 2).mean(axis=1)
    act = np.flatnonzero(e > max(e.max() * 10 ** (-35 / 10), 1e-9))
    if act.size == 0:
        return len(x) / sr, 0.0
    return act[0] * f / sr, (len(e) - 1 - act[-1]) * f / sr


def run_dub_asr(wav_path: Path, windows: list[tuple[float, float]]) -> list[str]:
    import soundfile as sf
    import torch
    from qwen_asr import Qwen3ASRModel
    from vtlib.config import ASR_MODEL_PATH

    wav, sr = sf.read(str(wav_path), dtype="float32")
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    model = Qwen3ASRModel.from_pretrained(str(ASR_MODEL_PATH), device_map=device, dtype=dtype)
    out = []
    for a, b in windows:
        seg = wav[max(0, int(a * sr)): min(len(wav), int(b * sr))]
        if len(seg) < int(0.2 * sr):
            out.append("")
            continue
        res = model.transcribe((seg, sr), language="Russian")
        out.append((res[0].text or "").strip() if res else "")
    del model
    return out


def _dry_dub_stem(run: Path, stem: str) -> Path | None:
    """The dry dub stem sidecar next to the output (``<stem>.dub.wav``), if written.

    Both pipeline.py and tests/test_full_pipeline.py park the level-matched
    dub stem (no original-voice bed) beside the output; preferring it over
    the blended mix keeps the blended voice out of the dub ASR windows.
    """
    candidate = run / f"{stem}.dub.wav"
    return candidate if candidate.is_file() and candidate.stat().st_size > 0 else None


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--truth", type=Path, default=ROOT / "tests" / "test_speech_rate.truth.json")
    ap.add_argument("--run-dir", type=Path, default=ROOT / "tests" / "outputs" / "speech_rate")
    ap.add_argument("--stem", default="test_speech_rate.translated")
    ap.add_argument("--log", type=Path, default=None, help="default: <run-dir>/pipeline.log")
    ap.add_argument("--max-tempo-shift", type=float, default=0.30,
                    help="Allowed tempo shift of the run being scored (default 0.30: the "
                         "pipeline's tempo matching is on by default; pass 0 for "
                         "--no-tempo-match runs)")
    ap.add_argument("--no-asr", action="store_true", help="skip transcribing the dubbed track")
    ap.add_argument("--temp-dir", type=Path, default=None,
                    help="pipeline temp dir (run with --keep-temp): rebuild the Russian dub stem "
                         "without the blended original voice, measure dub vs bleed level, and "
                         "run the dub ASR on the clean stem")
    ap.add_argument("--original-volume", type=float, default=30.0,
                    help="the pipeline's --original-volume (percent) used for the run")
    ap.add_argument("--json", type=Path, default=None, help="default: <run-dir>/speech_rate_report.json")
    args = ap.parse_args()

    from vtlib.config import SUBTITLE_LINE_MAX_CHARS
    from vtlib.text import split_text_for_subtitles, _char_budget

    truth = json.loads(args.truth.read_text(encoding="utf-8"))
    tiers = truth["tiers"]
    run = args.run_dir
    stamps = json.loads((run / f"{args.stem}.timestamps.json").read_text(encoding="utf-8"))
    trans_items = json.loads((run / f"{args.stem}.translated.json").read_text(encoding="utf-8"))["items"]
    log = parse_log(args.log or run / "pipeline.log")
    # Untimestamped pipeline logs carry no stage wall-clock; prefer the
    # stage-timings sidecar the pipeline writes next to the output.
    timings_path = run / f"{args.stem}.stage-timings.json"
    if timings_path.exists():
        try:
            timings = json.loads(timings_path.read_text(encoding="utf-8"))["stages"]
            log["stage_s"] = {k: float(v) for k, v in timings.items() if k != "total"}
            log["total_s"] = float(timings.get("total", 0.0))
        except (OSError, ValueError, KeyError):
            pass

    def tier_of(t: float) -> int | None:
        for x in tiers:
            if x["start_s"] - TIER_PAD <= t < x["end_s"] + TIER_PAD:
                return x["index"]
        return None

    # --- source ASR vs truth -------------------------------------------------
    raw_items = stamps["items"]
    keep = [k for k, it in enumerate(raw_items) if it["text"].strip()]
    items = [(raw_items[k]["text"].strip(), raw_items[k]["start_time"], raw_items[k]["end_time"]) for k in keep]
    pos_of = {k: n for n, k in enumerate(keep)}   # aligner item index -> position in `items`
    item_tier = [tier_of(0.5 * (s + e)) for _, s, e in items]
    item_ref_tag: list[str] = ["none"] * len(items)
    per_tier: dict[int, dict] = {x["index"]: {"name": x["name"], "wpm": x["measured_wpm"]} for x in tiers}
    for x in tiers:
        ti = x["index"]
        ref = ref_tokens_with_punct(x["text"])
        hyp_tokens: list[str] = []
        owner: list[int] = []
        for gi, (w, _, _) in enumerate(items):
            if item_tier[gi] == ti:
                for tok in norm_en(w):
                    hyp_tokens.append(tok)
                    owner.append(gi)
        dist, pairs = align([t for t, _ in ref], hyp_tokens)
        subs = sum(1 for r, h in pairs if r is not None and h is not None and ref[r][0] != hyp_tokens[h])
        dels = sum(1 for r, h in pairs if h is None)
        ins = sum(1 for r, h in pairs if r is None)
        errors = [(ref[r][0] if r is not None else "-", hyp_tokens[h] if h is not None else "-")
                  for r, h in pairs if r is None or h is None or ref[r][0] != hyp_tokens[h]]
        last_ref = None
        for r, h in pairs:
            if r is not None:
                last_ref = r
            if h is not None and last_ref is not None:
                item_ref_tag[owner[h]] = ref[last_ref][1] if r is not None else "none"
        per_tier[ti].update({"asr_wer": dist / max(1, len(ref)), "asr_sub": subs, "asr_del": dels,
                             "asr_ins": ins, "ref_words": len(ref), "asr_errors": errors[:12]})

    # --- dubbing units / cues ---------------------------------------------------
    # Unit-format sidecars (pipeline with sentence units) carry the source text, the
    # aligner word range and the placement of each unit; older runs are rebuilt from
    # the subtitle-cue splitter and the log, exactly as that pipeline did.
    unit_mode = bool(trans_items) and "source" in trans_items[0]
    cue_rows = []
    if unit_mode:
        index_of = {round(s, 2): i for i, (s, _) in log["segments"].items()}
        for k, it in enumerate(trans_items, 1):
            ci = index_of.get(round(it["start_time"], 2), k)
            tinfo = log["translation"].get(ci, {})
            last = pos_of.get(it["words"][1], -1) if it.get("words") else -1
            cue_rows.append({
                "cue": ci, "start": it["start_time"], "end": it["end_time"],
                "dur": it["end_time"] - it["start_time"], "src": it["source"],
                "src_chars": len(it["source"]), "tier": tier_of(it["start_time"]),
                "boundary": item_ref_tag[last] if 0 <= last < len(items) else "none",
                "ru": it["text"], "ru_chars": len(it["text"]),
                # parse_log only records budgets on suspect/stretch/condensing
                # lines; fit chunks would otherwise carry budget=0 and read as
                # ~100% over-budget. Fall back to the slot capacity.
                "budget": tinfo.get("budget") or _char_budget(it["end_time"] - it["start_time"], "Russian"),
                "rephrases": tinfo.get("rephrases", 0), "still_over": tinfo.get("still_over", False),
                "qa_outcome": tinfo.get("qa_outcome"),
                "speech_qa": log["speech_qa"].get(ci), "track_qa": None,
                "dub_start": it["dub_start"], "dub_end": it["dub_end"], "speed": it["speed"],
                "natural": it["natural_s"], "drift": it["drift_s"], "fast": it["fast_pace"],
                "condensed": it["condensed"],
            })
    else:
        cues = split_text_for_subtitles(stamps["text"], [(w, s, e) for w, s, e in items],
                                        2 * SUBTITLE_LINE_MAX_CHARS)
        pos = 0
        by_start = {round(it["start_time"], 3): it for it in trans_items}
        for ci, (text, start, end) in enumerate(cues, 1):
            n_words = len(text.split())
            last_item = pos + n_words - 1
            pos += n_words
            tr = by_start.get(round(start, 3))
            tinfo = log["translation"].get(ci, {})
            cue_rows.append({
                "cue": ci, "start": start, "end": end, "dur": end - start, "src": text,
                "src_chars": len(text), "tier": tier_of(start),
                "boundary": item_ref_tag[last_item] if 0 <= last_item < len(items) else "none",
                "ru": tr["text"] if tr else None, "ru_chars": len(tr["text"]) if tr else 0,
                "budget": _char_budget(end - start, "Russian"),
                "rephrases": tinfo.get("rephrases", 0), "still_over": tinfo.get("still_over", False),
                "qa_outcome": tinfo.get("qa_outcome"),
                "speech_qa": log["speech_qa"].get(ci), "track_qa": None,
                "drift": 0.0, "fast": False, "condensed": 0,
            })

    # --- placement ------------------------------------------------------------------
    # need = natural length / slot (time until the next unit starts) for every run;
    # truncated = audio overwritten by the next unit or past the end of the media.
    placed_rows = [r for r in cue_rows if r["ru"]]
    asm = {a["k"]: a for a in log["assembly"]}
    total = truth["duration_s"]
    for k, r in enumerate(placed_rows, 1):
        r["track_qa"] = log["track_qa"].get(k)
        nxt = placed_rows[k]["start"] if k < len(placed_rows) else total
        r["slot"] = nxt - r["start"]
        if unit_mode:
            r["placed"] = r["dub_end"] - r["dub_start"]
            next_dub = placed_rows[k]["dub_start"] if k < len(placed_rows) else total
            r["truncated"] = max(0.0, r["dub_end"] - next_dub) + max(0.0, r["dub_end"] - total) * (k == len(placed_rows))
            r["overrun"] = r["dub_end"] - r["end"]
        else:
            a = asm.get(k)
            r["natural"] = a["natural"] if a else r["dur"]
            r["placed"] = a["placed"] if a else r["dur"]
            r["speed"] = r["natural"] / r["placed"] if r["placed"] > 0 else 1.0
            r["dub_start"], r["dub_end"] = r["start"], r["start"] + r["placed"]
            r["truncated"] = max(0.0, r["placed"] - r["slot"])
            r["overrun"] = r["placed"] - r["dur"]
        r["req_tempo"] = r["natural"] / max(0.25, r["slot"])
        r["clamped"] = r["req_tempo"] > 1 + args.max_tempo_shift
        r["tts_cps"] = r["ru_chars"] / r["natural"] if r["natural"] > 0 else None

    # --- dub ASR ---------------------------------------------------------------
    # Prefer a dry dub stem over the blended mix: the mix contains the ducked
    # original voice, which at fast tempos derails whole-tier ASR windows
    # (tier recall collapsed to 1% while per-chunk recall stayed 54%).
    dub_stem = _dry_dub_stem(run, args.stem)
    dub_source = "mix (dub + blended original voice)"
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "dub.wav"
        if args.temp_dir and (args.temp_dir / "dub.wav").exists() and (args.temp_dir / "bed.wav").exists():
            import soundfile as sf
            # The pipeline wrote the stems itself (--keep-temp): exact, no reconstruction.
            dub, ssr = sf.read(str(args.temp_dir / "dub.wav"), dtype="float32")
            bleed, _ = sf.read(str(args.temp_dir / "bed.wav"), dtype="float32")
            sf.write(str(wav), dub, ssr, subtype="FLOAT")
            dub_source = "dub stem written by the pipeline (temp dir dub.wav; bed = everything under it)"
        elif args.temp_dir:
            spans = [(r["start"], r["start"] + min(r["placed"], r["slot"]) + 0.15) for r in placed_rows]
            dub, bleed, ssr, gain = reconstruct_dub_stem(args.temp_dir, spans, args.original_volume / 100.0, wav)
            dub_source = f"reconstructed dub stem (bleed removed, gain {20 * np.log10(gain):+.2f} dB)"
        elif dub_stem is not None:
            import shutil
            shutil.copyfile(dub_stem, wav)
            dub_source = f"dry dub stem sidecar ({dub_stem.name})"
        if args.temp_dir:
            for x in tiers:
                a, b = int(x["start_s"] * ssr), int(x["end_s"] * ssr)
                per_tier[x["index"]]["dub_minus_bleed_db"] = active_db(dub[a:b], ssr) - active_db(bleed[a:b], ssr)
            for r in placed_rows:
                a = int(r["dub_start"] * ssr)
                b = int((r["dub_end"] if unit_mode else r["dub_start"] + min(r["placed"], r["slot"])) * ssr)
                r["lead_sil"], r["tail_sil"] = edge_silence(dub[a:b], ssr)
        elif dub_stem is not None:
            pass  # dry stem sidecar already copied to wav above
        elif not args.no_asr:
            extract_dub_track(run / f"{args.stem}.mkv", wav)
        if not args.no_asr:
            tier_windows = [(x["start_s"] - 0.3, x["end_s"] + 1.5) for x in tiers]
            chunk_windows = [(r["dub_start"], min(r["dub_end"], r["dub_start"] + r["slot"]) + 0.2)
                             if not unit_mode else (r["dub_start"], r["dub_end"] + 0.2) for r in placed_rows]
            heard = run_dub_asr(wav, tier_windows + chunk_windows)
    if not args.no_asr:
        for x, h in zip(tiers, heard[:len(tiers)]):
            ref_text = " ".join(r["ru"] for r in placed_rows if r["tier"] == x["index"])
            ref, hyp = norm_ru(ref_text), norm_ru(h)
            per_tier[x["index"]].update({
                "dub_heard": h, "dub_recall": bag_recall(ref, hyp),
                "dub_cer": edit_distance(" ".join(ref), " ".join(hyp)) / max(1, len(" ".join(ref))),
            })
        for r, h in zip(placed_rows, heard[len(tiers):]):
            ref, hyp = norm_ru(r["ru"]), norm_ru(h)
            r["dub_heard"] = h
            r["dub_recall"] = bag_recall(ref, hyp)
            r["dub_tail_recall"] = bag_recall(ref[-3:], hyp)

    # --- aggregate per tier ---------------------------------------------------------
    shift = args.max_tempo_shift
    for x in tiers:
        ti = x["index"]
        rows = [r for r in cue_rows if r["tier"] == ti]
        prow = [r for r in placed_rows if r["tier"] == ti]
        b = Counter(r["boundary"] for r in rows)
        n = max(1, len(rows))
        qa = Counter(r["qa_outcome"] for r in rows)
        sum_dur = sum(r["dur"] for r in rows) or 1.0
        pt = per_tier[ti]
        pt.update({
            "cues": len(rows),
            "cue_mean_s": float(np.mean([r["dur"] for r in rows])) if rows else 0.0,
            "cue_mean_src_chars": float(np.mean([r["src_chars"] for r in rows])) if rows else 0.0,
            "boundary_sentence": b["sentence"] / n, "boundary_clause": b["clause"] / n,
            "boundary_mid": b["none"] / n,
            "src_cps": sum(r["src_chars"] for r in rows) / sum_dur,
            "ru_cps_needed": sum(r["ru_chars"] for r in rows) / sum_dur,
            "ru_en_ratio": sum(r["ru_chars"] for r in rows) / max(1, sum(r["src_chars"] for r in rows)),
            "over_budget": sum(1 for r in rows if r["ru_chars"] > r["budget"]) / n,
            "rephrased": sum(1 for r in rows if r["rephrases"]) / n,
            "qa": dict(qa),
            "speech_qa_fail_r1": sum(1 for r in rows if r["speech_qa"] and r["speech_qa"][0] < 0.60) / n,
            "track_qa_fail_r1": sum(1 for r in prow if r["track_qa"] and r["track_qa"][0] < 0.60) / max(1, len(prow)),
            "req_tempo_mean": float(np.mean([r["req_tempo"] for r in prow])) if prow else 0.0,
            "req_tempo_max": float(np.max([r["req_tempo"] for r in prow])) if prow else 0.0,
            "clamped_fast": sum(1 for r in prow if r["req_tempo"] > 1 + shift) / max(1, len(prow)),
            "clamped_slow": sum(1 for r in prow if r["req_tempo"] < 1 - shift) / max(1, len(prow)),
            "truncated_chunks": sum(1 for r in prow if r["truncated"] > 0.05),
            "truncated_s": sum(r["truncated"] for r in prow),
            "truncated_frac": sum(r["truncated"] for r in prow) / max(1e-9, sum(r["placed"] for r in prow)),
            "overrun_mean_s": float(np.mean([r["overrun"] for r in prow])) if prow else 0.0,
            "tts_cps": float(np.median([r["tts_cps"] for r in prow if r["tts_cps"]])) if prow else 0.0,
            "speed_mean": float(np.mean([r["speed"] for r in prow])) if prow else 0.0,
            "speed_max": float(np.max([r["speed"] for r in prow])) if prow else 0.0,
            "fast_share": sum(1 for r in prow if r.get("fast")) / max(1, len(prow)),
            "condensed_share": sum(1 for r in prow if r.get("condensed")) / max(1, len(prow)),
            "drift_mean": float(np.mean([r.get("drift", 0.0) for r in prow])) if prow else 0.0,
            "drift_max": float(np.max([r.get("drift", 0.0) for r in prow])) if prow else 0.0,
        })
        if args.temp_dir and prow:
            pt["lead_sil_mean_s"] = float(np.mean([r["lead_sil"] for r in prow]))
            pt["tail_sil_mean_s"] = float(np.mean([r["tail_sil"] for r in prow if r["truncated"] <= 0.05] or [0.0]))
        if not args.no_asr:
            pt["chunk_dub_recall"] = float(np.nanmean([r["dub_recall"] for r in prow])) if prow else float("nan")
            tr_rows = [r for r in prow if r["truncated"] > 0.05]
            pt["tail_recall_truncated"] = (float(np.nanmean([r["dub_tail_recall"] for r in tr_rows]))
                                           if tr_rows else float("nan"))
            ok_rows = [r for r in prow if r["truncated"] <= 0.05]
            pt["tail_recall_intact"] = (float(np.nanmean([r["dub_tail_recall"] for r in ok_rows]))
                                        if ok_rows else float("nan"))

    # --- print -------------------------------------------------------------------------
    cols = [
        ("wpm", "wpm", "{:.0f}"), ("ASR WER", "asr_wer", "{:.1%}"), ("cues", "cues", "{}"),
        ("cue s", "cue_mean_s", "{:.1f}"), ("EN c/s", "src_cps", "{:.1f}"),
        ("mid-clause cut", "boundary_mid", "{:.0%}"), ("sent. end", "boundary_sentence", "{:.0%}"),
        ("RU/EN", "ru_en_ratio", "{:.2f}"), ("RU c/s need", "ru_cps_needed", "{:.1f}"),
        ("over budget", "over_budget", "{:.0%}"), ("need (slot)", "req_tempo_mean", "x{:.2f}"),
        ("max need", "req_tempo_max", "x{:.2f}"), ("need > cap", "clamped_fast", "{:.0%}"),
        ("fast pace", "fast_share", "{:.0%}"), ("condensed", "condensed_share", "{:.0%}"),
        ("speed applied", "speed_mean", "x{:.2f}"), ("max speed", "speed_max", "x{:.2f}"),
        ("drift max s", "drift_max", "{:.2f}"),
        ("trunc chunks", "truncated_chunks", "{}"), ("trunc s", "truncated_s", "{:.1f}"),
        ("trunc %", "truncated_frac", "{:.0%}"),
    ]
    if args.temp_dir:
        cols += [("dub-bleed dB", "dub_minus_bleed_db", "{:+.1f}"), ("lead sil s", "lead_sil_mean_s", "{:.2f}"),
                 ("tail sil s", "tail_sil_mean_s", "{:.2f}")]
    if not args.no_asr:
        # Per-chunk recall (short windows) is the robust number; whole-tier windows can
        # derail ASR on dense passages, especially on the mix.
        cols += [("chunk recall", "chunk_dub_recall", "{:.0%}"),
                 ("tier recall", "dub_recall", "{:.0%}"), ("tier CER", "dub_cer", "{:.0%}"),
                 ("tail rec trunc", "tail_recall_truncated", "{:.0%}"),
                 ("tail rec ok", "tail_recall_intact", "{:.0%}")]
    print(f"{'metric':>16} | " + " | ".join(f"{per_tier[x['index']]['name']:>14}" for x in tiers))
    for label, key, fmt in cols:
        vals = []
        for x in tiers:
            v = per_tier[x["index"]].get(key)
            vals.append(f"{fmt.format(v):>14}" if v is not None and not (isinstance(v, float) and np.isnan(v)) else f"{'-':>14}")
        print(f"{label:>16} | " + " | ".join(vals))
    if not args.no_asr:
        print(f"\nDub ASR measured on: {dub_source}")
    print("\nTranslation QA outcome per tier:")
    for x in tiers:
        print(f"  {x['name']:>15}: {per_tier[x['index']]['qa']}")
    print("\nStage wall-clock (s):", {k: round(v) for k, v in log["stage_s"].items()},
          "| total:", round(log["total_s"]), "| exit:", log["exit_code"])

    report = {"truth": str(args.truth), "run_dir": str(run), "dub_asr_source": dub_source, "tiers": per_tier,
              "stage_s": log["stage_s"], "total_s": log["total_s"], "exit_code": log["exit_code"],
              "cues": cue_rows}
    out_json = args.json or run / "speech_rate_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"\nWrote {out_json}")

    # Hard gates: the eval must fail, not just report, when the run lost content
    # or the dub ASR cannot hear it back. (Quality warnings beyond these stay
    # report-only so a single slow tier does not mask a usable run.)
    failures: list[str] = []
    if log["exit_code"] not in (None, 0):
        failures.append(f"pipeline exit code {log['exit_code']}")
    for ti, pt in sorted(per_tier.items()):
        if pt.get("truncated_chunks"):
            failures.append(f"tier {ti} ({pt['name']}): {pt['truncated_chunks']} "
                            f"truncated chunk(s), {pt.get('truncated_s', 0):.1f}s cut off")
        if not args.no_asr:
            if pt.get("dub_cer") is not None and pt["dub_cer"] > 0.30:
                failures.append(f"tier {ti} ({pt['name']}): dub CER {pt['dub_cer']:.0%} > 30%")
            if pt.get("dub_recall") is not None and pt["dub_recall"] < 0.70:
                failures.append(f"tier {ti} ({pt['name']}): dub recall {pt['dub_recall']:.0%} < 70%")
    if failures:
        print("\nEVAL FAILED:")
        for f in failures:
            print(f"  - {f}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

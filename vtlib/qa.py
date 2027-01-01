"""Qa module: synthesize, verify (ASR round-trip) and fit dub units; verify the track."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .config import (SPEECH_QA_MAX_ATTEMPTS, SPEECH_QA_MIN_SIMILARITY, DEFAULT_MAX_NEW_TOKENS_TRANSLATE,
                     FINAL_QA_MAX_ATTEMPTS, TEMPO_MAX_SHIFT, FIT_COMFORT_SPEED, FIT_MAX_ROUNDS,
                     FAST_PACE_INSTRUCT, QUESTION_INSTRUCT, FINAL_TRACK_MIN_COVERAGE,
                     FINAL_TRACK_MIN_SIMILARITY, FINAL_TRACK_UNIT_MIN_COVERAGE,
                     SPEECH_QA_MAX_WER, SPEECH_QA_MAX_CER, QA_RETRY_TEMPERATURE, QA_RETRY_TOP_P)
from .util import log
from .translate import (_load_translation_model, _generate_batch,
                        _retry_translation_messages, _translation_violations)
from .tts import _load_tts_model, synthesize_units
from .asr import _load_asr_model, _transcribe_audio, _transcribe_batch, _fix_chunk_glue
from .text import _text_similarity, _qa_metrics, _word_tokens


def _qa_passes(metrics: dict | None) -> bool:
    """True when an ASR round-trip meets the WER/CER ceilings (unverified = fail)."""
    return bool(metrics) and metrics["wer"] <= SPEECH_QA_MAX_WER \
        and metrics["cer"] <= SPEECH_QA_MAX_CER


def _release() -> None:
    """Collect dropped models and empty the device cache.

    Models are loaded one at a time: callers `del` their own model variables first
    (a `del` inside a helper would only drop the helper's reference), then call this
    so the next model has the memory.
    """
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def step_speech_qa(translated: list[str], source_chunks: list[str],
                   langs: tuple[str, str], speaker: str, ref_audio: str | None,
                   translate_model_path: Path, asr_model_path: Path,
                   tts_model_paths: tuple[Path, Path], device: str, dtype,
                   verbose: bool, brief: str = "",
                   slots: list[float] | None = None, verify: bool = True,
                   fast_instruct: str | None = FAST_PACE_INSTRUCT, phrase_level: bool = True,
                   max_tempo_shift: float = TEMPO_MAX_SHIFT,
                   unit_speakers: list[str] | None = None,
                   asr_model=None,
                   ref_text: str | None = None,
                   steady_delivery: bool = False,
                   ) -> tuple[list[str], list[tuple[np.ndarray, int]], list[int], list[dict]]:
    """Synthesize each unit, verify it, and fit it into its time slot; retry what fails.

    Round 1 synthesizes every unit (batched). With `slots` (seconds available per
    unit, i.e. until the next unit starts), a unit that would need more than
    FIT_COMFORT_SPEED is re-synthesized right away with the fast-pace instruction
    (named speakers only). Clone units over comfort get a plain re-rendition
    instead: the voice-clone path takes no instruction, so fidelity is preserved
    and placement tempo handles the residual overflow. With `verify`, every unit
    is transcribed back with ASR and scored against its text.

    Then the translator fixes what failed: misheard units are re-translated with
    feedback (meaning-focused - never a length demand). Units too long at the max
    speed-up are NOT rewritten: placement speeds them up (up to 1 + max_tempo_shift)
    and pushes them if needed, while units shorter than their slot simply pause -
    length is a timing problem, not a translation problem. Later rounds redo only
    the misheard units, up to FIT_MAX_ROUNDS times. Every unit ends with its best
    version: heard correctly first, then fitting its slot, then the least overflow.

    `unit_speakers`, when given (named-speaker mode), assigns a TTS voice per unit
    (one voice per diarized speaker). Source lines that are questions get a
    neutral-but-rising delivery (config.QUESTION_INSTRUCT) unless they are being
    sped up to fit. Each unit's measured phrase spans (the boundaries phrase-level
    synthesis actually used) are carried in the returned meta as "phrases" for
    subtitle cue alignment.

    Models are loaded one at a time and freed before the next is needed (MPS memory)
    - except the ASR model: `asr_model`, when given, is a model the caller already
    loaded (shared across the QA stages); it is used for the round-trip and never
    freed here (the caller owns it). Without it, one is loaded and freed per round.

    Returns (texts, audios, kept_indices, meta): units that produced no audio are
    dropped, so kept_indices maps the returned lists back to the input positions;
    meta[k] describes returned unit k: {"fast", "natural", "condensed", "wer", "cer",
    "similarity", "verified", "phrases"}. `wer`/`cer`/`similarity` are the ASR
    round-trip evidence for the kept version (None when verification did not run).
    """
    source_lang, target_lang = langs
    n = len(translated)
    max_speedup = 1.0 + max(0.0, max_tempo_shift)
    comfort = min(FIT_COMFORT_SPEED, max_speedup)   # above this, try the fast pace
    clone = str(speaker).strip().lower() == "clone"
    can_fast = bool(slots) and bool(fast_instruct) and not clone
    # The voice-clone path (generate_voice_clone) takes no instruct parameter,
    # so a fast-pace instruction would be silently dropped for Clone. Instead,
    # Clone units over comfort get a plain re-rendition (fidelity preserved);
    # placement tempo handles any residual overflow.
    clone_rerender = clone and bool(slots)

    def _instruct_for(i: int, fast: bool) -> str:
        """Fast-pace instruction wins for fit; questions get rising intonation.

        With `steady_delivery` every non-fast unit gets the same (empty ->
        neutral) delivery, so neighbouring units stop flipping between
        question-rise and flat readings."""
        if fast:
            return fast_instruct or ""
        if steady_delivery:
            return ""
        src = source_chunks[i].rstrip() if i < len(source_chunks) else ""
        return QUESTION_INSTRUCT if src.endswith(("?", "？")) else ""

    cur_text: list[str] = list(translated)
    cur_audio: list[tuple[np.ndarray, int] | None] = [None] * n
    cur_fast = [False] * n
    cur_phrases: list[list | None] = [None] * n
    heard = [""] * n
    condensed = [0] * n
    # Best version per unit: (key, text, audio, fast, metrics, condensed, phrases)
    best: list[tuple | None] = [None] * n
    rounds = (1 + FIT_MAX_ROUNDS) if slots else (SPEECH_QA_MAX_ATTEMPTS if verify else 1)
    todo = [i for i in range(n) if cur_text[i].strip()]

    def dur(i: int) -> float:
        return len(cur_audio[i][0]) / cur_audio[i][1] if cur_audio[i] is not None else 0.0

    def need(i: int) -> float:
        """Speed-up the unit would need to fit its slot (1.0 when no slots are given)."""
        return dur(i) / max(0.25, slots[i]) if slots else 1.0

    for attempt in range(1, rounds + 1):
        what = ("synthesizing + verifying" if verify else "synthesizing") + (" + fitting" if slots else "")
        log(f"Speech QA round {attempt}/{rounds}: {what} {len(todo)} unit(s) ...", verbose)

        # 1) Synthesize the pending units (TTS model, then free it).
        tts_model = _load_tts_model(tts_model_paths[0], tts_model_paths[1], speaker, device, dtype, verbose)
        if tts_model is None:
            log("  WARNING: TTS model failed to load — skipping speech QA", verbose)
            break
        try:
            ph: list = [None] * len(todo)
            results = synthesize_units(tts_model, [cur_text[i] for i in todo], speaker, target_lang,
                                       ref_audio, instructs=[_instruct_for(i, cur_fast[i]) for i in todo],
                                       phrase_level=phrase_level, verbose=verbose,
                                       speakers=[unit_speakers[i] for i in todo] if unit_speakers else None,
                                       phrase_timings=ph, ref_text=ref_text)
            for i, res, p in zip(todo, results, ph):
                cur_audio[i] = res
                if res is not None:
                    cur_phrases[i] = p
            fast_tried: set[int] = set()
            if can_fast:
                refast = [i for i in todo
                          if cur_audio[i] is not None and not cur_fast[i] and need(i) > comfort]
                if refast:
                    fast_tried = set(refast)
                    log(f"  {len(refast)} unit(s) need more than x{comfort:.2f} to fit: "
                        "re-synthesizing at a fast pace ...", verbose)
                    ph2: list = [None] * len(refast)
                    results = synthesize_units(tts_model, [cur_text[i] for i in refast], speaker,
                                                target_lang, ref_audio, instructs=[fast_instruct] * len(refast),
                                                phrase_level=phrase_level, verbose=verbose,
                                                speakers=[unit_speakers[i] for i in refast] if unit_speakers else None,
                                                phrase_timings=ph2, ref_text=ref_text)
                    for i, res, p in zip(refast, results, ph2):
                        if res is not None and len(res[0]) / res[1] < dur(i):
                            cur_audio[i] = res
                            cur_fast[i] = True
                            cur_phrases[i] = p
            elif clone_rerender:
                rerender = [i for i in todo
                            if cur_audio[i] is not None and need(i) > comfort]
                if rerender:
                    log(f"  {len(rerender)} Clone unit(s) need more than x{comfort:.2f} to fit: "
                        "the voice-clone path has no fast-pace instruction, so "
                        "re-rendering (clone fidelity preserved); placement tempo "
                        "handles any residual overflow ...", verbose)
                    ph2: list = [None] * len(rerender)
                    results = synthesize_units(tts_model, [cur_text[i] for i in rerender], speaker,
                                                target_lang, ref_audio,
                                                instructs=[_instruct_for(i, False) for i in rerender],
                                                phrase_level=phrase_level, verbose=verbose,
                                                speakers=[unit_speakers[i] for i in rerender] if unit_speakers else None,
                                                phrase_timings=ph2, ref_text=ref_text)
                    for i, res, p in zip(rerender, results, ph2):
                        if res is not None and len(res[0]) / res[1] < dur(i):
                            cur_audio[i] = res
                            cur_phrases[i] = p
            if slots:
                # TTS durations vary by up to ~20% between samples of the same text, so a
                # unit that is still too long gets one more rendition; the shorter one is
                # kept and any residual overflow is left to placement tempo/push.
                # A unit already tried at fast pace keeps the fast instruction here
                # (retrying with the neutral one would just reproduce the slow line).
                again = [i for i in todo if cur_audio[i] is not None and need(i) > max_speedup]
                if again:
                    log(f"  {len(again)} unit(s) still too long: trying another rendition ...", verbose)
                    ph3: list = [None] * len(again)
                    results = synthesize_units(tts_model, [cur_text[i] for i in again], speaker, target_lang,
                                                ref_audio,
                                                instructs=[fast_instruct if i in fast_tried
                                                           else _instruct_for(i, cur_fast[i]) for i in again],
                                                phrase_level=phrase_level, verbose=verbose,
                                                speakers=[unit_speakers[i] for i in again] if unit_speakers else None,
                                                phrase_timings=ph3, ref_text=ref_text)
                    for i, res, p in zip(again, results, ph3):
                        if res is not None and len(res[0]) / res[1] < dur(i):
                            cur_audio[i] = res
                            cur_phrases[i] = p
        finally:
            del tts_model
            _release()

        # 2) Transcribe the pending units back. The clips go over in batched calls -
        # one padded generate per batch instead of one model call per unit. A
        # caller-shared ASR model is used as-is (never freed here); otherwise one is
        # loaded for the round and freed afterwards.
        metrics: dict[int, dict] = {}
        if verify:
            asr = asr_model
            owned = asr is None
            if owned:
                asr = _load_asr_model(asr_model_path, device, dtype, verbose)
                if asr is None:
                    log("  WARNING: ASR model failed to load — units this round stay "
                        "unverified (kept, not counted as verified)", verbose)
            if asr is not None:
                try:
                    todo_audio = [i for i in todo if cur_audio[i] is not None]
                    if todo_audio:
                        log(f"  transcribing {len(todo_audio)} unit(s) back ...", verbose)
                        heard_texts = _transcribe_batch(asr,
                                                         [cur_audio[i] for i in todo_audio],
                                                         target_lang, verbose)
                        for i, text in zip(todo_audio, heard_texts):
                            heard[i] = text
                            log(f"  [chunk {i+1}/{n}] ASR heard: {text[:120]!r}", verbose)
                finally:
                    if owned:
                        del asr
                        _release()
                for i in todo:
                    if cur_audio[i] is not None:
                        metrics[i] = _qa_metrics(cur_text[i], heard[i])

        # 3) Score: heard correctly (WER/CER ceilings)? fits its slot? Keep best.
        # Units with no audio are synthesis failures, not passes: they are
        # re-queued for another rendition below instead of being dropped.
        misheard: list[int] = []
        too_long: list[int] = []
        synth_failed = [i for i in todo if cur_audio[i] is None]
        for i in todo:
            if cur_audio[i] is None:
                continue
            m = metrics.get(i)
            if m is not None:
                log(f"  [chunk {i+1}/{n}] round-trip WER={m['wer']:.2%} CER={m['cer']:.2%} "
                    f"similarity={m['similarity']:.2f}", verbose)
            asr_ok = _qa_passes(m)
            fits = need(i) <= max_speedup
            # Verified-and-pass ranks first; among verified, lower WER wins.
            key = (asr_ok, fits, -max(0.0, need(i) - max_speedup),
                   -(m["wer"] if m is not None else 1.0))
            if best[i] is None or key > best[i][0]:
                best[i] = (key, cur_text[i], cur_audio[i], cur_fast[i], m, condensed[i],
                           cur_phrases[i])
            if m is not None and not asr_ok:
                misheard.append(i)
            elif not fits:
                too_long.append(i)
        if slots:
            log(f"  {len(too_long)} unit(s) over their slot even at x{max_speedup:.2f}"
                f" ({sum(cur_fast[i] for i in todo)} at fast pace) - placement will speed up"
                " / push, the text is kept as translated", verbose)

        if not misheard and not synth_failed:
            log("Speech QA: all pending units verified" if not too_long else
                "Speech QA: nothing left to fix in the text", verbose)
            break
        if attempt >= rounds:
            log(f"Speech QA: {len(misheard)} misheard, {len(synth_failed)} synthesis-failed and "
                f"{len(too_long)} too-long unit(s) left after {rounds} rounds — keeping best versions", verbose)
            break
        if not misheard:
            # Synthesis failures keep their text; only the audio is missing.
            log(f"Speech QA round {attempt}: {len(synth_failed)} unit(s) produced no audio — "
                "re-synthesizing ...", verbose)
            todo = synth_failed
            continue

        # 4) Re-translate misheard units (meaning-focused; the translator is never
        #    asked to shorten - placement tempo/push and pauses handle length).
        log(f"Speech QA round {attempt}: {len(misheard)} misheard — re-translating ...", verbose)
        trans_model, trans_tok = _load_translation_model(translate_model_path, device, dtype, verbose)
        if trans_model is None:
            log("  WARNING: translation model failed to load — keeping previous text", verbose)
            break
        todo = []
        try:
            # The re-translations are independent (each sees its own heard text),
            # so they go over in one batched generate instead of one call per unit.
            messages = [_retry_translation_messages(source_chunks[i], source_lang, target_lang,
                                                    heard[i], brief) for i in misheard]
            news = _generate_batch(trans_model, trans_tok, messages, device,
                                   DEFAULT_MAX_NEW_TOKENS_TRANSLATE,
                                   temperature=QA_RETRY_TEMPERATURE, top_p=QA_RETRY_TOP_P)
            for i, new in zip(misheard, news):
                new = (new or "").strip()
                current = cur_text[i]
                # A re-translation that invents/drops a number is no better
                # than the misheard line - keep the previous text.
                new_violations = set(_translation_violations(source_chunks[i], new)) \
                    if new else set()
                usable = bool(new) and new != current.strip() and not (
                    new_violations - set(_translation_violations(source_chunks[i], current)))
                if usable:
                    log(f"  [chunk {i+1}/{n}] re-translated (misheard): "
                        f"{current[:60]!r} -> {new[:60]!r}", verbose)
                    cur_text[i] = new
                    cur_audio[i] = None  # force re-synthesis in the next round
                    todo.append(i)
                else:
                    log(f"  WARNING: no usable new text for chunk {i+1}, keeping previous", verbose)
            # Synthesis-failed units keep their text but still need audio.
            todo.extend(synth_failed)
        finally:
            del trans_model, trans_tok
            _release()
        if not todo:
            break

    # Each unit's best version; units never verified (e.g. ASR failed) keep their audio.
    passed = 0
    meta: list[dict | None] = [None] * n
    for i in range(n):
        if best[i] is not None:
            key, text, audio, fast, m, cnd, phr = best[i]
            cur_text[i], cur_audio[i] = text, audio
            passed += bool(key[0] and key[1])
            meta[i] = {"fast": fast, "natural": len(audio[0]) / audio[1], "condensed": cnd,
                       "wer": m["wer"] if m else None, "cer": m["cer"] if m else None,
                       "similarity": m["similarity"] if m else None,
                       "verified": m is not None, "phrases": phr}
        elif cur_audio[i] is not None:
            meta[i] = {"fast": cur_fast[i], "natural": dur(i), "condensed": condensed[i],
                       "wer": None, "cer": None, "similarity": None,
                       "verified": False, "phrases": cur_phrases[i]}
    kept_idx = [i for i in range(n) if cur_audio[i] is not None]
    dropped = [i for i in range(n) if cur_audio[i] is None and cur_text[i].strip()]
    if dropped:
        log(f"  WARNING: {len(dropped)} unit(s) produced no audio in {rounds} round(s) and "
            f"were dropped from the dub: {[i + 1 for i in dropped]}", verbose)
    log(f"Speech QA: {passed}/{n} unit(s) {'verified' if verify else 'synthesized'}"
        f"{' and fitting' if slots else ''}, {len(kept_idx) - passed} kept as best effort", verbose)
    return ([cur_text[i] for i in kept_idx], [cur_audio[i] for i in kept_idx], kept_idx,
            [meta[i] for i in kept_idx])


def step_track_qa(
    full_wav: np.ndarray,
    sr: int,
    chunk_audios: list,
    translated: list[str],
    source_chunks: list[str],
    placements: list[dict],
    langs: tuple[str, str],
    speaker: str,
    ref_audio: str | None,
    assemble: Callable[[list], tuple[np.ndarray, int, list[dict]]],
    translate_model_path: Path,
    asr_model_path: Path,
    tts_model_paths: tuple[Path, Path],
    device: str,
    dtype,
    verbose: bool,
    brief: str = "",
    fast_flags: list[bool] | None = None,
    fast_instruct: str | None = FAST_PACE_INSTRUCT,
    phrase_level: bool = True,
    slots: list[float] | None = None,
    max_tempo_shift: float = TEMPO_MAX_SHIFT,
    unit_speakers: list[str] | None = None,
    asr_model=None,
    ref_text: str | None = None,
    max_attempts: int = FINAL_QA_MAX_ATTEMPTS,
    retry_only: set[int] | None = None,
    steady_delivery: bool = False,
) -> tuple[np.ndarray, int, list[str], list[dict], bool, dict]:
    """Verify the assembled track with an ASR round-trip; retry units that don't match.

    A retry must not undo the fit from step_speech_qa: a re-translation longer than
    the current line is rejected, and with `slots`, new audio that would need more
    than x(1 + max_tempo_shift) where the old audio did not is discarded.

    Each round transcribes every unit where it actually plays on the timeline
    (`placements`: start/end after pushes and tempo changes - not the source window,
    which would miss a unit's tail) and scores it against the intended text. Failing
    units are re-translated with feedback, capped at their current length so a retry
    cannot outgrow its slot, re-synthesized at the unit's pace, and the track is
    rebuilt with `assemble(chunk_audios) -> (track, sr, placements)`. Models are
    loaded one at a time and freed before the next is needed (MPS memory) - except
    the ASR model: `asr_model`, when given, is a caller-loaded model shared across
    the QA stages; it is used as-is and never freed here (the caller owns it).

    With `retry_only` (0-based indices, from a prior final-track verification),
    only those units are eligible for re-translation; every unit is still scored,
    and `all_passed` reports whether none of the restricted set failed.

    Returns (full_wav, sr, translated, placements, all_passed, report): report
    describes the last round's per-unit WER/CER evidence (always populated, not
    only on failure) so the quality sidecar can show what survived placement.
    """
    source_lang, target_lang = langs
    n = len(translated)
    all_passed = False
    fast_flags = fast_flags or [False] * n
    report: dict = {"attempts": 0, "units": []}

    for attempt in range(1, max_attempts + 1):
        log(f"Track QA round {attempt}/{max_attempts}: "
            f"transcribing assembled track ({n} unit window(s)) ...", verbose)

        # 1) Transcribe each unit where it plays in the assembled track. A
        # caller-shared ASR model is used as-is (never freed here); otherwise one
        # is loaded for the round and freed afterwards.
        asr = asr_model
        owned = asr is None
        if owned:
            asr = _load_asr_model(asr_model_path, device, dtype, verbose)
            if asr is None:
                log("  WARNING: ASR model failed to load — skipping track QA", verbose)
                break
        heard_text: list[str] = [""] * n
        try:
            windows: list[tuple[int, np.ndarray]] = []
            for i, (text, p) in enumerate(zip(translated, placements)):
                if not text.strip():
                    continue
                s = max(0, int(round((p["start"] - 0.05) * sr)))
                e = min(int(round((p["end"] + 0.1) * sr)), len(full_wav))
                if e <= s:
                    log(f"  [chunk {i+1}/{n}] window is empty, skipping", verbose)
                    continue
                windows.append((i, np.asarray(full_wav[s:e], dtype=np.float32)))
            if windows:
                # Batched transcription: one padded generate per batch instead of
                # one model call per unit window.
                log(f"  transcribing {len(windows)} unit window(s) ...", verbose)
                heard_windows = _transcribe_batch(asr, [(w, sr) for _, w in windows],
                                                  target_lang, verbose)
                for (i, _), text in zip(windows, heard_windows):
                    heard_text[i] = text
                    log(f"  [chunk {i+1}/{n}] ASR heard: {text[:120]!r}", verbose)
        finally:
            if owned:
                del asr
                _release()

        # 2) Score each unit: intended text vs. what was actually heard (WER/CER).
        failed: list[int] = []
        report = {"attempts": attempt, "units": []}
        for i, (text, heard) in enumerate(zip(translated, heard_text)):
            if not text.strip():
                continue
            m = _qa_metrics(text, heard)
            # Word coverage catches units whose words were partly lost even
            # when WER/CER pass - the same gate step_verify_final_track
            # applies, so a unit track-QA calls passing cannot be a unit the
            # final gate then flags (and vice versa).
            coverage = _word_coverage(text, heard)
            # bool(): placement values can be np.float64, whose comparisons
            # yield np.bool_ - not JSON-serializable in the quality sidecar.
            dropped = bool(i < len(placements)
                           and float(placements[i]["end"]) <= float(placements[i]["start"]))
            passed = bool(_qa_passes(m) and coverage >= FINAL_TRACK_UNIT_MIN_COVERAGE)
            report["units"].append({"unit": i + 1, "wer": m["wer"], "cer": m["cer"],
                                    "similarity": m["similarity"], "coverage": round(coverage, 4),
                                    "passed": passed,
                                    "dropped": dropped, "heard": heard[:120]})
            log(f"  [chunk {i+1}/{n}] round-trip WER={m['wer']:.2%} CER={m['cer']:.2%} "
                f"similarity={m['similarity']:.2f} coverage={coverage:.0%}", verbose)
            if not passed:
                failed.append(i)

        if retry_only is not None:
            failed = [i for i in failed if i in retry_only]
        if not failed:
            log("Track QA: all units verified", verbose)
            all_passed = True
            break
        if attempt >= max_attempts:
            log(f"Track QA: {len(failed)} unit(s) still failing after "
                f"{max_attempts} rounds — using best effort", verbose)
            break

        # 3) Re-translate failing units, re-synthesize, rebuild. A retry that would
        #    outgrow the fitted line is rejected - length is placement's job.
        log(f"Track QA round {attempt}: {len(failed)} unit(s) failed, "
            f"re-translating with feedback ...", verbose)
        trans_model, trans_tok = _load_translation_model(translate_model_path, device, dtype, verbose)
        if trans_model is None:
            log("  WARNING: translation model failed to load — keeping previous text", verbose)
            break
        retry_text: dict[int, str] = {}
        try:
            # Independent per-unit re-translations: one batched generate.
            messages = [_retry_translation_messages(source_chunks[i], source_lang, target_lang,
                                                     heard_text[i], brief,
                                                     length_target=len(translated[i]))
                        for i in failed]
            retries = _generate_batch(trans_model, trans_tok, messages, device,
                                      DEFAULT_MAX_NEW_TOKENS_TRANSLATE,
                                      temperature=QA_RETRY_TEMPERATURE, top_p=QA_RETRY_TOP_P)
            for i, retry in zip(failed, retries):
                retry = (retry or "").strip()
                if retry and retry != translated[i].strip() and len(retry) > 1.05 * len(translated[i]):
                    log(f"  [chunk {i+1}/{n}] re-translation is longer than the fitted line "
                        f"({len(retry)} > {len(translated[i])} chars), keeping previous", verbose)
                elif retry and retry != translated[i].strip() and (
                        set(_translation_violations(source_chunks[i], retry))
                        - set(_translation_violations(source_chunks[i], translated[i]))):
                    log(f"  [chunk {i+1}/{n}] re-translation introduces a number error, "
                        "keeping previous", verbose)
                elif retry and retry != translated[i].strip():
                    retry_text[i] = retry
                else:
                    log(f"  WARNING: re-translation produced no new text for chunk {i+1}, "
                        "keeping previous", verbose)
        finally:
            del trans_model, trans_tok
            _release()
        if not retry_text:
            break

        tts_model = _load_tts_model(tts_model_paths[0], tts_model_paths[1], speaker, device, dtype, verbose)
        if tts_model is None:
            log("  WARNING: TTS model failed to load — keeping previous audio", verbose)
            break
        try:
            idx = list(retry_text)

            def _tqa_instruct(i: int) -> str:
                if fast_flags[i]:
                    return fast_instruct or ""
                if steady_delivery:
                    return ""
                src = source_chunks[i].rstrip() if i < len(source_chunks) else ""
                return QUESTION_INSTRUCT if src.endswith(("?", "？")) else ""

            results = synthesize_units(tts_model, [retry_text[i] for i in idx], speaker, target_lang,
                                       ref_audio, instructs=[_tqa_instruct(i) for i in idx],
                                       phrase_level=phrase_level, verbose=verbose,
                                       speakers=[unit_speakers[i] for i in idx] if unit_speakers else None,
                                       ref_text=ref_text)
            max_speedup = 1.0 + max(0.0, max_tempo_shift)
            for i, res in zip(idx, results):
                # Text and audio are committed together, so the sidecars never drift
                # out of sync with the track.
                if res is not None and slots and i < len(slots) and chunk_audios[i] is not None:
                    new_need = len(res[0]) / res[1] / max(0.25, slots[i])
                    old_need = len(chunk_audios[i][0]) / chunk_audios[i][1] / max(0.25, slots[i])
                    if new_need > max(max_speedup, old_need):
                        log(f"  [chunk {i+1}/{n}] new audio would not fit its slot "
                            f"(x{new_need:.2f}), keeping previous", verbose)
                        continue
                if res is not None:
                    log(f"  [chunk {i+1}/{n}] re-synthesized", verbose)
                    translated[i] = retry_text[i]
                    chunk_audios[i] = res
                else:
                    log(f"  WARNING: re-synthesis produced no audio for chunk {i+1}, "
                        "keeping previous", verbose)
        finally:
            del tts_model
            _release()

        full_wav, sr, placements = assemble(chunk_audios)

    return full_wav, sr, translated, placements, all_passed, report


def _worst_unit_indices(report: dict, n_translated: int) -> set[int]:
    """0-based indices of the worst per-unit windows (error + lost coverage).

    Only units that failed or are materially degraded are eligible: a flat
    `max(3, n // 6)` quota used to churn up to three perfectly passing units
    whenever the (unstable) whole-track score dipped below gate. With no
    eligible unit the expansion is empty and repair keeps its failed set.
    """
    def _score(u: dict) -> float:
        return u.get("wer", 0.0) + u.get("cer", 0.0) + (1.0 - u.get("coverage", 1.0))

    eligible = [u for u in report.get("units", [])
                if 1 <= u.get("unit", 0) <= n_translated
                and (not u.get("passed", True) or _score(u) >= 0.25)]
    if not eligible:
        return set()
    ranked = sorted(eligible, key=_score, reverse=True)
    return {u["unit"] - 1 for u in ranked[:min(len(ranked), max(2, len(ranked) // 6 + 1))]}


def step_repair_final_track(
    full_wav: np.ndarray,
    sr: int,
    chunk_audios: list,
    translated: list[str],
    source_chunks: list[str],
    placements: list[dict],
    langs: tuple[str, str],
    speaker: str,
    ref_audio: str | None,
    assemble: Callable[[list], tuple[np.ndarray, int, list[dict]]],
    mix: Callable[[np.ndarray, int], tuple[np.ndarray, np.ndarray, np.ndarray]],
    translate_model_path: Path,
    asr_model_path: Path,
    tts_model_paths: tuple[Path, Path],
    device: str,
    dtype,
    verbose: bool,
    brief: str = "",
    fast_flags: list[bool] | None = None,
    phrase_level: bool = True,
    slots: list[float] | None = None,
    max_tempo_shift: float = TEMPO_MAX_SHIFT,
    unit_speakers: list[str] | None = None,
    asr_model=None,
    ref_text: str | None = None,
    min_coverage: float = FINAL_TRACK_MIN_COVERAGE,
    min_similarity: float = FINAL_TRACK_MIN_SIMILARITY,
    steady_delivery: bool = False,
) -> tuple[np.ndarray, int, np.ndarray, np.ndarray, list, list[str], list[dict], dict]:
    """Mix, verify, and - on failure - run one repair pass over failed windows only.

    The mix/verify sequence both pipeline entry points need: `mix` maps the
    assembled track to (mix, level-matched dub, bed). If the final-track gate
    fails with localized failed windows, one track-QA pass
    (step_track_qa with `retry_only` = those windows, `max_attempts=2` so there
    is exactly one re-translate/re-synthesize round, length-capped at 1.05x as
    in step_track_qa) repairs only those units; the track is then re-mixed and
    re-verified. Passing windows are never re-translated. If the repair changes
    nothing (e.g. no usable re-translation), the previous audio is kept and the
    re-verified report still reports `passed: False`.

    Returns (full_wav, sr, dub_wav, bed_wav, chunk_audios, translated,
    placements, final_verification). The verification report always carries
    `repaired` (bool), `repair_attempts` (0 or 1) and `repaired_units`
    (1-based); after a repair it also carries `pre_repair_failed_units`.
    """
    full_wav, dub_wav, bed_wav = mix(full_wav, sr)
    report = step_verify_final_track(dub_wav, sr, translated, placements, langs,
                                     asr_model_path, device, dtype, verbose,
                                     min_coverage=min_coverage,
                                     min_similarity=min_similarity, asr_model=asr_model)
    report["repaired"] = False
    report["repair_attempts"] = 0
    report["repaired_units"] = []
    if report.get("passed") and report.get("whole_track_ok", True):
        return full_wav, sr, dub_wav, bed_wav, chunk_audios, translated, placements, report

    failed_idx = {u - 1 for u in report.get("failed_units", [])
                  if 1 <= u <= len(translated)}
    if report.get("units") and (not failed_idx
                                or not report.get("whole_track_ok", True)):
        # The whole-track gate failed but the localized failures do not
        # explain it (no failed windows, or coverage far below the gate):
        # the damage is diffuse (e.g. squeezed units losing words between
        # neighbours), so also retry the worst windows by error instead of
        # repairing only the few flagged units (or giving up entirely).
        worst = _worst_unit_indices(report, len(translated))
        if worst:
            log(f"Final-track verification failed; expanding repair to worst "
                f"unit(s) {sorted(i + 1 for i in worst)}", verbose)
        failed_idx |= worst
    if not failed_idx:
        log("Final-track verification failed but no unit windows failed; "
            "nothing to repair", verbose)
        return full_wav, sr, dub_wav, bed_wav, chunk_audios, translated, placements, report

    log(f"Final-track verification failed on unit(s) "
        f"{sorted(i + 1 for i in failed_idx)} — running one repair pass ...", verbose)
    before_text = list(translated)
    before_audio = [id(a) for a in chunk_audios]
    (full_wav, sr, translated, placements, _all_passed,
     _repair_report) = step_track_qa(
        full_wav, sr, chunk_audios, translated, source_chunks, placements,
        langs, speaker, ref_audio, assemble, translate_model_path, asr_model_path,
        tts_model_paths, device, dtype, verbose, brief,
        fast_flags=fast_flags,         phrase_level=phrase_level, slots=slots,
        max_tempo_shift=max_tempo_shift, unit_speakers=unit_speakers,
        asr_model=asr_model, ref_text=ref_text, max_attempts=2,
        retry_only=failed_idx, steady_delivery=steady_delivery)
    changed = [i + 1 for i in range(len(translated))
               if translated[i] != before_text[i]
               or i >= len(before_audio) or id(chunk_audios[i]) != before_audio[i]]
    full_wav, dub_wav, bed_wav = mix(full_wav, sr)
    new_report = step_verify_final_track(dub_wav, sr, translated, placements, langs,
                                         asr_model_path, device, dtype, verbose,
                                         min_coverage=min_coverage,
                                         min_similarity=min_similarity, asr_model=asr_model)
    new_report["repaired"] = bool(changed)
    new_report["repair_attempts"] = 1
    new_report["repaired_units"] = changed
    new_report["pre_repair_failed_units"] = report.get("failed_units", [])
    return full_wav, sr, dub_wav, bed_wav, chunk_audios, translated, placements, new_report


def _word_coverage(expected: str, heard: str) -> float:
    """Fraction of the expected words that appear (in order) in the heard text.

    Longest-matching-blocks of difflib over word sequences: a dub that was cut
    off, dropped, or garbled loses words here, so coverage is the cut-off
    detector for the finished track.
    """
    import difflib
    # Punctuation-stripped tokens: "hello," vs "hello" is the same word, not
    # a lost one (the WER/CER path normalizes punctuation the same way).
    exp = _word_tokens(expected)
    hr = _word_tokens(heard)
    if not exp:
        return 1.0
    sm = difflib.SequenceMatcher(a=exp, b=hr, autojunk=False)
    matched = sum(blk.size for blk in sm.get_matching_blocks())
    return matched / len(exp)


def step_verify_final_track(
    dub_wav: np.ndarray,
    sr: int,
    translated: list[str],
    placements: list[dict],
    langs: tuple[str, str],
    asr_model_path: Path,
    device: str, dtype,
    verbose: bool,
    min_coverage: float = FINAL_TRACK_MIN_COVERAGE,
    min_similarity: float = FINAL_TRACK_MIN_SIMILARITY,
    asr_model=None,
) -> dict:
    """ASR gate over the finished translated track: is the dub actually intact?

    Transcribes the whole level-matched dub stem (the translated track that goes
    into the mix - no original-voice bed underneath to confuse the ASR) and scores
    it against the intended translation:

      - coverage: fraction of the expected words actually heard - a cut-off,
        dropped, or garbled dub loses words here;
      - WER/CER: order-sensitive error rates of the whole heard track against the
        intended translation (similarity is reported for reference only).

    Every unit's placement window is always transcribed too, to localize failures
    to specific units ("unit 23 cut off"). Read-only itself: repairs happen in
    step_speech_qa / step_track_qa, and step_repair_final_track re-runs one
    restricted track-QA pass over this gate's failed windows after a failure.
    The pipeline merges the report into the quality sidecar and, under
    --strict-qa, fails the run when `passed` is False.
    """
    source_lang, target_lang = langs
    expected_full = " ".join(t for t in translated if t.strip())
    report: dict = {"expected_chars": len(expected_full), "units": []}
    if not expected_full.strip():
        report.update({"error": "no translated text to verify", "passed": False,
                       "whole_track_ok": False, "failed_units": []})
        return report

    # A caller-shared ASR model is used as-is (never freed here); otherwise one is
    # loaded and freed for this gate.
    asr = asr_model
    owned = asr is None
    if owned:
        asr = _load_asr_model(asr_model_path, device, dtype, verbose)
        if asr is None:
            report.update({"error": "ASR model failed to load", "passed": False,
                           "whole_track_ok": False, "failed_units": []})
            return report
    try:
        # 1) Whole track in one pass (the ASR library chunks long audio internally).
        heard_full = _transcribe_audio(asr, np.asarray(dub_wav, dtype=np.float32),
                                       sr, target_lang, verbose)
        heard_full = _fix_chunk_glue(heard_full)
        whole = _qa_metrics(expected_full, heard_full)
        report["heard_chars"] = len(heard_full)
        report["coverage"] = round(_word_coverage(expected_full, heard_full), 4)
        report["wer"] = whole["wer"]
        report["cer"] = whole["cer"]
        report["similarity"] = whole["similarity"]
        report["heard_preview"] = heard_full[:200]
        log(f"  heard: {heard_full[:160]!r}", verbose)

        # 2) Always localize per unit: transcribe each unit where it plays (batched),
        #    so a passing whole-track score still shows any weak unit windows.
        #    An empty window (dropped/truncated unit) is a failure, not a skip:
        #    step_track_qa scores it as heard "" and fails it, so skipping here
        #    let a track with dropped units report passed=True.
        windows: list[tuple[int, np.ndarray]] = []
        empty_units: list[tuple[int, float, float]] = []
        for i, text in enumerate(translated):
            if not text.strip():
                continue
            if i >= len(placements):
                empty_units.append((i, 0.0, 0.0))
                continue
            p = placements[i]
            s = max(0, int(round((p["start"] - 0.05) * sr)))
            e = min(int(round((p["end"] + 0.1) * sr)), len(dub_wav))
            if e <= s:
                empty_units.append((i, float(p["start"]), float(p["end"])))
                continue
            windows.append((i, np.asarray(dub_wav[s:e], dtype=np.float32)))
        if windows:
            heard_windows = _transcribe_batch(asr, [(w, sr) for _, w in windows],
                                              target_lang, verbose)
            for (i, _), heard in zip(windows, heard_windows):
                p = placements[i]
                m = _qa_metrics(translated[i], heard)
                # Word coverage catches units whose words were partly lost
                # even when WER/CER pass (short windows tolerate errors that
                # still lose a third of the line); without it a whole-track
                # failure localizes to almost no units.
                coverage = _word_coverage(translated[i], heard)
                report["units"].append({"unit": i + 1, "start": float(round(p["start"], 2)),
                                        "end": float(round(p["end"], 2)), "wer": m["wer"],
                                        "cer": m["cer"], "similarity": m["similarity"],
                                        "coverage": round(coverage, 4),
                                        "passed": bool(_qa_passes(m)
                                                       and coverage >= FINAL_TRACK_UNIT_MIN_COVERAGE),
                                        "heard": heard[:120]})
        for i, start, end in empty_units:
            report["units"].append({"unit": i + 1, "start": start, "end": end,
                                    "wer": 1.0, "cer": 1.0, "similarity": 0.0,
                                    "coverage": 0.0, "passed": False, "heard": ""})
    finally:
        if owned:
            del asr
            _release()

    failed = [u["unit"] for u in report.get("units", []) if not u["passed"]]
    report["failed_units"] = failed
    # min_similarity is retained for call compatibility; the decision uses
    # the per-unit windows only. Whole-track transcription of a 5-minute
    # dub varies materially between calls on identical audio (chunking /
    # MPS nondeterminism), so gating on it made the verdict flaky: the same
    # track scored 64% coverage, then 38%, with no audio change. The
    # whole-track metrics stay in the report (whole_track_ok) as an
    # advisory signal, and step_repair_final_track still uses them to
    # decide whether to attempt a repair pass.
    report["whole_track_ok"] = bool(
        report.get("coverage", 0.0) >= min_coverage
        and report.get("wer", 1.0) <= SPEECH_QA_MAX_WER
        and report.get("cer", 1.0) <= SPEECH_QA_MAX_CER)
    report["passed"] = not failed
    log(f"Final-track verification: coverage={report.get('coverage', 0.0):.0%} of expected "
        f"text heard, WER={report.get('wer', 1.0):.2%} CER={report.get('cer', 1.0):.2%} "
        f"similarity={report.get('similarity', 0.0):.2f}"
        + (f"; failed unit window(s): {failed}" if failed else ""), verbose)
    if not report["whole_track_ok"]:
        log(f"  WARNING: whole-track metrics below gate (coverage < {min_coverage:.0%}, "
            f"WER > {SPEECH_QA_MAX_WER:.0%}, or CER > {SPEECH_QA_MAX_CER:.0%})"
            + (f"; suspect unit(s): {failed}" if failed else "")
            + " - some dubbing was likely cut off or garbled; whole-track ASR "
            "is unstable across calls, so the per-unit windows decide the verdict",
            verbose)
    return report

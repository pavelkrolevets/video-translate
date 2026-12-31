# Dubbing quality improvement plan

Status: superseded by `docs/QUALITY_IMPROVEMENT_PLAN.md` (2026-12-30) — this file
is historical only. Historical status: most items implemented through 2026-12-29 (see git log);
items 8 and 10 superseded: calibration is default-on with a two-probe max clamped
to 0.8–1.25× the static rate, and the ×3.6 tail ratchet runs by default on
dropped/truncated units (`--allow-extreme-tempo` only unclamps the ×1.45 catch-up
cap). Audit date: 2026-12-27.
Scope: `pipeline.py`, `vtlib/*`, `tests/test_dubbing_quality.py`, `tests/eval_speech_rate.py`, `tests/test_full_pipeline.py`.

## 1. What "quality" means here

A dub is good only if all five hold simultaneously; optimizing one in isolation
(e.g. squeezing every unit into its slot) degrades another:

| Dimension | Evidence today | Evidence needed |
|---|---|---|
| Content fidelity | Translation embedding/lexical QA; speech-QA similarity | WER/CER of round-tripped dub vs intended translation, per unit |
| Intelligibility | Similarity ≥ 0.60 (`vtlib/config.py:172`) | WER/CER calibrated per speech-rate tier; stretch-ratio ceiling |
| Timing / sync | No-overwrite placement, push/drift tracking (`vtlib/track.py:164-336`) | Speed/drift distributions reported; max-speed cap that protects intelligibility |
| Voice / naturalness | Named-speaker `instruct`, phrase-level synthesis | Speaker-similarity cosine (upstream metric), phrase-failure accounting, clone reference quality |
| Mix | LUFS match, limiter, envelope correlation | Same, but on the dry dub stem only, with an honest energy tolerance |

## 2. Current state: strengths and weak points

### Strengths (keep)
- Sentence-level dub units with punctuation restoration and repaired timings (`vtlib/units.py`, `pipeline.py:1116-1142`).
- Full-context translation with glossary/brief, suspect-unit re-translation, and a QA gate (`vtlib/translate.py:1152-1324`).
- Fast-pace re-synthesis before any stretching; stretching only at placement (`vtlib/qa.py:36-285`, `vtlib/track.py:164-336`).
- Dry dub-stem sidecar (`<output>.dub.wav`) so quality checks measure the dub, not the product mix with the original-voice bed (`pipeline.py:1347-1352`).
- Final-track ASR verification exists (`vtlib/qa.py:488-581`).

### Weak points (the plan targets these)
1. **Measurement is proxy-based and lenient.** Speech/track QA use `_text_similarity` = 60% word-set Jaccard + 40% char-trigram Dice (`vtlib/text.py:372-378`) — order- and duplicate-insensitive, not WER/CER. Final gate: coverage ≥ 0.75, similarity ≥ 0.55 (`vtlib/config.py:288-289`), and the run still exits 0 when it fails. Per-unit QA scores are not persisted in the sidecar or manifest.
2. **The eval harness cannot fail.** `tests/eval_speech_rate.py:630` always returns 0 and its log parser expects legacy log lines. `tests/test_full_pipeline.py` skips `step_track_qa`, uses a custom mux, and does not gate verified percentage, max speed, or drift.
3. **Stretching quality is degraded by default.** `vtlib/track.py:18-41` prefers Rubber Band but `pyrubberband`/rubberband CLI are not in `requirements.txt`, so the phase vocoder is normally used; on failure `_stretch_wav` silently returns unstretched audio, breaking the no-overwrite plan. The tail ratchet can reach ×3.6 (CLI up to 5×, `pipeline.py:338-341`) — far beyond intelligible phase-vocoder rates.
4. **Clone mode is structurally weaker than documented upstream.** `vtlib/tts.py:26-30` uses `x_vector_only_mode=True` with a single whole-file reference and no `ref_text`. Upstream Qwen3-TTS docs state `x_vector_only_mode` reduces cloning quality and that `ref_text` + a reusable `create_voice_clone_prompt` is the recommended path.
5. **Silent fallbacks hide quality loss.** Demucs failure → mixed audio (`pipeline.py:1050-1064`); diarization failure → single speaker; ASR-load failure in speech QA → `sim=None` treated as OK (`vtlib/qa.py:211`); a failed phrase is dropped from the joined unit (`vtlib/tts.py:132-136`); `--update` never runs track QA and hardcodes `translation_qa_failed: False` (`pipeline.py:779`).
6. **Cache invalidation is blind to quality-affecting settings.** `vtlib/update.py:36-93` does not hash Demucs model, tempo cap, phrase level, QA mode, ducking, or original volume, so an `--update` can silently reuse audio made under worse settings.
7. **Embedding QA degrades badly when unavailable.** Fallback back-translation threshold 0.65 (`vtlib/config.py:52`) is above the ~0.42 median even for acceptable short lines, so the fallback mostly fails and burns retries. Embedding-QA status is recorded but only as a sidecar flag.

## 3. External evidence used

- **Qwen3-TTS** (HF model card / QwenLM/Qwen3-TTS README): evaluate with WER (content) and speaker-similarity cosine; cloning quality is reduced under `x_vector_only_mode`; `create_voice_clone_prompt(ref_audio, ref_text)` builds a reusable prompt; CustomVoice speakers are recommended in their native language; long-speech WER is much better with proper context handling. Evaluation is run in bf16 with `max_new_tokens=2048`.
- **Qwen3-ASR** (HF model card): Qwen3-ForcedAligner-0.6B timestamp error ~35–50 ms average vs ~130 ms for WhisperX/NFA; supports singing/BGM; greedy decoding in evaluation. This validates the current ASR+aligner choice — the gap is in using its output (coverage/quality reporting), not replacing it.
- **General practice**: ASR round-trip WER/CER (not set-overlap similarity) is the standard content-consistency measure for TTS/dubbing; Rubber Band preserves quality at rates where phase vocoders smear; UTMOS/PESQ/STOI-type naturalness metrics are reported for tokenizer/synthesis quality upstream.

## 4. Plan (phased; each phase independently shippable)

### Phase 0 — Measure honestly (do first; everything else depends on it)
1. Replace `_text_similarity`-only speech/track QA decisions with WER/CER + word recall against the intended translation; keep similarity as a secondary signal. Calibrate thresholds on the speech-rate ramp tiers (110/150/200/500 wpm) with negative controls (deliberately wrong translations must fail).
2. Persist per-unit QA evidence: WER/CER, similarity, rounds, fast-pace flag, placement speed/drift, embedding-QA status — in the translated sidecar, dub-cache manifest, and quality JSON.
3. Make the final-track gate actionable: always populate per-unit results; fail the run (or set an explicit `quality_status: "failed"` with a non-zero exit under a new `--strict-qa` flag, default warn-only for one release) instead of exiting 0 silently.
4. Fix the harness: `eval_speech_rate.py` returns non-zero on threshold violations and parses current log formats; `test_full_pipeline.py` calls `step_track_qa`/`step_mux` and gates verified %, max speed, drift; add `test_mux.py` and `test_file_picker.py` to `run_tests.sh`; fix the energy-tolerance conversion in `tests/test_dubbing_quality.py:460`.
5. Add `pyrubberband` + rubberband CLI to `requirements.txt`/install checks; add a functional stretch test at ×2.0 and ×3.0 asserting duration and intelligibility proxy (ASR WER on the stretched clip).
*Acceptance:* a deliberately degraded run (e.g. tempo cap forced high) fails the harness; a normal run reports per-unit WER/CER.

### Phase 1 — Synthesis quality (Clone and phrases)
6. Clone: pass `ref_text` (the ASR transcript of the reference segment) and build one reusable `create_voice_clone_prompt` per run, per speaker when diarization identifies one; prefer a clean, separated-vocal reference segment over the whole file; record which reference was used. Measure speaker-similarity cosine of the dub vs the source.
7. Phrase level: account for phrase failures (retry once, then fail the unit visibly), fix `_split_by_comma` to cut at word boundaries (`vtlib/text.py:422-425`).
8. Capacity calibration by default (run `--calibrate-tts-rate` whenever a TTS load already happens, including a Clone probe), replacing static `LANG_CHARS_PER_SECOND` estimates.
9. Evaluate (A/B on the ramp fixture + one real file) whether a fast-pace instruction for Clone via a fast reference prompt is viable; if not, keep Clone on the strict tempo path and document it.

### Phase 2 — Timing without destroying intelligibility
10. Cap the normal tempo ceiling at ×1.30 (`TEMPO_MAX_SHIFT`); the ×3.6 tail ratchet runs by default when a unit would be dropped or truncated at the end of the media, the ×1.45 hard catch-up is opt-in (`--allow-extreme-tempo`), and speed/drift percentiles are reported in the quality JSON. (Superseded as written — see status note above.)
11. Stretch failure must re-plan placement (push later units) instead of returning unstretched audio.
12. ASR coverage check: report aligned-word coverage and flag units built from repaired zero-length timings in the timestamps sidecar.
13. Demucs gate: subprocess timeout + basic stem checks (vocal energy vs input, background presence); record `separated: false` prominently in the quality sidecar on fallback; evaluate `htdemucs` vs `mdx_extra` on the fixture before changing defaults.

### Phase 3 — Mix, subtitles, cache hygiene
14. Clamp the `--update` loudness target to the same range as `run_one` (`vtlib/media.py:79-148` vs `pipeline.py:736-746`); tighten non-gating metrics in `vtlib/metrics.py` or mark them advisory.
15. Subtitles from the dub itself: force-align the placed dub stem instead of character-proportional splitting (`vtlib/units.py:348-369`).
16. Dub-cache fingerprint: hash Demucs model, tempo cap, phrase level, QA mode, ducking, original volume, and an input content hash; invalidate on mismatch.
17. `--update` runs track QA (at least on re-synthesized units) and reports real `translation_qa_failed` values; embedding preflight: download/check the embedder with the other models and surface `embedding_qa=unavailable` in the UI.

### Phase 4 — Model experiments (only after Phases 0–2 give trustworthy measurement)
18. A/B: Qwen3-TTS 25 Hz vs 12 Hz (upstream WER is mixed by language — e.g. Russian favours 12 Hz, English favours 12 Hz CustomVoice — so decide on our languages, not the card); Hy-MT3-7B vs 1.8B for translation adequacy (embedding QA + human spot check); a stronger embedding model for translation QA.
19. Diarization: add a DER/coverage check on the DiariZen example; gate `--per-speaker-voices` on segment coverage; implement or remove the `assign_speaker_to_text` placeholder.

## 5. Risks and non-goals
- Stricter gates increase runtime (more re-synthesis) and ASR false positives on fast/condensed speech — mitigate with per-tier calibration and a warn-only default first release.
- Rubber Band requires a system CLI binary; keep the phase-vocoder fallback, but make fallback *visible* in logs/quality JSON.
- Non-goals: fine-tuning TTS/translation models, replacing Qwen3-ASR/TTS stacks, real-time streaming, changing the `--no-qa` escape hatch.
- Documentation drift (`docs/DEMUCS_INTEGRATION.md`, `docs/ADAPTIVE_CHUNKING.md`, README stage table) should be corrected as each phase lands, not in a separate pass.

## 6. Suggested order
Phase 0 → Phase 1 (items 6–8) → Phase 2 (items 10–11) → Phase 3 → Phase 4. Each phase ends with the Phase-0 harness green and a before/after quality-JSON comparison on `tests/test_speech_rate.*` and one real recording.

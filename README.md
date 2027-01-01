# Qwen3 ASR → TSS Pipeline 🎬

Voice-translate an MKV video end-to-end using local Qwen models:

```
MKV video → extract audio → Qwen3-ASR (transcribe) → Hy-MT3-7B (translate)
         → Qwen3-TTS CustomVoice (synthesize) → mux back into MKV
```

All models run **locally** (Apple Silicon MPS / CPU). No external API calls.

**Highlights**

- 🔄 **Incremental re-renders** — re-runs automatically reuse the previous dub cache: only the units you changed are re-synthesized (see **Incremental updates** below)
- 🧠 **Full-context translation** — the whole transcript in context windows, with glossary, review pass and embedding QA gates
- ⏱️ **Tempo-matched dubbing** — units fit their source slots by pace and light stretch; text is never rewritten to fit
- 🌐 **Web UI** with a live progress bar, model checks and one-click downloads
- 🎚️ **Loudness-matched mix** — the dub replaces the vocals, the background stays at full level, the original voice stays faintly audible underneath

## Pipeline stages

| # | Stage | Tool | Output |
|---|-------|------|--------|
| 1 | Audio extraction | `ffmpeg` | 16 kHz mono WAV |
| 2 | Vocal separation (optional) | `Demucs` | vocals + accompaniment stems |
| 3 | Speaker diarization (optional) | `DiariZen` | speaker segments |
| 4 | Transcription | `Qwen3-ASR-1.7B` + `Qwen3-ForcedAligner-0.6B` | text + word-level timestamps |
| 5 | Translation | `Hy-MT3-7B` (chat template, greedy) | Russian text (context windows + QA gate) |
| 6 | Speech synthesis | `Qwen3-TTS` CustomVoice (named speaker) or Base (Clone) | per-unit WAV fitted to its slot |
| 7 | Timestamps | sidecar JSON | `<stem>.timestamps.json` |
| 8 | Mux | `ffmpeg` (`-c:v copy`) | `<stem>.translated.mkv` next to the input (input untouched) |

Each unit is placed at its source timing — fitted to the slot by pace, light time-stretch or pause, never cutting into the next unit — and mixed over the original soundtrack: the dub is loudness-matched, the separated background (music/effects) stays at its original level, and the original voice stays faintly audible (`--original-volume`, 30% default) and ducks while the dub plays (`--no-duck` disables ducking). The Russian track is written as the **primary/default** AAC audio track; the original track(s) are kept as secondary (copied, not re-encoded). Output duration = max(video, audio).

## Incremental updates (automatic on re-runs) 🔄

Every normal run writes a per-run **dubbing cache** (`<output stem>.dubcache/`): each unit's synthesized audio, the separated stems, and a manifest with content hashes over the unit's editable fields (`text`, `speaker`, timing) plus a fingerprint of the input file. `--no-unit-cache` skips writing it.

**Re-running the same command reuses that cache.** When the previous run's sidecar and dub cache still exist and still match the current input file, speaker and languages, the run skips ASR, translation, diarization and Demucs and rebuilds only the units whose text or voice changed. If anything no longer matches — a different input video, a changed speaker/language, a stale or corrupt cache — the run falls back to a full re-render automatically and logs why. `--full` forces a full re-render even when the cache is reusable.

To re-render after edits:

1. Edit `<stem>.translated.json` — fix a translation, change a speaker, nudge a timing, delete a unit.
2. Re-run: `.venv/bin/python pipeline.py input.mkv` (add `--update` to request the update rebuild explicitly).

Only units whose **text or voice changed** are re-synthesized — ASR, translation, diarization and Demucs are all skipped. A pure timing edit or deletion needs no TTS at all. Units are re-placed globally, so a deletion shifts everything after it.

- `--update` — request the update-mode rebuild explicitly (matching re-runs do this automatically)
- `--full` — force a full re-render instead of the automatic incremental update
- `--update-sidecar FILE` — read the sidecar from elsewhere (default: `<output stem>.translated.json`)
- `--update-qa` — run the QA gates on the rebuild: speech QA (slot fitting + ASR round-trip) on the re-synthesized units, plus the final-track verification report
- `--allow-reseparate` — regenerate the cached Demucs stems from the input when the cache is missing them, instead of failing

## 📦 Models

Downloaded snapshots are copied into `models/` so the pipeline does not depend on the HuggingFace cache:

```bash
huggingface-cli download Qwen/Qwen3-ASR-1.7B                  --local-dir models/Qwen3-ASR-1.7B
huggingface-cli download tencent/Hy-MT3-7B                 --local-dir models/Hy-MT3-7B
huggingface-cli download Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --local-dir models/Qwen3-TTS-12Hz-1.7B-CustomVoice
huggingface-cli download Qwen/Qwen3-TTS-12Hz-1.7B-Base        --local-dir models/Qwen3-TTS-12Hz-1.7B-Base
huggingface-cli download Qwen/Qwen3-ForcedAligner-0.6B        --local-dir models/Qwen3-ForcedAligner-0.6B
```

(If you already have the snapshots in `~/.cache/huggingface/hub/...`, copy them with `cp -rL` to dereference symlinks. The web UI can also check for and download all of them for you.)

| Model | Purpose | Size |
|-------|---------|------|
| `Qwen3-ASR-1.7B` | ASR transcription | ~4.4 GB |
| `Hy-MT3-7B` | Translation | ~15 GB |
| `Qwen3-TTS-12Hz-1.7B-CustomVoice` | TTS (named speakers) | ~4.2 GB |
| `Qwen3-TTS-12Hz-1.7B-Base` | TTS (Clone voice) | ~4.2 GB |
| `Qwen3-ForcedAligner-0.6B` | Word-level timestamps | ~1.7 GB |

Models are git-ignored. Other translation models can be selected with `--translate-model` (the UI offers Qwen3-14B, TowerInstruct-7B and Hy-MT3-1.8B).

## Requirements

- macOS with Apple Silicon (MPS) or Linux/CUDA; Python 3.12
- `ffmpeg` and `ffprobe` on PATH (`brew install ffmpeg`)
- ~30 GB disk for the models, plus room for temp audio

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -U pip
# qwen-asr and qwen-tts pin conflicting transformers versions, so install
# them with --no-deps and pin the shared deps manually:
.venv/bin/pip install --no-deps qwen-asr==0.0.6 qwen-tts==0.1.1
.venv/bin/pip install -r requirements.txt
./install_dependencies.sh   # optional: DiariZen diarization sub-environment
```

> `qwen-tts` pins `transformers==4.57.3` while `qwen-asr` pins `==4.57.6`; installing both with `--no-deps` and using `transformers==4.57.6` works (verified in a smoke test).
> The `sox` binary is **not** required for the CustomVoice path (only for voice cloning); the import-time "SoX could not be found" warning is harmless. `flash-attn` is optional.

## Usage

```bash
.venv/bin/python pipeline.py input.mkv
```

The result is written to `<input stem>.translated.mkv` next to the input, which is left untouched; `--output out.mkv` or `--in-place` change that. To translate a whole folder at once, use `--folder DIR` — every media file in it is processed and each result lands next to its original. Everything else a batch produces (temp audio/stems, sidecars, dub caches, checkpoints) goes into one hidden `<folder>/.translate/` subfolder, so the picked folder only gains the finished `.translated.mkv` files:

```
<folder>/.translate/
  checkpoint.json        batch progress (completed + in-flight file)
  state.json             persistent done/failed record (kept after a clean batch)
  work/<stem>/           per-file temp dir + stage checkpoint (asr/translation/synthesis)
  files/<stem>/          sidecars, *.dub.wav and <stem>.translated.dubcache/
```

Stage checkpoints are written atomically after extraction/separation, ASR, translation and synthesis, and validated against the source file's identity and the run options. Re-picking a stopped folder (or `--resume`) re-enters the in-flight file at the next unfinished stage instead of redoing ASR, Demucs, translation or TTS. Files whose `.translated.mkv` already exists are skipped. `--full` clears a file's stage checkpoint. Legacy `.translate_checkpoint.json` / `.translate_state.json` files at the folder root are still accepted on resume.

Options:

```
Output & runs
--folder DIR         Batch mode: translate every media file in DIR; each result is
                     written next to its original (<stem>.translated.mkv). Files that
                     already have a <stem>.translated.mkv next to them are skipped, so
                     re-runs never re-translate their results; progress reports each
                     file's position among all files in the folder ([batch 4/5])
--resume             With --folder: continue a stopped batch from its checkpoint
                     (.translate/checkpoint.json in the folder), skipping files that
                     are already translated and resuming the in-flight file at its
                     next unfinished stage; the checkpoint is removed when the batch
                     finishes cleanly
--output PATH        Output MKV path (default: <input stem>.translated.mkv next to the input)
--in-place           Replace the input file with the result
--keep-temp          Keep the temp directory (do not delete on exit)
--quiet              Suppress progress output

Incremental updates (see above)
--update             Rebuild from an edited sidecar using the dubbing cache: only units
                     whose text or voice changed are re-synthesized. Matching re-runs
                     pick this up automatically
--full               Force a full re-render even when the previous sidecar + dub cache
                     could be reused for an incremental update
--update-sidecar F   Sidecar file to read instead of <output stem>.translated.json
--update-qa          Run the QA gates on the rebuild (speech QA + final-track check)
--allow-reseparate   Regenerate missing cached Demucs stems instead of failing
--no-unit-cache      Do not write the per-run dubbing cache

Translation
--translate-model N  Translation model: a directory under models/ or an absolute path
                     (default: Hy-MT3-7B)
--no-full-context    Translate chunk by chunk (legacy path) instead of full-context windows
--glossary FILE      JSON object of terms pinned in every prompt, e.g. {"lighthouse": "маяк"}
--no-qa              Skip all QA gates (back-translation, speech/track round-trips,
                     final-track verification) for faster runs
--language NAME      Output language (default: Russian)
--source-language N  Force the spoken (source) language instead of auto-detecting it
                     (one of the languages Qwen3-ASR supports, e.g. English)

Speech & mix
--speaker NAME       TTS speaker (default: Uncle_Fu); `Clone` copies the voice tone from
                     the original track (requires the Base model)
--no-phrase-level    Synthesize each chunk as one block
--no-steady-delivery  Disable steady delivery (default on): one neutral delivery
                      instruction for all non-fast units plus pitch-level normalization
                      toward the track's median pitch, keeping the dub's intonation
                      as calm and steady as the source
--no-tempo-match     Play every unit at natural speed (default: tempo-match to source pacing)
--max-tempo-shift F  Max speed-up to fit a slot, as a fraction (default: 0.30 = 30%;
                     a unit shorter than its slot is never slowed down; up to 4.0 = 5x
                     for very fast source speech, at some cost to naturalness)
--calibrate-tts-rate Measure the speaker's real chars/sec on a probe line before translating
                     and use it for slot capacities (adds one model load/synthesis cycle;
                     on by default — use --no-calibrate-tts-rate for the static estimate)
--allow-extreme-tempo Unclamp the ×1.45 drift catch-up cap (the ×3.6 tail ratchet
                     for dropped/truncated units runs by default)
--per-speaker-voices Assign a different TTS voice to each diarized speaker (named-speaker
                     mode only; waits for background diarization before synthesis)
--original-volume P  Level (%) of the original voice under the dub (default: 30 ≈ 10 dB
                     under it; 0 removes it). The background always stays at full level
--no-duck            Do not duck the original voice while the dub plays
--target-lufs LUFS   Target integrated loudness (default: auto-match the original track's
                     loudness, measured on the input file as-is so stereo sources are not
                     under-matched; clamped to a safe range)
--no-subtitles       Do not embed translated subtitles (SRT); embedded by default

Source audio & speakers
--no-separate-vocals Use the mixed audio directly for ASR (default: Demucs separation)
--demucs-model NAME  Demucs model (default: mdx_extra; also htdemucs, htdemucs_ft,
                     htdemucs_6s, mdx)
--no-diarize         Disable speaker diarization (single-speaker output)
--num-speakers N     Speaker count for diarization (default: auto-detect)
--diarization-backend B  Diarization backend (default and only: diarizen)

Devices
--device NAME        auto (default; prefers the Apple GPU via MPS/Metal), mps, cuda, or cpu
```

## Vocal separation 🎤

For videos with background music or noise, [Demucs](https://github.com/facebookresearch/demucs) separates the vocals from the accompaniment before transcription, improving ASR accuracy. The vocals stem feeds transcription; the accompaniment stays in the output mix at its original level (the dub replaces the vocals). Separation may take a few seconds longer. Disable with `--no-separate-vocals`; choose a model with `--demucs-model` (default `mdx_extra`).

## Speaker diarization 👥

Speakers are detected with **DiariZen** (BUT Speech@FIT DiariZen toolkit, WavLM Large — model `BUT-FIT/diarizen-wavlm-large-s80-md`), which runs on CPU in an isolated `.venv-diarizen` sub-environment (set up by `install_dependencies.sh`). It starts in the background while ASR, translation and TTS proceed, and is collected before the sidecars are written; its deadline scales with the audio length (3× the duration, at least 5 minutes). If it fails or times out, the run continues in single-speaker mode. The output stays single-voice unless `--per-speaker-voices` is set. Disable with `--no-diarize`; force a count with `--num-speakers N`.

## 🌐 Web UI

```bash
./run_ui.sh   # opens http://127.0.0.1:5000/ (equivalently: .venv/bin/python app.py)
```

The page has:

- 📁 A file picker for the MKV video (up to 2 GB) — click or drag a file onto the card — or **Browse on disk…**, which opens a native file dialog on this machine and saves the dubbed result next to the original (no upload/download) — or a folder chosen with **📁 Browse…**, which opens a native folder dialog on this machine: every video inside is translated in one batch and the results are saved next to the originals on disk (no download links). The folder view shows how many files there are, how many are already translated, which file is being processed, and a per-file checklist as the batch runs.
- 🔍 **Check models** — verifies all five model snapshots are present (✅ all downloaded / ⚠️ N missing); ⬇️ **Download all models** fetches the missing ones into `models/` with a live status log.
- 🎛️ Controls: speaker (default `Uncle_Fu`, or **Clone** to copy the voice from the original track), target language (dropdown, default `Russian`), source language (Auto-detect by default, or any of the 30 languages Qwen3-ASR supports), translation model, original-audio volume slider, subtitle embedding, QA / phrase-level toggles. The Demucs and diarization models are fixed (`mdx_extra` / DiariZen) and no longer offered as UI pickers.
- 📊 **Live progress bar** — stage (Transcribing → Translating → Synthesizing → Mixing), percent and a detail line (current context window, dubbing unit, QA chunk), parsed from the pipeline log and shown above the streaming log.
- ⏹ **Stop / ▶️ Resume** — Stop kills the running pipeline; folder batches keep a checkpoint (`.translate/checkpoint.json`) of the files already translated plus a per-file stage checkpoint in `.translate/work/<stem>/`, and Resume continues from it — the in-flight file resumes at its next unfinished stage. The batch checkpoint is removed once the batch finishes cleanly.
- ⬇️ Download links for the translated MKV, the timestamps sidecar and the subtitles.
- 🧹 **Clean up temp files** — removes all temporary files/folders created by the UI and the pipeline (with confirmation).

The UI shells out to `pipeline.py` in a background thread and streams its output into the page — the same tested CLI logic, nothing reimplemented. Models download via `huggingface_hub.snapshot_download` directly into `models/`.

## How it works ⚙️

Models load **one stage at a time** and are explicitly freed (`del` + `gc.collect()` + cache clear) before the next loads, keeping peak memory at one model's worth: extract/separate → ASR → translate → TTS → assemble/mux. The one exception is the QA round-trips: when the system has ≥24 GB free, the (aligner-free) ASR model stays resident across speech QA, track QA and the final-track gate instead of being loaded and freed three times. For a 30-minute video expect ~45–60 minutes total.

1. **Extract & separate** — `ffmpeg` to 16 kHz mono WAV; Demucs splits vocals/accompaniment.
2. **Transcribe** — Qwen3-ASR with the forced aligner (language auto-detected, word-level timestamps).
3. **Dubbing units** — the transcript splits into **whole sentences** (long ones at a comma or pause, short fragments merged into a neighbour); each unit's *slot* is the time until the next unit starts.
4. **Translate** — Hy-MT3-7B translates the whole transcript **in context windows** (≤2500 source chars each; sequential windows see the previous window's translations for continuity), parsed back into per-unit chunks. An auto-built glossary (≤20 recurring terms, back-translation checked) is pinned into every prompt; a review pass fixes grammar and word choice; an embedding QA gate (pass ≥ 0.80) triggers back-translation retries. Deterministic guards then enforce what prompts alone cannot: a pinned glossary rendering dropped or a number lost/invented (e.g. 42 → 24) blocks the fast path, is named in the review prompt, gets one targeted fix if it survives, and condensation may not reintroduce such an error. `--no-full-context` uses the legacy per-chunk path.
5. **Synthesize & fit** — Qwen3-TTS renders each unit (several per call; `Clone` mode uses the Base model with the original track as reference audio). Audio needing more than ×1.15 of its slot is re-synthesized at fast pace; whatever still overflows is sped up at placement (≤ `--max-tempo-shift`) and pushed if needed — **text is never rewritten to fit**. A unit is never dropped for lack of room: when the cap would push it past the end of the media or truncate its tail there, placement ratchets the tempo cap up automatically (to ≤ 3.6×) so very fast source speech stays complete instead of silent. Unless `--no-qa`, each unit is transcribed back and re-translated with feedback if misheard.
6. **Assemble & mix** — units are placed at their source start times and never overwrite each other (drift + push); tempo matching follows the source pacing. Subtitles (embedded by default) follow the dub. The track is loudness-normalized to the original with an exact gain plus a peak limiter (≤ −2 dBFS), then a final ASR gate scores the finished dub (word coverage ≥ 0.75, similarity ≥ 0.55) into the quality sidecar (`final_track_verification`).
7. **Sidecars & mux** — `<stem>.timestamps.json` (word/segment timing) and `<stem>.translated.json` (per unit: `text`, `source`, source timing, `dub_start`/`dub_end`, `speed`, `drift`, fast pace, `translation_mode`, and the stable `id` + content hashes that `--update` diffs). `ffmpeg` muxes the dub as the primary AAC track with the original copied alongside, then atomically moves it to the output path.

Intermediates live in a temp directory removed on exit unless `--keep-temp`.

## Verification ✅

```bash
ffprobe -v error -show_format -show_streams out.mkv
```

You can also transcribe the output's audio track back with Qwen3-ASR to confirm it contains the translated speech.

## 🧪 Testing

Everything test-related lives in `tests/`; generated artifacts go to `tests/outputs/` (cleaned before each run).

```bash
./run_tests.sh                                  # full suite (asks which translation model to test)
./run_tests.sh --model Hy-MT3-1.8B              # test a single model
./run_tests.sh --structural-only                # structural checks only (no model loading)
make test                                       # pipeline smoke test on tests/test_speech_rate.mkv
make test-models                                # all translation models (skips the menu)
make test-quality                               # dubbing-quality metrics on the pipeline output
```

- **Model-free unit tests** (run first, no GPU): `test_translation_fit` (numbered-output parser, windowing, fit classification), `test_translation_guards` (deterministic glossary/number violation detection, targeted fix, fast-path blocking), `test_dub_cache` (manifest, per-unit audio round-trip, edit→hash diff), `test_update_plan` (the `--update` classifier), `test_update_cli` (flag validation), `test_ui_progress` (progress-bar parser + UI markup).
- **Full-pipeline test** — `tests/test_full_pipeline.py` runs the bundled 5-minute speech-rate ramp (`tests/test_speech_rate.mkv`) end to end and writes quality controls to `tests/outputs/pipeline_test_results.json`.
- **Translation-model checks** — `tests/test_translation_models.py` verifies every model under `models/` (discovery: a `config.json` with a `*ForCausalLM` architecture that is not ASR/TTS): *structural* (complete weights + tokenizer) and *functional* (load and translate a short prompt); per-model results in `tests/outputs/<name>/`.
- **Dubbing quality** — `tests/test_dubbing_quality.py` compares original vs translated tracks: signal (peak/RMS/crest/clipping), loudness (the dub must match the source's integrated loudness within 1 LU — it replaces the dialogue — with a true-peak ceiling), alignment (envelope correlation, speech coverage), tempo (pacing ratio, energy deviation). Exits non-zero below thresholds; `--json` writes a machine-readable report.
- **Speech-rate ramp evaluation** — `tests/eval_speech_rate.py` scores a full run against `tests/test_speech_rate.truth.json` tier by tier when the run artifacts exist.
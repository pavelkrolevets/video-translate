# Qwen3 ASR → TSS Pipeline

Voice-translate an MKV video end-to-end using local Qwen models:

```
MKV video → extract audio → Qwen3-ASR (transcribe) → Qwen3-4B (translate to Russian)
         → Qwen3-TTS CustomVoice (synthesize Russian speech) → mux back into MKV
```

All models run **locally** on your machine (Apple Silicon MPS / CPU). No external
API calls.

## Pipeline stages

| # | Stage | Tool | Output |
|---|-------|------|--------|
| 1 | Audio extraction | `ffmpeg` | 16 kHz mono WAV |
| 2 | Vocal separation (optional) | `Demucs` | vocals + accompaniment stems |
| 3 | Speaker diarization (optional) | `pyannote-audio` | speaker segments (start, end, speaker) |
| 4 | Transcription | `Qwen3-ASR-1.7B` + `Qwen3-ForcedAligner-0.6B` | source text + word-level timestamps |
| 5 | Translation | `Qwen3-8B` (chat template, greedy) | Russian text (whole transcript in context windows, per-unit QA gate) |
| 6 | Speech synthesis | `Qwen3-TTS-12Hz-1.7B-CustomVoice` (named speaker) **or** `Qwen3-TTS-12Hz-1.7B-Base` (Clone) | per-sentence WAV, fitted to its time slot |
| 7 | Timestamps | sidecar JSON | `<stem>.timestamps.json` (includes speaker segments if diarization enabled) |
| 8 | Mux | `ffmpeg` (`-c:v copy`, original audio copied as non-default + AAC Russian track = primary) | a new MKV next to the input (`<stem>.translated.mkv`; input file untouched) |

Each translated sentence is placed at its source timing (fitted to the time until the next
sentence by pace, light time-stretch, or condensing, never cutting into the next one) and mixed
over the original soundtrack: the dub is loudness-matched to the original
dialogue, the separated background (music/effects) stays at its original level, and the original
voice stays faintly audible underneath (`--original-volume`, 30% by default = ~10 dB under the
dub). The translated Russian track is written to a new MKV
next to the input as an additional AAC audio track and marked as the **primary** (default) audio
track; the original audio track(s) are kept as secondary (copied, not re-encoded, marked
non-default). The input file is not modified. Output duration = max(video, audio track).
Word-level timestamps of the source speech are written as a sidecar JSON file
(`<stem>.timestamps.json`) next to the output file.

## Models (stored at project root)

Downloaded snapshots are copied into a `models/` subdirectory so the pipeline does
not depend on the HuggingFace cache. Populate it once with:

```bash
huggingface-cli download Qwen/Qwen3-ASR-1.7B \
  --local-dir models/Qwen3-ASR-1.7B
huggingface-cli download Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --local-dir models/Qwen3-TTS-12Hz-1.7B-CustomVoice
huggingface-cli download Qwen/Qwen3-8B \
  --local-dir models/Qwen3-8B
huggingface-cli download Qwen/Qwen3-ForcedAligner-0.6B \
  --local-dir models/Qwen3-ForcedAligner-0.6B
huggingface-cli download Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --local-dir models/Qwen3-TTS-12Hz-1.7B-Base
```

(If you already have the snapshots in `~/.cache/huggingface/hub/...`, copy them with
`cp -rL` to dereference symlinks.)

| Model | Purpose | Size |
|-------|---------|------|
| `models/Qwen3-ASR-1.7B` | ASR transcription | ~4.4 GB |
| `models/Qwen3-8B` | Translation (Russian) | ~15 GB |
| `models/Qwen3-TTS-12Hz-1.7B-CustomVoice` | TTS synthesis (named speakers) | ~4.2 GB |
| `models/Qwen3-TTS-12Hz-1.7B-Base` | TTS synthesis (Clone) | ~4.2 GB |
| `models/Qwen3-ForcedAligner-0.6B` | Word-level timestamps | ~1.7 GB |

The models are git-ignored (see `.gitignore`); they are not part of the source tree.

## Requirements

- macOS with Apple Silicon (MPS) or Linux/CUDA; Python 3.12
- `ffmpeg` and `ffprobe` on PATH (`brew install ffmpeg`)
- ~18 GB disk for the models (incl. forced aligner), plus room for temp audio

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -U pip
# qwen-asr and qwen-tts pin conflicting transformers versions, so install
# them with --no-deps and pin the shared deps manually:
.venv/bin/pip install --no-deps qwen-asr==0.0.6 qwen-tts==0.1.1
.venv/bin/pip install -r requirements.txt
```

> `qwen-tts` pins `transformers==4.57.3` while `qwen-asr` pins `==4.57.6`.
> Installing both with `--no-deps` and using `transformers==4.57.6` works (verified
> with TTS + ASR + translation in a smoke test).

> The `sox` binary is **not** required for the CustomVoice path (it is only used by
> the voice-cloning `XVectorExtractor`). The import-time "SoX could not be found"
> warning is harmless. `flash-attn` is also optional (manual PyTorch path is used).

## Usage

```bash
.venv/bin/python pipeline.py input.mkv
```

Options:

```
--output PATH        Output MKV path (default: <input stem>.translated.mkv next to the input)
--in-place           Replace the input file with the result (off by default; the input is not modified)
--keep-temp          Keep the temp directory (do not delete on exit)
--no-unit-cache    Do not write the per-run dubbing cache (<output stem>.dubcache/:
                   per-unit dub audio, separated stems, and a manifest with content
                   hashes over each unit's editable fields). The cache lets a later
                   re-render reuse unchanged units instead of redoing the whole video.
--update           Rebuild an existing dub from an edited .translated.json sidecar using
                   the <output stem>.dubcache/ cache: only units whose text or voice
                   changed are re-synthesized (ASR, translation, diarization and Demucs
                   are skipped). A pure timing edit or deletion needs no TTS at all.
--update-sidecar   Read the sidecar from this file instead of the default
                   <output stem>.translated.json next to the output.
--update-qa        With --update: run the QA gates on the rebuild - the speech-QA loop
                   (slot fitting + ASR round-trip, re-translating misheard units) on the
                   re-synthesized units, plus the final-track verification report merged
                   into the quality sidecar. Suppressed by --no-qa.
--allow-reseparate With --update: regenerate the cached Demucs stems from the input when
                   the cache is missing them, instead of failing; the regenerated stems
                   repair the cache for future updates.
--no-full-context  Translate chunk by chunk (legacy path) instead of translating the whole
                   transcript in context windows and splitting it back per chunk
--no-phrase-level  Disable phrase-level synthesis (synthesize each chunk as one block)
--speaker NAME       TTS speaker (default: Uncle_Fu). `Clone` copies the voice tone from the original track (requires the Base model).
--language NAME      TTS output language (default: Russian)
--original-volume P  Level (%) of the original voice under the dub, relative to the
                     loudness-matched dub (30 = ~10 dB under it; 0 removes it; default: 30).
                     The separated background (music/effects) always stays at full level.
--glossary FILE      JSON object of terms to pin in every translation prompt, e.g.
                     {"lighthouse": "маяк"}; overrides the auto-built glossary
--no-qa             Skip the QA gates (translation back-translation verification, the
                    speech/track round-trip checks, and the final translated-track
                    verification) for faster runs
--no-tempo-match    Do not time-stretch the dub. Default is tempo matching: a unit that
                    does not fit its slot is stretched (pitch-preserved) to follow the
                    source pacing instead of pushing later units off their timing.
--max-tempo-shift F Max speed-up of a dub unit to fit its slot, as a fraction
                    (default: 0.30 = at most 30% faster; a unit shorter than its
                    slot is never slowed down - the silence in the slot is the pause)
--no-subtitles     Do not embed translated subtitles (SRT) into the output video.
                   Subtitles are embedded by default.
--device NAME        Compute device for the models: auto (default; prefers the Apple GPU
                     via the MPS/Metal backend), mps, cuda, or cpu
--no-separate-vocals Disable vocal separation (use mixed audio directly for ASR).
                     By default, vocals are separated using Demucs for better accuracy.
--demucs-model NAME Demucs model for vocal separation (default: mdx_extra).
                     Available: htdemucs, htdemucs_ft, htdemucs_6s, mdx_extra, mdx
--quiet              Suppress progress output
```

Example:

```bash
.venv/bin/python pipeline.py input.mkv --keep-temp
```

By default the result is written to `<input stem>.translated.mkv` next to the input file, which is
left untouched. Pass `--output out.mkv` for a custom path, or `--in-place` to replace the input
file itself.

## Vocal separation

For videos with background music or noise, the pipeline automatically separates the vocals from the accompaniment
before transcription. This uses [Demucs](https://github.com/facebookresearch/demucs), a neural
network source separation model, to improve ASR accuracy by removing background music/noise.

**Disable with:** `--no-separate-vocals`

```bash
.venv/bin/python pipeline.py input.mkv --no-separate-vocals
```

**How it works:**

1. Audio is extracted from the video as usual
2. Demucs separates the audio into "vocals" and "accompaniment" stems
3. The vocals stem is used for transcription (cleaner speech)
4. The accompaniment stem stays part of the mixed output at its original level (the dub
   replaces the vocals; the original voice is kept faintly underneath, see `--original-volume`)

**Demucs models:**

| Model | Notes |
|-------|-------|
| `mdx_extra` | MDX Extra model, great quality (default) |
| `htdemucs` | Hybrid transformer model, good quality |
| `htdemucs_ft` | Fine-tuned version, better quality (slower) |
| `htdemucs_6s` | 6-stem model (adds guitar & piano) |

Choose a model with `--demucs-model NAME` (default: `htdemucs`).

**Note:** Vocal separation may take a few seconds longer and requires additional disk space for
the separated tracks.

## Speaker diarization

For videos with multiple speakers, the pipeline can automatically detect who speaks when using
[pyannote-audio](https://github.com/pyannote/pyannote-audio), a leading speaker diarization toolkit.

**Disable with:** `--no-diarize`

```bash
.venv/bin/python pipeline.py input.mkv --no-diarize
```

**Specify number of speakers:**

```bash
.venv/bin/python pipeline.py input.mkv --num-speakers 3
```

**How it works:**

1. Audio is extracted and (optionally) separated into vocals
2. pyannote-audio analyzes the vocals and segments by speaker
3. Speaker timestamps are included in the sidecar JSON output
4. The pipeline remains single-voice (all speakers use the same TTS voice)

Diarization runs on the CPU in the background while ASR, translation and TTS proceed, and is
collected before the sidecars are written; its deadline scales with the audio length (3× the
duration, at least 5 minutes). If it fails or times out, the run continues in single-speaker mode.

**Note:** Speaker diarization may take a few seconds longer and requires downloading the
pyannote-audio model (~50 MB) on first use.

## Web UI

A simple Flask web interface lets you load a video file for translation without touching the CLI:

```bash
./run_ui.sh
```

(equivalently: `.venv/bin/python app.py`). `run_ui.sh` opens the UI in your browser at
http://127.0.0.1:5000/.

Then open <http://127.0.0.1:5000/> in a browser. The page has:

- A compact file picker button for the MKV video (up to 2 GB) — click it or drag a file onto the card.
- A **🔍 Check models** button that re-checks whether all five model snapshots are present and shows
  the result (✅ all downloaded / ⚠️ N models missing).
- A **🧹 Clean up temp files** button that removes all temporary files/folders created by the UI and
  the pipeline (with a confirmation prompt — any not-yet-downloaded output will be lost).
- A **⬇️ Download all models** button (shown when models are missing) that downloads the four model
  snapshots into `models/` with a live status log.
- Speaker (default `Uncle_Fu`; also **Clone** to copy the voice tone from the original track — requires the Base model), target language (dropdown, default `Russian` — English, Chinese, German, French, Italian, Japanese, Korean, Portuguese, Spanish), original-audio volume (slider, default 30% — how much of the source track is mixed under the translation), and chunk-size controls.
- A live status log while the translation runs (in a background thread).
- A download link for the translated MKV and one for the timestamps sidecar JSON.

The UI shells out to `pipeline.py` in a subprocess and streams its progress into the page, so the
same tested CLI logic is used — nothing is reimplemented. Models are downloaded with
`huggingface_hub.snapshot_download` directly into `models/`.

## How it works

1. **Extract** — `ffmpeg -i input.mkv -ac 1 -ar 16000 -c:a pcm_s16le audio.wav`
2. **Transcribe** — `Qwen3ASRModel.from_pretrained(models/Qwen3-ASR-1.7B, forced_aligner=models/Qwen3-ForcedAligner-0.6B)` then
   `transcribe(audio_path, return_time_stamps=True)` (language auto-detected; word-level
   timestamps produced by the forced aligner and written to the sidecar JSON).
3. **Dubbing units** — the transcript is split into **whole sentences** (long ones split at a
   comma or pause, fragments under ~1.2 s merged into a neighbour), so every line is
   translated with its full meaning. The forced aligner drops punctuation, so it is restored
   from the ASR text; runs of zero-length word timings (the aligner sometimes stacks several
   words on one timestamp) are spread back over the speech found in the voice track.
   Each unit's **slot** is the time until the next unit starts.
  4. **Translate (full context, QA gate)** — `Qwen3-8B` with the chat
    template; greedy decode; output stripped of quotes/markdown, repeated words removed.
    The whole transcript is translated **in context windows**: up to 2500 source chars
    per window (one pass for short transcripts), sequential windows see the previous
    window's last translations for continuity. The model translates numbered segments
    and answers one line per segment (`N: translation`), which is parsed back into
    per-unit chunks; a window that does not parse is retried once with sampling and
    then falls back to per-chunk translation for its units. `--no-full-context` uses
    the legacy per-chunk path (sliding-window context) instead. Each unit then goes
    through:
    - **Glossary** — up to 20 recurring names and key terms extracted once from the
      full transcript and pinned into every prompt; each proposed rendering is
      back-translated and dropped if it does not map back to the source term, and
      `--glossary FILE` pins your own terms.
    - **Slot alignment** — each chunk's length is checked against its slot capacity
      (what the voice can say in the slot at natural pace): "fits", "stretch"
      (placement tempo-match covers it), or "suspect" (beyond the tempo ceiling
      × 1.15 — likely window bleed), and suspect chunks are re-translated on their
      own. Length is never a translation constraint: nothing is rephrased or
      condensed to fit.
    - **Review** — the model re-reads its own translation against the source and fixes
      grammatical errors, wrong word choice, and awkward phrasing (skipped when the
      chunk already passes the semantic QA gate).
    - **QA gate** — a multilingual sentence-embedding model scores the meaning match
      between the source and the translation (pass ≥ 0.80). A failing translation is
      back-translated (word overlap is logged and breaks ties) and re-translated with
      explicit instructions (up to 2 retries); the best-scoring candidate is kept, so a
      retry never replaces a better translation. Use `--no-qa` to skip this step.
5. **Synthesize and fit** — `Qwen3TTSModel.from_pretrained(models/Qwen3-TTS-12Hz-1.7B-CustomVoice)`,
   `generate_custom_voice(texts, speaker="Uncle_Fu", language="Russian")`, several units per
   call. With `--speaker Clone`, the Base model is loaded instead and `generate_voice_clone(text,
   ref_audio=<original track>, x_vector_only_mode=True)` is used — this copies the voice tone from
    the original speech. Each unit's audio is **measured against its slot**: one that would need
    more than ×1.15 is re-synthesized at a fast pace (`instruct`, named speakers only; ~×1.16).
    One that still needs more than the max speed-up gets a second rendition (TTS length varies
    by up to ~20% between samples); the text is **never rewritten to fit** — whatever still
    overflows is sped up at placement and pushed if needed, and units shorter than their slot
    simply pause. Unless `--no-qa`, each unit is also transcribed back and re-translated with
    feedback if misheard (meaning-focused, never a length demand); the final track check never
    lets a re-translation undo a unit's fit.
  6. **Assemble** — each unit is placed at its source start time and **never overwrites
     another**: if the previous unit is still playing, it starts right after it (drift).
     Tempo matching (default) then follows the source pacing: a unit longer than its slot
     is sped up (pitch-preserved) by at most ×1.3 (`--max-tempo-shift`), and pushed units
     catch up while their drift is large; a shorter one is never slowed down — it plays
     at natural speed and the silence in the slot is the pause. `--no-tempo-match` plays
     every unit at its natural speed. The track is built to the video duration (silence-filled).
     Subtitles (embedded by default; `--no-subtitles` skips them) follow the dub: each unit is split
     into cues of at most two 42-character lines. The dub is then mixed over the
     original soundtrack (see above) and normalized to the original's loudness with an exact
     gain followed by a peak limiter (≤ −2 dBFS), so the gain cannot clip.
     A final ASR gate (unless `--no-qa`) then transcribes the finished dub stem and scores
     it against the intended translation — word coverage ≥ 0.75 and similarity ≥ 0.55 —
     so cut-off or garbled dubbing is flagged in the quality sidecar
     (`final_track_verification`), with per-unit windows localizing the failure.
7. **Timestamps** — word/segment-level timing (`{text, start_time, end_time}`) is
   serialized to `<stem>.timestamps.json` next to the video file. `<stem>.translated.json`
   lists each dubbing unit: the translation and its source sentence (`text`, `source`), the
   source timing, where the dub plays (`dub_start`, `dub_end`), the applied `speed`, its
   natural length, `drift`, whether it used the fast pace, and the `translation_mode`
   (`full_context` or `per_chunk`) it was produced with.
8. **Mux** — `ffmpeg -i input.mkv -i translated.wav -c:v copy -map 0:v -map 0:a -map 1:a \
   -c:a:0 copy -disposition:a:0 -default -c:a:1 aac -b:a:1 192k \
   -metadata:s:a:1 language=rus -disposition:a:1 default <temp_output>` then atomically moved to
   the output path (`<stem>.translated.mkv` next to the input; the input file is not touched).
   (original audio track(s) kept and copied as secondary/non-default; Russian track added as the
   sole primary/default).

Intermediates (audio WAV + translated WAV) live in a temp directory that is removed
on exit unless `--keep-temp` is set.

## Model staging (memory-efficient execution)

The pipeline loads models **sequentially**, one stage at a time, rather than all at once:

```
Stage 1: extract audio → load ASR → transcribe → free ASR
Stage 2: load translator → translate (full-context windows + QA gate) → free translator
Stage 3: load TTS → synthesize → free TTS
Stage 4: assemble, blend, mux (no models needed)
```

Each model is explicitly freed (`del` + `gc.collect()` + device cache clear) before the
next one loads. This keeps peak memory at **one model's worth**, so the pipeline runs on
hardware that cannot fit ASR + translator + TTS simultaneously. For a 30-minute video,
expect ~45–60 minutes total runtime (mostly the three translation passes per chunk).

## Verification

After a run, confirm the output with:

```bash
ffprobe -v error -show_format -show_streams out.mkv
```

You can also transcribe the output's audio track back with Qwen3-ASR to confirm
it contains Russian speech.

## Testing translation models

Everything test-related lives in `tests/`: the runner, the 30-second test
input (`tests/test_input.mkv`), and per-model outputs (`tests/outputs/`).

`tests/test_translation_models.py` checks every translation model downloaded
into `models/` (same discovery rules as the web UI: a `config.json` with a
`*ForCausalLM` architecture that is not an ASR/TTS model):

- **structural** — `config.json`, tokenizer files, and a complete set of
  weights (single `model.safetensors`, or a sharded index whose every shard
  is present);
- **functional** — the model is loaded (`AutoTokenizer` +
  `AutoModelForCausalLM`, as in the pipeline) and asked to translate a short
  English prompt into Russian; the output must be non-empty.

Each model's results are written to its own subdirectory, whether it passes or
fails (on failure the error is recorded), so output files are always distinct
per model:

```
tests/outputs/<name>/translated.txt   — the translated text (or the error on failure)
tests/outputs/<name>/translated.json  — prompt, translation, timing, device, dtype
tests/outputs/<name>/translated.mkv  — the test clip translated end to end with that model
```

```bash
./run_tests.sh                                        # ask which model(s) to test, then run
./run_tests.sh --structural-only                      # skip loading the models
./run_tests.sh --model Qwen3-8B                        # test a single model
make test-models                                       # test all models (skips the menu)
make test                                                # pipeline smoke test on tests/test_speech_rate.mkv
```

## Measuring dubbing quality

`tests/test_dubbing_quality.py` compares an original track with its translated
counterpart and reports objective quality metrics:

- **signal** — peak/RMS/crest level and clipping rate
- **loudness** — integrated LUFS, true peak, and LRA (EBU R128) of both tracks
- **alignment** — speech-activity envelope correlation, best lag, and speech-time
  overlap between the two tracks
- **tempo** — pacing ratio (translated speech time / source speech time) and the
  maximum per-frame energy deviation

Each metric is checked against a threshold; the script exits non-zero if any
check fails, and writes a machine-readable report with `--json`.

```bash
# Compare two files directly
.venv/bin/python tests/test_dubbing_quality.py original.wav translated.wav

# Or evaluate the pipeline's test output end to end
make test-quality
```

The functional check loads each model in turn (this takes a while for the
larger ones) and frees it before moving on to the next.

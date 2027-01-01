"""Translate module."""

from __future__ import annotations

import gc
import json
import re
from pathlib import Path
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
from .config import *
from .util import log
from .text import (clean_translation, _fix_repeated_words, _words, _text_similarity,
                   _dice_on_ngrams)


# Module-level cache for the multilingual sentence-embedding model (model,
# tokenizer, device). Populated lazily by _load_embedding_model(); reset to
# None-valued entries by _free_embedding_model(). "failed" remembers a failed
# load so every QA call doesn't retry it (each retry is a Hub round-trip).
_embed_state: dict = {"model": None, "tokenizer": None, "device": None, "failed": False}


def _is_oom(exc: BaseException) -> bool:
    """True for CUDA/MPS out-of-memory errors (MPS raises RuntimeError, not
    torch.OutOfMemoryError, so the message is checked too)."""
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    return "out of memory" in str(exc).lower()


def _clear_device_cache() -> None:
    """Collect garbage and empty the device cache so a retried allocation can
    reuse memory freed by a failed (e.g. OOM) attempt."""
    gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def _load_embedding_model(device: str) -> bool:
    """Load the multilingual sentence-embedding model (cached at module level).

    The run's compute device (the GPU when one is available) is preferred so QA
    scoring does not sit on the CPU; if the model cannot load there (e.g. a GPU
    memory/OOM hiccup), CPU is tried as a fallback before giving up. Returns True
    if the model is available (already loaded or just loaded).
    """
    if _embed_state["model"] is not None:
        return True
    if _embed_state["failed"]:
        return False
    last_err: Exception | None = None
    # Prefer the requested (GPU) device, then fall back to CPU. dict.fromkeys
    # dedupes while preserving order, so device == "cpu" is only tried once.
    for dev in dict.fromkeys((device, "cpu")):
        tok = None
        model = None
        try:
            dtype = torch.float32 if dev == "cpu" else torch.bfloat16
            tok = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_ID)
            model = AutoModel.from_pretrained(EMBEDDING_MODEL_ID, dtype=dtype, device_map=dev)
            model.eval()
            _embed_state.update(model=model, tokenizer=tok, device=dev)
            return True
        except Exception as e:  # noqa: BLE001
            last_err = e
            # Drop the partially allocated weights before the next attempt:
            # without this the locals keep them alive while the fallback load
            # allocates a second copy on top of the first.
            del tok, model
            _clear_device_cache()
    _embed_state["failed"] = True
    log(f"  WARNING: could not load embedding model {EMBEDDING_MODEL_ID!r} ({last_err}); "
        "translation QA falls back to back-translation overlap only")
    return False

def _free_embedding_model():
    """Free the embedding model and clear the device cache (MPS memory budget)."""
    _embed_state.update(model=None, tokenizer=None, device=None, failed=False)
    _clear_device_cache()

def _embedding_similarity(a: str, b: str, device: str = "cpu") -> float | None:
    """Cosine similarity between two texts under a multilingual sentence-embedding model.

    Both texts are encoded in one batched forward pass (mean-pooled, L2-normalized),
    so the score is the plain dot product of the two embeddings. `device` is the run's
    compute device so the embedding model runs on the GPU when one is available (it
    falls back to CPU if it cannot load there). Returns 0.0 when either text is empty,
    and None when the model is unavailable, so the caller can fall back to another
    signal instead of failing every translation.
    """
    if not a.strip() or not b.strip():
        return 0.0
    if not _load_embedding_model(device):
        return None
    try:
        inputs = _embed_state["tokenizer"]([a, b], padding=True, truncation=True,
                                          max_length=512, return_tensors="pt")
        inputs = {k: v.to(_embed_state["device"]) for k, v in inputs.items()}
        with torch.no_grad():
            out = _embed_state["model"](**inputs)
        mask = inputs["attention_mask"].unsqueeze(-1).to(out.last_hidden_state.dtype)
        summed = (out.last_hidden_state * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        emb = summed / counts
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
        return float(torch.dot(emb[0], emb[1]).item())
    except Exception as e:  # noqa: BLE001
        # Any failure (OOM included) is not a low score: returning 0.0 would
        # send every caller into back-translation/retry generation on top of
        # the failure that caused it. Signal "unavailable" so callers fall
        # back to the lexical check instead.
        if _is_oom(e):
            _clear_device_cache()
        return None

def _model_inputs(inputs):
    """Keep only the inputs the model forward/generate accepts.

    Some tokenizers (e.g. HunYuan's, used by Hy-MT3) also return
    token_type_ids, which causal-LM models reject in generate() with
    "model_kwargs are not used by the model". Text-only generation needs
    just input_ids and attention_mask.
    """
    return {k: inputs[k] for k in ("input_ids", "attention_mask") if k in inputs}


def _generate(trans_model, trans_tok, messages, device, max_new_tokens,
              temperature: float | None = None, top_p: float | None = None):
    """Generate LLM response with token-level timing.

    Greedy (do_sample=False) by default. Passing `temperature` switches the call
    to sampling, which QA retries use: a greedy retry reproduces a rejected
    candidate verbatim, so the retry loop cannot escape a bad first draft.
    """
    prompt = trans_tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = _model_inputs(trans_tok(prompt, return_tensors="pt").to(device))
    gen_kwargs = {"max_new_tokens": max_new_tokens, "do_sample": False}
    if temperature is not None:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = temperature
        if top_p is not None:
            gen_kwargs["top_p"] = top_p
    try:
        with torch.no_grad():
            output_ids = trans_model.generate(**inputs, **gen_kwargs)
    except Exception as e:  # noqa: BLE001
        if not _is_oom(e):
            raise
        # A single prompt cannot be split; clear the cache and retry once so
        # fragmentation from earlier calls does not abort the whole stage.
        _clear_device_cache()
        with torch.no_grad():
            output_ids = trans_model.generate(**inputs, **gen_kwargs)
    new_ids = output_ids[0][inputs["input_ids"].shape[1]:]
    raw = trans_tok.decode(new_ids, skip_special_tokens=True)
    cleaned = clean_translation(raw)
    return _fix_repeated_words(cleaned)

def _generate_batch_once(trans_model, trans_tok, messages_list: list[list[dict]], device,
                         max_new_tokens: int, temperature: float | None = None,
                         top_p: float | None = None) -> list[str]:
    """One left-padded batched generate() for a bounded sub-batch."""
    prompts = [trans_tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False) for m in messages_list]
    inputs = _model_inputs(trans_tok(prompts, return_tensors="pt", padding=True, padding_side="left").to(device))
    gen_kwargs = {"max_new_tokens": max_new_tokens, "do_sample": temperature is not None}
    if temperature is not None:
        gen_kwargs["temperature"] = temperature
        if top_p is not None:
            gen_kwargs["top_p"] = top_p
    with torch.no_grad():
        output_ids = trans_model.generate(**inputs, **gen_kwargs)
    new_ids = output_ids[:, inputs["input_ids"].shape[1]:]
    raws = trans_tok.batch_decode(new_ids, skip_special_tokens=True)
    return [_fix_repeated_words(clean_translation(raw)) for raw in raws]


def _generate_batch_resilient(trans_model, trans_tok, messages_list: list[list[dict]], device,
                              max_new_tokens: int, temperature: float | None = None,
                              top_p: float | None = None) -> list[str]:
    """Generate a sub-batch, splitting it in half on OOM down to single prompts.

    KV cache and prefill logits scale with batch x sequence length, so a batch
    that fits at batch 4 may not fit at batch 8 when prompts are long (or when
    the embedding model is co-resident). Halving recovers from that instead of
    aborting the run; a lone prompt gets one cache-cleared retry, then the
    error propagates.
    """
    try:
        return _generate_batch_once(trans_model, trans_tok, messages_list, device,
                                    max_new_tokens, temperature, top_p)
    except Exception as e:  # noqa: BLE001
        if not _is_oom(e):
            raise
        _clear_device_cache()
        if len(messages_list) == 1:
            return _generate_batch_once(trans_model, trans_tok, messages_list, device,
                                        max_new_tokens, temperature, top_p)
        mid = len(messages_list) // 2
        return (_generate_batch_resilient(trans_model, trans_tok, messages_list[:mid], device,
                                          max_new_tokens, temperature, top_p)
                + _generate_batch_resilient(trans_model, trans_tok, messages_list[mid:], device,
                                            max_new_tokens, temperature, top_p))


def _generate_batch(trans_model, trans_tok, messages_list: list[list[dict]], device,
                    max_new_tokens: int, temperature: float | None = None,
                    top_p: float | None = None) -> list[str]:
    """Generate one response per message list in bounded batched calls.

    Independent generations (glossary back-translations, per-unit re-translations,
    suspect re-rolls) go over as left-padded batches of TRANSLATE_BATCH_SIZE
    instead of one call per item, which keeps the GPU busy without handing
    generate() the whole set at once: callers pass every suspect / misheard /
    failed unit, and an unbounded batch's KV cache and prefill logits OOM on
    long videos even when the model itself fits. Cleaning mirrors _generate;
    sampling mirrors its temperature/top_p behaviour. Order is preserved.
    """
    if not messages_list:
        return []
    size = max(1, TRANSLATE_BATCH_SIZE)
    out: list[str] = []
    for start in range(0, len(messages_list), size):
        out.extend(_generate_batch_resilient(
            trans_model, trans_tok, messages_list[start:start + size], device,
            max_new_tokens, temperature, top_p))
    return out

def _backtranslate(trans_model, trans_tok, text: str, source_lang: str, target_lang: str,
                   device, verbose: bool) -> str:
    """Translate the (target-language) translation back to the source language for QA verification."""
    messages = [
        {"role": "system", "content": f"You are a translator. Translate the following {target_lang} text into {source_lang}. Preserve the meaning exactly, do not improve or polish it."},
        {"role": "user", "content": text},
    ]
    return _generate(trans_model, trans_tok, messages, device, DEFAULT_MAX_NEW_TOKENS_BACKTRANSLATE)

def _retry_translation(trans_model, trans_tok, chunk: str, source_lang: str,
                       target_lang: str, device, verbose: bool,
                       brief: str, attempt: int, feedback: str = "") -> str:
    """Re-translate a chunk with an explicit instruction to preserve the meaning.

    `feedback` is the back-translation of the rejected candidate ("what your last
    output actually says in the source language"): showing the model its own meaning
    drift gives the retry a direction instead of repeating the same generic prompt.
    Samples (temperature/top_p from config) so the retry differs from the candidate
    it is replacing.
    """
    brief_block = (f"\n\n---CONTEXT BRIEF (what the whole video is about; go with it, do not lose it)---\n{brief}"
                   if brief else "")
    feedback_block = (f"\n\nYour previous output meant this in {source_lang} "
                      f"(back-translated): {feedback}\nThat does not match the source. "
                      f"Produce a translation whose meaning matches the source exactly."
                      if feedback else "")
    messages = [
        {"role": "system", "content": f"You are a professional translator. Translate the following {source_lang} text into {target_lang}, preserving the meaning exactly. Output ONLY the {target_lang} translation, nothing else. This is attempt {attempt}.{feedback_block}{brief_block}"},
        {"role": "user", "content": chunk},
    ]
    new_translation = _generate(trans_model, trans_tok, messages, device,
                                DEFAULT_MAX_NEW_TOKENS_TRANSLATE,
                                temperature=QA_RETRY_TEMPERATURE, top_p=QA_RETRY_TOP_P)
    new_translation = _fix_repeated_words(new_translation)
    return new_translation

def _qa_gate(trans_model, trans_tok, chunk: str, translation: str, source_lang: str,
             target_lang: str, device, verbose: bool, max_retries: int = 2,
             brief: str = "") -> tuple[str, bool]:
    """QA gate: score the translation, retry while it scores low, keep the best candidate.

    Primary signal: a multilingual sentence-embedding model scores the cosine
    similarity of the source chunk and the translation itself — a direct
    cross-lingual meaning check that catches wrong key terms, dropped negations,
    and fragments (calibration in config.SEMANTIC_QA_THRESHOLD).

    Secondary signal: back-translate and compare word/character overlap with the
    source. On short spoken lines this is noisy (median ~0.42 even for acceptable
    translations), so it no longer vetoes on its own: it is logged for failing
    candidates, breaks ties between them, and decides only when the embedding
    model is unavailable (then with BACKTRANSLATE_SIMILARITY_THRESHOLD).

    A failing candidate is re-translated with explicit instructions (up to
    `max_retries` times); a retry never replaces a better-scoring earlier
    candidate, so the reviewed translation survives unless a retry beats it.
    Returns (best translation, passed).
    """
    best_key: tuple[float, float] | None = None
    best_text = translation
    for attempt in range(max_retries + 1):
        semantic = _embedding_similarity(chunk, translation, device)
        lexical = None
        back = ""
        if semantic is None or semantic < SEMANTIC_QA_THRESHOLD:
            back = _backtranslate(trans_model, trans_tok, translation, source_lang, target_lang,
                                  device, verbose)
            lexical = _text_similarity(chunk, back)
        if semantic is not None:
            passed = semantic >= SEMANTIC_QA_THRESHOLD
            key = (semantic, lexical if lexical is not None else 1.0)
        else:
            passed = lexical >= BACKTRANSLATE_SIMILARITY_THRESHOLD
            key = (lexical, 0.0)
        if best_key is None or key > best_key:
            best_key, best_text = key, translation

        lex_s = f"{lexical:.2f}" if lexical is not None else "n/a"
        sem_s = f"{semantic:.2f}" if semantic is not None else "n/a"
        if passed:
            log(f"    QA pass (lexical: {lex_s}, embedding: {sem_s})", verbose)
            return translation, True
        log(f"    QA fail (lexical: {lex_s}, embedding: {sem_s})"
            f"{', retrying ...' if attempt < max_retries else ''}", verbose)
        if attempt == max_retries:
            break
        # The retry sees what its own output actually meant (back-translation of the
        # rejected candidate) and samples a different translation instead of
        # greedily reproducing the same one.
        new_translation = _retry_translation(trans_model, trans_tok, chunk, source_lang,
                                             target_lang, device, verbose, brief,
                                             attempt + 2, feedback=back)
        if not new_translation.strip() or new_translation.strip() == translation.strip():
            log("    QA: retry produced the same text, stopping", verbose)
            break
        translation = new_translation

    log(f"    QA: kept best candidate (score {best_key[0]:.2f})", verbose)
    return best_text, False

def _condense_messages(chunk: str, translation: str, budget_chars: int,
                       source_lang: str, target_lang: str, brief: str = "") -> list[dict]:
    """Compression prompt for a unit whose length would force an unplayable speed.

    The dub voice can say at most `budget_chars` characters in this slot at a pace
    that stays intelligible; the model compresses the existing translation (not a
    fresh re-translation): core meaning, facts, numbers and names stay, modifiers
    and redundant clauses go. Established words only - the same anti-coinage rule
    as the review pass.
    """
    system = (
        f"You are a dubbing editor. The {target_lang} line below must be spoken in a short "
        f"video slot, and the voice can fit only about {budget_chars} characters into it at "
        f"a pace that stays intelligible. Compress the line to at most {budget_chars} "
        f"characters: keep the core meaning and every key fact, number and name; drop "
        f"modifiers, hedging and redundant clauses. Count the characters - an over-length "
        f"line will be discarded. Use only well-established words - "
        f"never invent one. Output ONLY the compressed {target_lang} line."
    )
    if brief:
        system += (
            "\n\n---CONTEXT BRIEF (what the whole video is about; go with it, do not lose it)---\n"
            f"{brief}\n"
        )
    user = (
        f"---SOURCE ({source_lang}):\n{chunk}\n\n"
        f"---CURRENT {target_lang} LINE ({len(translation)} chars, too long for the slot):\n"
        f"{translation}\n\n"
        f"Compress it to at most {budget_chars} characters. Output only the compressed line."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

def _condense_gate(trans_model, trans_tok, chunk: str, condensed: str, source_lang: str,
                   target_lang: str, device, verbose: bool) -> tuple[bool, float | None]:
    """One-shot relaxed meaning check for a condensed candidate (no retries).

    Condensation drops modifiers by design, so it is scored against relaxed floors
    instead of the normal QA gate: embedding similarity to the source when the
    embedder is available, otherwise back-translation overlap. A failed candidate
    never replaces the original - placement then ratchets exactly as before.
    Returns (passed, score or None).
    """
    semantic = _embedding_similarity(chunk, condensed, device)
    if semantic is not None:
        return semantic >= CONDENSE_SEMANTIC_FLOOR, semantic
    back = _backtranslate(trans_model, trans_tok, condensed, source_lang, target_lang,
                          device, verbose)
    lexical = _text_similarity(chunk, back)
    return lexical >= CONDENSE_LEXICAL_FLOOR, lexical

def _slot_length_target(source_chunk: str, cap: float) -> int | None:
    """Char budget for a chunk whose natural-pace capacity is below its source length.

    Translations are typically at least as long as the source, so a capacity at
    or below the source length means the slot will overflow at natural pace:
    the first translation (not just suspect re-rolls and condensation) should
    be told the budget up front. Returns None when no budget is needed.
    """
    if cap <= 0 or cap > len(source_chunk):
        return None
    return max(20, int(cap * SUSPECT_LENGTH_FACTOR))


def _maybe_condense(trans_model, trans_tok, chunk: str, cand: str, cap: float,
                    source_lang: str, target_lang: str, brief: str, device, verbose: bool,
                    idx: int, n: int) -> tuple[str, bool]:
    """Compress an extreme-overflow unit (greedy, sampled, then stricter-budget).

    A unit longer than capacity x CONDENSE_OVERFLOW_FACTOR would have to be played
    back at more than that speed to fit its slot - a speed no time-stretch keeps
    intelligible. A candidate is kept if it fits the char budget
    (capacity x CONDENSE_TARGET_FACTOR) and passes the relaxed meaning gate; if
    no attempt fits the budget, the shortest gate-passing candidate is kept
    (it still lowers the placement speed). The third attempt re-asks against a
    25% stricter budget, since two attempts at the same budget often stall at
    the same over-length line. At most three attempts are made. Returns (text,
    condensed); on any failure the full line stays and placement ratchets
    exactly as before, so this is never worse than not trying.
    """
    if cap <= 0 or len(cand) <= cap * CONDENSE_OVERFLOW_FACTOR:
        return cand, False
    budget = max(20, int(cap * CONDENSE_TARGET_FACTOR))
    log(f"  [{idx+1}/{n}] {len(cand)} chars vs capacity {cap:.0f}: "
        f"extreme overflow - condensing to <= {budget} chars", verbose)
    # Chain at most three compressions: a small model rarely jumps from a
    # 190-char line to a 30-char budget in one pass, but a gate-passing
    # compression can be compressed again toward the budget. Greedy first,
    # then sampled (a greedy retry reproduces the same line), then a third
    # sampled attempt against a 25% stricter budget for chains that stall.
    # Chaining stops at the first gate failure or non-progress. If no attempt
    # fits its budget, the shortest gate-passing candidate is kept - any such
    # candidate is shorter than the full line and lowers the placement speed.
    current = cand
    best: str | None = None
    for attempt in range(3):
        attempt_budget = budget if attempt < 2 else max(20, int(budget * 0.75))
        kwargs = {} if attempt == 0 else {"temperature": QA_RETRY_TEMPERATURE,
                                          "top_p": QA_RETRY_TOP_P}
        msgs = _condense_messages(chunk, current, attempt_budget, source_lang,
                                  target_lang, brief)
        condensed = _fix_repeated_words(
            _generate(trans_model, trans_tok, msgs, device,
                      DEFAULT_MAX_NEW_TOKENS_TRANSLATE, **kwargs)
        ).strip()
        if not condensed:
            log(f"    condensation attempt {attempt + 1}: no output", verbose)
            break
        ok, score = _condense_gate(trans_model, trans_tok, chunk, condensed,
                                   source_lang, target_lang, device, verbose)
        score_s = f"{score:.2f}" if score is not None else "n/a"
        if not ok:
            log(f"    condensation attempt {attempt + 1} failed the meaning gate "
                f"({score_s})", verbose)
            break
        if len(condensed) <= attempt_budget:
            log(f"    condensed {len(cand)} -> {len(condensed)} chars "
                f"(meaning {score_s}): keeping the compressed line", verbose)
            return condensed, True
        if len(condensed) >= len(current):
            log(f"    condensation attempt {attempt + 1}: {len(condensed)} chars, "
                f"no progress over {len(current)}", verbose)
            break
        log(f"    condensation attempt {attempt + 1}: {len(condensed)} chars "
            f"> budget {attempt_budget} (meaning {score_s}); compressing again", verbose)
        if best is None or len(condensed) < len(best):
            best = condensed
        current = condensed
    if best is not None:
        log(f"    condensed {len(cand)} -> {len(best)} chars (over budget, "
            f"but shorter and gate-passing): keeping the compressed line", verbose)
        return best, True
    log("    condensation produced no usable line: keeping the full line", verbose)
    return cand, False

_ALT_SPLIT_RE = re.compile(r"\s+(?=\d+[.)]\s)")


def _first_alternative(value: str) -> str:
    """First rendering when a value lists several numbered alternatives on one line.

    A weak model answers a single-rendering prompt with a sense list
    ("режим мигания 2. схема миганий 3. ..."): pinning the whole blob would
    spread a nonsense rendering into every prompt, so only the first
    alternative is a candidate. A leading "1." and decimals ("1.5") are
    not split on.
    """
    parts = _ALT_SPLIT_RE.split(value.strip(), maxsplit=1)
    # Strip a leading "1. " only when a space follows the number: the line
    # prefix regex would also eat the "1." of a decimal ("1.5").
    first = re.sub(r"^\s*\d+[.)]\s+", "", parts[0]).strip().strip("*\"'«» ").strip()
    return first


def _parse_term_pairs(raw: str) -> dict[str, str]:
    """Parse a {"term": "translation"} reply, salvaging complete pairs from a truncated one."""
    cleaned = re.sub(r"^```(?:json)?\s*", "", clean_translation(raw))
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    if start != -1:
        try:
            obj = json.loads(cleaned[start:cleaned.rfind("}") + 1])
            if isinstance(obj, dict):
                return {str(k).strip(): _first_alternative(v) for k, v in obj.items()
                        if isinstance(v, str) and str(k).strip() and _first_alternative(v)}
        except json.JSONDecodeError:
            pass
    return {k.strip(): _first_alternative(v) for k, v in
            re.findall(r'"([^"\n]+)"\s*:\s*"([^"\n]+)"', cleaned)
            if k.strip() and _first_alternative(v)}


def _term_round_trips(term: str, back: str, semantic: float | None = None) -> bool:
    """True if a back-translated rendering reproduces the source term.

    Lexical check first (word-set inclusion or character n-gram Dice). The term and
    its back-translation are both in the source language, so a semantic match also
    counts: correct renderings whose wording differs ("lighthouse" -> "маяк" -> back
    "beacon") pass on meaning instead of being dropped and left to hallucination.
    """
    t, b = _words(term), _words(back)
    if t and (t <= b or _dice_on_ngrams(term.lower(), back.lower()) >= 0.7):
        return True
    return semantic is not None and semantic >= TERM_BACKTRANSLATE_EMBED_THRESHOLD


def _term_backtranslate_messages(rendering: str, source_lang: str, target_lang: str) -> list[dict]:
    """Back-translation prompt for one proposed term rendering (glossary QA)."""
    return [
        {"role": "system", "content": f"Translate the user's {target_lang} term into {source_lang}. "
                                      "Output only the translation."},
        {"role": "user", "content": rendering},
    ]


def _term_candidates_messages(term: str, failed_rendering: str, failed_back: str, excerpt: str,
                              source_lang: str, target_lang: str) -> list[dict]:
    """Best-of-N retry prompt for a term whose first rendering failed the round-trip check.

    Asks for up to GLOSSARY_TERM_CANDIDATES distinct established renderings in one
    reply (numbered lines) instead of a single alternative: a weak model's second
    guess is often as wrong as its first, so the retry keeps the best candidate
    that round-trips rather than betting on one. The failed rendering and its
    back-translation are named explicitly - showing the model what its previous
    attempt actually meant gives the retry a direction (the term-level analogue of
    `_retry_translation`'s feedback block). Without it, a weak model re-proposes
    the same wrong rendering and the term is dropped - leaving the translator to
    fill the vacuum with a hallucinated one ("lighthouse" -> "фароль").
    """
    n = GLOSSARY_TERM_CANDIDATES
    feedback = (f" A previous attempt rendered it as \"{failed_rendering}\", which "
                f"back-translates to \"{failed_back}\" - that is not the term.") if failed_rendering else ""
    return [
        {"role": "system", "content": f"Translate the {source_lang} term \"{term}\" into {target_lang} "
                                      "the way a professional dubbing translator would render it in the "
                                      "transcript below. Prefer the established equivalent of the term."
                                      + feedback +
                                      f" List up to {n} distinct established {target_lang} renderings, "
                                      "one per line, numbered 1., 2., ... Use only well-established "
                                      "words - never invent one. Output only the numbered lines."
                                      "\n\n---TRANSCRIPT EXCERPT---\n" + excerpt},
        {"role": "user", "content": term},
    ]


_CAND_LINE_RE = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s*")


def _parse_candidate_lines(raw: str, limit: int) -> list[str]:
    """Parse a numbered candidate list ("1. маяк") into clean rendering strings.

    Candidates on one line ("1. маяк 2. световой сигнал") are split at each
    mid-line number, mirroring _numbered_lines for translation windows: a
    one-line reply must not collapse into a single blob candidate.
    """
    out: list[str] = []
    for line in raw.splitlines():
        for part in _ALT_SPLIT_RE.split(line.strip()):
            part = _CAND_LINE_RE.sub("", part.strip()).strip().strip("*\"'«» ").strip()
            if part and part not in out:
                out.append(part)
            if len(out) >= limit:
                return out
    return out


def build_glossary(trans_model, trans_tok, source_text: str, target_lang: str,
                   device, verbose: bool, source_lang: str = "English",
                   user_glossary: dict[str, str] | None = None) -> tuple[dict[str, str], list[str]]:
    """Build the term map pinned into every translation prompt.

    The model proposes at most GLOSSARY_MAX_TERMS recurring names and key terms with
    their in-context renderings (parsed tolerantly, so a truncated reply still yields
    its complete pairs). Each rendering is then back-translated on its own and kept
    only if it maps back to the source term: a small model can confidently propose a
    wrong rendering (e.g. "lighthouse" -> "фарфор"/"фонарь"), and pinning it into every
    prompt would spread the error to the whole video. A failed rendering gets one
    best-of-N retry (up to GLOSSARY_TERM_CANDIDATES established alternatives, the
    best round-tripping one kept); a term whose candidates all fail is dropped and
    reported as risky so the translation stage can review every chunk that mentions
    it. `user_glossary` entries (--glossary FILE) are trusted as-is and take
    precedence. Returns (glossary, risky_terms).
    """
    user_glossary = {k: v for k, v in (user_glossary or {}).items() if k.strip() and v.strip()}
    if len(source_text) > GLOSSARY_MAX_SOURCE_CHARS:
        source_text = source_text[:GLOSSARY_MAX_SOURCE_CHARS]

    system_prompt = (
        f"You build a terminology glossary for a dubbing translator working from {source_lang} "
        f"into {target_lang}. From the transcript, pick at most {GLOSSARY_MAX_TERMS} terms that "
        "recur or must be rendered consistently: proper names (people, places, organizations) "
        "and the key domain terms of the topic. Do not include ordinary words or phrases. "
        f"Translate each term the way it should appear in a {target_lang} translation of THIS "
        f"text, in context. Output ONLY a JSON object mapping each {source_lang} term to its "
        f"{target_lang} translation. No explanations, no markdown, no preamble."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"---TRANSCRIPT---\n{source_text}"},
    ]

    log("Building terminology glossary...", verbose)
    raw = _generate(trans_model, trans_tok, messages, device, DEFAULT_MAX_NEW_TOKENS_GLOSSARY)
    proposed = _parse_term_pairs(raw)
    if not proposed:
        log("  WARNING: the model proposed no parseable glossary terms", verbose)

    verified: dict[str, str] = {}
    rejected: list[str] = []
    risky: list[str] = []
    # Short excerpt for the retry prompt: gives the model the term's context so a
    # dropped rendering can be replaced instead of left unpinned.
    excerpt = source_text[:2000]
    entries = [(t, r) for t, r in list(proposed.items())[:GLOSSARY_MAX_TERMS]
               if t not in user_glossary]
    if entries:
        # Every proposed rendering is back-translated in one batched call (the
        # checks are independent), then scored against its source term.
        backs = _generate_batch(trans_model, trans_tok,
                                [_term_backtranslate_messages(r, source_lang, target_lang)
                                 for _, r in entries],
                                device, DEFAULT_MAX_NEW_TOKENS_GLOSSARY_TERM)
        retry_entries: list[tuple[str, str, str]] = []
        for (term, rendering), back in zip(entries, backs):
            semantic = _embedding_similarity(term, back, device)
            if _term_round_trips(term, back, semantic):
                verified[term] = rendering
            else:
                retry_entries.append((term, rendering, back))
        # Best-of-N retry before dropping: ask for up to GLOSSARY_TERM_CANDIDATES
        # established alternatives per failed term (one batched call), back-translate
        # every candidate (one more batched call) and keep the best candidate that
        # round-trips. A weak model's second guess is often as wrong as its first, so
        # the retry keeps the best of several instead of betting on one. A term whose
        # candidates all fail is dropped and reported as risky: the translation stage
        # then reviews every chunk that mentions it instead of letting the embedding
        # fast path wave a coinage through ("лещинская линза" for "Fresnel lens").
        if retry_entries:
            cand_raws = _generate_batch(
                trans_model, trans_tok,
                [_term_candidates_messages(t, r, b, excerpt, source_lang, target_lang)
                 for t, r, b in retry_entries],
                device, DEFAULT_MAX_NEW_TOKENS_GLOSSARY_CANDIDATES)
            # Flatten (failed-term index, candidate) pairs for one batched
            # back-translation; a candidate repeating the failed rendering is skipped.
            pairs: list[tuple[int, str]] = []
            for ei, raw in enumerate(cand_raws):
                for cand in _parse_candidate_lines(raw, GLOSSARY_TERM_CANDIDATES):
                    if cand != retry_entries[ei][1].strip():
                        pairs.append((ei, cand))
            best: dict[int, tuple[float, str]] = {}  # retry index -> (score, candidate)
            if pairs:
                cand_backs = _generate_batch(
                    trans_model, trans_tok,
                    [_term_backtranslate_messages(c, source_lang, target_lang) for _, c in pairs],
                    device, DEFAULT_MAX_NEW_TOKENS_GLOSSARY_TERM)
                for (ei, cand), back in zip(pairs, cand_backs):
                    term = retry_entries[ei][0]
                    semantic = _embedding_similarity(term, back, device)
                    if not _term_round_trips(term, back, semantic):
                        continue
                    score = semantic if semantic is not None else _text_similarity(term, back)
                    if ei not in best or score > best[ei][0]:
                        best[ei] = (score, cand)
            for ei, (term, rendering, back) in enumerate(retry_entries):
                if ei in best:
                    verified[term] = best[ei][1]
                else:
                    rejected.append(f"{term} → {rendering} (back: {back!r})")
                    risky.append(term)

    glossary = {**user_glossary, **verified}  # user entries first: prompts pin the first 20
    if user_glossary:
        log(f"  glossary: {len(user_glossary)} user term(s) from --glossary", verbose)
    log(f"  glossary: {len(verified)} verified term(s)"
        + (": " + ", ".join(f"{k} → {v}" for k, v in verified.items()) if verified else ""), verbose)
    if rejected:
        log(f"  glossary: dropped {len(rejected)} rendering(s) that do not round-trip: "
            + "; ".join(rejected), verbose)
    if risky:
        log(f"  glossary: {len(risky)} term(s) with no verified rendering "
            f"(chunks mentioning them will be reviewed): {', '.join(risky)}", verbose)
    return glossary, risky

def _extract_suspicious_terms(translation: str, glossary: dict[str, str], source: str) -> list[str]:
    """Capitalized tokens in a translation that may be hallucinated proper nouns.

    A token is suspicious when it is not the first word of the line, does not
    follow sentence/quote/colon punctuation (another line start), is not an
    all-caps token (acronym, roman numeral), is not covered by the glossary (keys
    or renderings), and does not appear in the source text. Legitimate renderings
    ("Александрия", "Фреснель") are glossary/source-covered or fail the back-translation
    check in check_terminology; invented ones ("лещинская") reach it.
    """
    allowed = {k.lower() for k in glossary}
    for v in glossary.values():
        allowed |= {w.lower() for w in _words(v)}
    source_words = {w.lower() for w in _words(source)}
    after_boundary = set(".!?…:;»\"'“")
    out: list[str] = []
    for m in re.finditer(r"[A-Za-zА-Яа-яЁё][\w'’-]*", translation):
        tok = m.group(0)
        if not (tok[0].isupper() and len(tok) > 2) or tok.isupper():
            continue
        before = translation[:m.start()].rstrip()
        if not before or before[-1] in after_boundary:
            continue  # start of the line or of a quoted/clause sentence
        if tok.lower() in allowed or tok.lower() in source_words:
            continue
        if tok not in out:
            out.append(tok)
    return out


def _term_fix_messages(source: str, translation: str, bad_terms: list[str],
                       source_lang: str, target_lang: str, brief: str = "") -> list[dict]:
    """Re-translation prompt that names the hallucinated terms as wrong."""
    system = (
        f"You are a professional dubbing translator. Your previous {target_lang} translation "
        f"contains made-up or wrong proper nouns: {', '.join(bad_terms)}. These words do not "
        f"exist in the {source_lang} source in that form. Re-translate the source into "
        f"natural, fluent spoken {target_lang}, using the correct established equivalents "
        f"for the named entities (transliterate a name when it has no established equivalent). "
        f"Output ONLY the corrected {target_lang} translation."
    )
    if brief:
        system += (
            "\n\n---CONTEXT BRIEF (what the whole video is about; go with it, do not lose it)---\n"
            f"{brief}\n"
        )
    user = (
        f"---SOURCE TEXT ({source_lang}):\n{source}\n\n"
        f"---YOUR PREVIOUS OUTPUT (contains wrong terms: {', '.join(bad_terms)}):\n{translation}\n\n"
        f"Re-translate the source text, fixing the wrong terms. No explanations."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def check_terminology(trans_model, trans_tok, source_chunks: list[str],
                      translations: list[str], glossary: dict[str, str],
                      source_lang: str, target_lang: str, device, verbose: bool,
                      brief: str = "") -> list[str]:
    """Flag and fix hallucinated proper nouns; returns a log of flags for the sidecar.

    Every capitalized token that the glossary and the source do not cover is
    back-translated to the source language (once per unique term, cached across
    chunks): a term whose back-translation shares no word with its source chunk is
    treated as invented. The chunk is then re-translated once with the term named
    as wrong; the re-translation is kept only if it drops the term and does not
    lower the embedding similarity to the source. Unfixable terms are reported so
    the sidecar can flag them for human review instead of failing silently.
    """
    flags: list[str] = []
    legit_cache: dict[str, bool] = {}
    for i, (source, translation) in enumerate(zip(source_chunks, translations)):
        if not translation.strip() or not source.strip():
            continue
        suspects = _extract_suspicious_terms(translation, glossary, source)
        if not suspects:
            continue
        source_words = {w.lower() for w in _words(source)}
        pending = [t for t in suspects if t not in legit_cache]
        if pending:
            # The term back-translations are independent: one batched call.
            backs = _generate_batch(
                trans_model, trans_tok,
                [[{"role": "system", "content":
                   f"Translate the user's {target_lang} word into {source_lang}. "
                   "Output only the translation."},
                  {"role": "user", "content": t}] for t in pending],
                device, DEFAULT_MAX_NEW_TOKENS_GLOSSARY_TERM)
            for t, back in zip(pending, backs):
                legit_cache[t] = bool(_words(back) & source_words)
        bad = [t for t in suspects if not legit_cache[t]]
        if not bad:
            continue
        old_sim = _embedding_similarity(source, translation, device)
        messages = _term_fix_messages(source, translation, bad, source_lang, target_lang, brief)
        new = (_generate(trans_model, trans_tok, messages, device,
                         DEFAULT_MAX_NEW_TOKENS_TRANSLATE) or "").strip()
        new_sim = _embedding_similarity(source, new, device) if new else None
        drops_bad = new and not any(b.lower() in new.lower() for b in bad)
        sim_ok = (old_sim is None or new_sim is None
                  or new_sim >= old_sim - TERM_FIX_TOLERANCE)
        if drops_bad and sim_ok and new != translation.strip():
            log(f"  [terminology] chunk {i + 1}: fixed hallucinated term(s) "
                f"{', '.join(bad)!r}", verbose)
            translations[i] = new
            flags.append(f"chunk {i + 1}: {', '.join(bad)} (fixed)")
        else:
            log(f"  [terminology] WARNING: chunk {i + 1}: hallucinated term(s) "
                f"{', '.join(bad)!r} could not be fixed, keeping translation", verbose)
            flags.append(f"chunk {i + 1}: {', '.join(bad)} (kept)")
    return flags


def build_context_brief(trans_model, trans_tok, source_text: str, source_lang: str,
                        target_lang: str, device, verbose: bool) -> str:
    """Analyze the full source text once and produce a compact translation brief.

    The brief captures what the content is, who is speaking, and how it sounds —
    the kind of notes a human dubbing translator writes before starting. It is
    injected into every chunk prompt (translate, review, and QA retries) so each
    translation carries whole-video context, not just the last two chunks.
    """
    if len(source_text) > BRIEF_MAX_SOURCE_CHARS:
        # Keep the beginning and the end: the opening sets the scene, the closing
        # often wraps it up; the middle is the most expendable part.
        half = BRIEF_MAX_SOURCE_CHARS // 2
        source_text = (source_text[:half]
                       + "\n...[transcript middle omitted]...\n"
                       + source_text[-half:])

    system_prompt = (
        "You prepare translation briefs for professional dubbing translators. "
        "You write concise, source-language-agnostic briefs that the target-language "
        "translator will use."
    )
    user_prompt = (
        f"---SOURCE TEXT ({source_lang})---\n"
        f"{source_text}\n\n"
        f"Write a translation brief for a translator rendering this into {target_lang}. "
        "Use these exact labels, one per line, under 150 words total:\n"
        "CONTENT: what the content is — genre, subject, setting, intended audience\n"
        "SPEAKERS: who is talking, and their relationship to each other "
        "(formality, familiarity, conflict, affect between them)\n"
        "TONE & STYLE: register (formal/casual), mood, humor, urgency, pace\n"
        "NAME & TERMS: people, places, and terms that recur — note which are established "
        "brand/proper names, and which have no real equivalent in the target language "
        "(suggest a rendering: transliteration, loose translation, or adapting to the target culture)"
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    log("Building context brief from source text...", verbose)
    raw = _generate(trans_model, trans_tok, messages, device, DEFAULT_MAX_NEW_TOKENS_BRIEF)
    brief = clean_translation(raw).strip()
    if brief:
        log(f"  brief: {len(brief.split())} words", verbose)
    else:
        log("  WARNING: brief generation returned empty text, continuing without it", verbose)
    return brief

def _translation_messages(chunk: str, prev_chunks: list[str], glossary: dict[str, str],
                          source_lang: str, target_lang: str,
                          brief: str = "", length_target: int | None = None) -> list[dict]:
    """Build translation messages with context brief, glossary, and sliding-window context.

    `length_target` (suspect re-rolls only) adds a soft character budget: the
    model is asked to drop modifiers rather than meaning so the line can play
    at a tempo a time-stretch keeps intelligible.
    """
    system = (
        f"You are a professional dubbing translator. Translate the user's {source_lang} text "
        f"into natural, fluent, spoken {target_lang}."
    )
    if brief:
        system += (
            "\n\n---CONTEXT BRIEF (what the whole video is about; go with it, do not lose it)---\n"
            f"{brief}\n"
        )
    if glossary:
        terms = ", ".join(f'{k} → {v}' for k, v in list(glossary.items())[:20])
        system += (
            f"\n\nUse these translations for recurring terms:\n{terms}\n"
        )
    rules = (
        "\n\nRules:\n"
        f"- Write ONLY in {target_lang}; the source language must not appear in the output\n"
        "- Keep the meaning exact; do not add, omit, or invent content\n"
        "- Write it as natural spoken dialogue, not written prose"
    )
    rules += "\n- Do not repeat lines or add comments, explanations, or preamble"
    if length_target is not None:
        rules += (f"\n- Keep the translation at most {length_target} characters: "
                  "drop modifiers, never meaning, and keep every number and pinned term")
    system += rules

    context_text = "\n".join(prev_chunks) if prev_chunks else "(no previous context)"
    current_text = chunk

    user = (
        f"Translate this transcript from {source_lang} into {target_lang}.\n\n"
        f"---SOURCE TEXT:\n"
        f"{current_text}\n\n"
        f"---PREVIOUS CONTEXT (for reference, do not re-translate):\n"
        f"{context_text}\n\n"
        f"Translate ONLY the source text above into {target_lang}."
        + (f" Aim for at most {length_target} characters." if length_target is not None else "")
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

def _review_messages(chunk: str, translation: str, glossary: dict[str, str],
                     source_lang: str, target_lang: str,
                     brief: str = "", risky_terms: list[str] | None = None,
                     pinned_violations: list[str] | None = None) -> list[dict]:
    """Build review messages for the review step.

    `risky_terms` names the source terms the glossary could not verify (every
    proposed rendering failed the round-trip check). The reviewer is told to
    render them with an established equivalent, a transliteration or a short
    periphrasis - never with an invented word - because these are exactly the
    terms a weak model fills with coinages ("lighthouse" -> "фароль").
    """
    system = (
        f"You are a dubbing translation reviewer. The source is in {source_lang} and the "
        f"translation below is in {target_lang}. Fix errors (meaning, grammar, wording) and "
        f"rewrite it in natural, fluent, spoken {target_lang}."
    )
    if brief:
        system += (
            "\n\n---CONTEXT BRIEF (what the whole video is about; go with it, do not lose it)---\n"
            f"{brief}\n"
        )
    if glossary:
        terms = ", ".join(f'{k} → {v}' for k, v in list(glossary.items())[:20])
        system += (
            f"\n\nUse these translations for recurring terms:\n{terms}\n"
        )
    if risky_terms:
        system += (
            f"\n\nThese {source_lang} terms have no verified {target_lang} rendering yet: "
            f"{', '.join(risky_terms)}. Render each with an established equivalent, a "
            f"transliteration, or a short periphrasis - never with an invented word.\n"
        )
    if pinned_violations:
        system += (
            "\n\nThe translation below has these exact errors - fix every one of them:\n- "
            + "\n- ".join(pinned_violations) + "\n"
        )
    rules = (
        "\n\nRules:\n"
        f"- The source text is:\n{chunk}\n"
        "- Keep the meaning correct; do not add anything new and do not delete anything\n"
        "- Keep who-did-what-to-whom exactly: never swap the agent and the patient of an "
        "action (the source decides which is which)\n"
        "- Keep every number, quantity, name and unit from the source exactly; never round, "
        "convert or invent them\n"
        "- Use only well-established words of the target language; never invent or coin a word\n"
        f"- Output the corrected text in {target_lang} only\n"
        "- Check grammar carefully: correct gender, number and case agreement, correct "
        "verb forms and word order; fix every agreement error you find\n"
        "- Do not repeat one line more than once\n"
        "- Output ONLY the corrected translation, no explanations, no preamble"
    )
    system += rules

    user = (
        f"Review and fix this {target_lang} translation of the {source_lang} source above.\n\n"
        f"---TRANSLATION TO REVIEW:\n"
        f"{translation}\n\n"
        f"Output ONLY the corrected {target_lang} translation, no explanations."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

def _normalize_number_token(token: str) -> str:
    """Normalize one digit token for source/translation comparison.

    Thousands separators (space, comma, dot, apostrophe) and decimal-separator
    choice (3.5 vs 3,5) are presentation only; the value is what must survive
    translation. A single separator followed by exactly three digits and at
    most three digits before it is a thousands separator, otherwise it is a
    decimal point.
    """
    token = re.sub(r"[\s\u00a0']", "", token)
    seps = [c for c in token if c in ".,"]
    if "." in token and "," in token:
        decimal = token.rfind(",") > token.rfind(".") and "," or "."
        for sep in (".", ","):
            if sep != decimal:
                token = token.replace(sep, "")
        return token.replace(decimal, ".")
    if seps:
        sep, head, tail = seps[0], token.split(seps[0])[0], token.split(seps[0])[-1]
        if len(tail) == 3 and tail.isdigit() and head.isdigit() and len(head) <= 3:
            return token.replace(sep, "")
        return token.replace(sep, ".")
    return token


def _number_tokens(text: str) -> list[str]:
    """Normalized digit tokens of a text, time-of-day values excluded.

    Clock times legitimately change form (2:30 pm -> 14:30), so they are not
    checked; every other number (dates, quantities, percentages, years) is
    expected to survive verbatim apart from separator presentation.
    """
    text = re.sub(r"\d{1,2}:\d{2}(?::\d{2})?", " ", text)
    # A number is digits with at most one decimal separator, plus thousands
    # groups of exactly three digits separated by space/comma/dot/apostrophe;
    # requiring the thousands group keeps "1,000 3.5" two numbers, not one.
    return [_normalize_number_token(m.group(0)) for m in re.finditer(
        r"(?<!\d)(?:\d{1,3}(?:[ ,'\u00a0.]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)(?!\d)", text)]


def _glossary_violations(source: str, translation: str, glossary: dict[str, str]) -> list[tuple[str, str]]:
    """Pinned glossary terms the translation renders wrongly or drops.

    A term counts only when it actually occurs in the source chunk. The
    rendering counts as present when any of its words appears in the
    translation under inflection (shared case-insensitive prefix of at least
    four characters, e.g. маяк/маяка) or, for short words, verbatim. Prompts
    can only *ask* the model to use the pinned rendering; this check is what
    makes the pin binding, and it costs no model call.
    """
    if not glossary or not source.strip() or not translation.strip():
        return []
    trans_words = re.findall(r"[\w'’-]+", translation)
    out: list[tuple[str, str]] = []
    for term, rendering in glossary.items():
        if not re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", source, re.IGNORECASE):
            continue
        present = False
        for word in re.findall(r"[\w'’-]+", rendering):
            if len(word) < 3:
                present = present or word.casefold() in {w.casefold() for w in trans_words}
            else:
                prefix = word.casefold()[:4]
                present = present or any(w.casefold().startswith(prefix) for w in trans_words)
            if present:
                break
        if not present:
            out.append((term, rendering))
    return out


def _translation_violations(source: str, translation: str,
                            glossary: dict[str, str] | None = None) -> list[str]:
    """Deterministic hard errors in a translation: wrong pinned terms, lost or
    invented numbers. Human-readable, one entry per error.

    These are facts a prompt can state but a small model can still break
    (42 -> 24, "lighthouse" -> фонарь) while embedding similarity stays high
    because the rest of the sentence matches. Spelled-out numbers (сто for
    100) count as missing here; the fix pass may restore digits, but a
    candidate that still spells them out is kept rather than rejected.
    """
    out: list[str] = []
    for term, rendering in _glossary_violations(source, translation, glossary or {}):
        out.append(f"{term!r} must be rendered as {rendering!r}")
    from collections import Counter
    src_counts, dst_counts = Counter(_number_tokens(source)), Counter(_number_tokens(translation))
    for num in dict.fromkeys(_number_tokens(source)):
        if dst_counts[num] < src_counts[num]:
            out.append(f"number {num!r} from the source is missing")
    for num in dict.fromkeys(_number_tokens(translation)):
        if dst_counts[num] > src_counts.get(num, 0):
            out.append(f"number {num!r} was invented (not in the source)")
    return out


def _suspect_reroll_acceptable(source: str, original: str, cand: str,
                               glossary: dict[str, str], device: str) -> bool:
    """Whether a suspect re-roll may replace the original translation.

    A re-roll must be strictly shorter than the original - suspect units are
    over-long by definition, so a longer or equal-length candidate cannot help
    (placement would stretch it just as much). With fewer hard violations it is
    accepted outright; with equal violations a candidate whose embedding
    similarity is within SUSPECT_SIM_TOLERANCE of the original is accepted:
    a shorter line that is only marginally less similar still lowers the
    placement speed, which is the point of the re-roll.
    """
    cand = (cand or "").strip()
    if not cand or len(cand) >= len(original.strip()):
        return False
    cand_v = _translation_violations(source, cand, glossary)
    orig_v = _translation_violations(source, original, glossary)
    if len(cand_v) < len(orig_v):
        return True
    if len(cand_v) > len(orig_v):
        return False
    sem_c = _embedding_similarity(source, cand, device)
    sem_o = _embedding_similarity(source, original, device)
    return sem_c is None or sem_o is None or sem_c >= sem_o - SUSPECT_SIM_TOLERANCE


def _fix_violations_messages(source: str, translation: str, violations: list[str],
                             source_lang: str, target_lang: str, brief: str = "") -> list[dict]:
    """Re-translation prompt naming the deterministic violations to fix."""
    system = (
        f"You are a professional dubbing translator. Your previous {target_lang} translation "
        f"has these exact errors:\n- " + "\n- ".join(violations) + "\n"
        f"Re-translate the source into natural, fluent spoken {target_lang}, fixing every "
        f"listed error and changing nothing else that is correct. Output ONLY the corrected "
        f"{target_lang} translation."
    )
    if brief:
        system += (
            "\n\n---CONTEXT BRIEF (what the whole video is about; go with it, do not lose it)---\n"
            f"{brief}\n"
        )
    user = (
        f"---SOURCE TEXT ({source_lang}):\n{source}\n\n"
        f"---YOUR PREVIOUS OUTPUT (errors above):\n{translation}\n\n"
        f"Re-translate, fixing the errors. No explanations."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _fix_violations(trans_model, trans_tok, source: str, translation: str,
                    source_lang: str, target_lang: str, device, verbose: bool,
                    brief: str = "", glossary: dict[str, str] | None = None) -> tuple[str, bool]:
    """One sampled attempt to clear deterministic violations; keep it only if it helps.

    The candidate wins when it strictly reduces the violation count (and, when
    the embedding model is already loaded, does not lower semantic similarity
    by more than TERM_FIX_TOLERANCE - the embedder is not loaded just for
    this). Otherwise the input translation is returned unchanged, so a failed
    fix never makes a dub worse.
    """
    if not translation.strip():
        return translation, False
    before = _translation_violations(source, translation, glossary)
    if not before:
        return translation, False
    messages = _fix_violations_messages(source, translation, before, source_lang,
                                        target_lang, brief)
    cand = (_generate(trans_model, trans_tok, messages, device,
                      DEFAULT_MAX_NEW_TOKENS_TRANSLATE,
                      temperature=QA_RETRY_TEMPERATURE, top_p=QA_RETRY_TOP_P) or "").strip()
    if not cand:
        return translation, False
    after = _translation_violations(source, cand, glossary)
    if len(after) >= len(before):
        log(f"    violation fix did not help ({len(after)} vs {len(before)} violations); "
            "keeping previous translation", verbose)
        return translation, False
    if _embed_state["model"] is not None:
        old_sim = _embedding_similarity(source, translation, device)
        new_sim = _embedding_similarity(source, cand, device)
        if old_sim is not None and new_sim is not None and new_sim < old_sim - TERM_FIX_TOLERANCE:
            log("    violation fix lowered semantic similarity; keeping previous translation", verbose)
            return translation, False
    log(f"    violation fix: {len(before)} -> {len(after)} violation(s)", verbose)
    return cand, True


def _safe_condense(trans_model, trans_tok, chunk: str, cand: str, cap: float,
                   source_lang: str, target_lang: str, brief: str, device, verbose: bool,
                   idx: int, n: int, glossary: dict[str, str] | None = None) -> tuple[str, bool]:
    """_maybe_condense, but never let compression invent a violation.

    Condensation drops modifiers by design, yet its prompt's "keep every
    number and name" is only a request: a condensed candidate that drops a
    number or a pinned rendering the full line had is reverted to the full
    line (placement ratchets exactly as before).
    """
    before = set(_translation_violations(chunk, cand, glossary))
    new, condensed = _maybe_condense(trans_model, trans_tok, chunk, cand, cap,
                                     source_lang, target_lang, brief, device,
                                     verbose, idx, n)
    if condensed and set(_translation_violations(chunk, new, glossary)) - before:
        log(f"    condensation dropped a number/pinned term; keeping the full line", verbose)
        return cand, False
    return new, condensed


# A segment prefix: "1:", "1.", "1)", "[1]:", or a bare "[1]" (the model
# often mirrors the input's "[N]" numbering style, with no separator).
_NUM_PREFIX_RE = re.compile(
    r"^\s*(?:\**\[(\d+)\]\**\s*[:.)]?|\**\[?(\d+)\]?\**\s*[:.)])\s*(.*)$")
# A numbered prefix in the middle of a line: the model sometimes puts every
# segment on one space-separated line ("1: ... 2: ... 3: ...") instead of
# one segment per line.
_MIDLINE_NUM_RE = re.compile(r"\s+(?=\**\[\d+\]|\**\[?\d+\]?[\*\s]*[:.)]\s)")


def _numbered_lines(raw: str) -> list[str]:
    """Split raw output into per-segment lines, expanding one-line outputs.

    Lines holding more than one numbered segment are split at each mid-line
    prefix so the parsers below see one segment per line regardless of
    whether the model honoured the line-break instruction.
    """
    out: list[str] = []
    for line in raw.splitlines():
        out.extend(_MIDLINE_NUM_RE.split(line))
    return out


def _parse_numbered_translation(raw: str, expected: int) -> dict[int, str] | None:
    """Parse "N: translation" window output into {1-based segment index: text}.

    Unnumbered non-empty lines are treated as continuations of the previous segment
    (the model sometimes wraps a long line). Returns None - the caller retries or
    falls back to per-chunk translation - when the output does not contain every
    expected index exactly once with non-empty text, or carries an out-of-range or
    duplicated index (a wrapped line that merely starts with a number).
    """
    parsed: dict[int, str] = {}
    last: int | None = None
    for line in _numbered_lines(raw):
        line = line.strip()
        if not line:
            continue
        m = _NUM_PREFIX_RE.match(line)
        if m:
            idx = int(m.group(1) or m.group(2))
            if not 1 <= idx <= expected or idx in parsed:
                return None
            parsed[idx] = m.group(3).strip().strip("*").strip()
            last = idx
        elif last is not None:
            parsed[last] = (parsed[last] + " " + line).strip()
    if len(parsed) != expected:
        return None
    if any(not parsed.get(i, "").strip() for i in range(1, expected + 1)):
        return None
    return {i: parsed[i] for i in sorted(parsed)}


def _scan_numbered_translation(raw: str, expected: int) -> tuple[dict[int, str], list[int]]:
    """Parse "N: translation" output, keeping every segment that parses cleanly.

    Same line logic as _parse_numbered_translation (unnumbered lines continue the
    previous segment), but a partially broken output is salvaged instead of
    rejected whole: returns (parsed, missing) where parsed holds the segments
    with a valid in-range, non-duplicated index and non-empty text, and missing
    lists the expected indices that did not parse. A duplicated or out-of-range
    numbered line is dropped and breaks the continuation chain, so the lines
    after it cannot attach to the wrong segment.
    """
    raw_parsed: dict[int, str] = {}
    last: int | None = None
    for line in _numbered_lines(raw):
        line = line.strip()
        if not line:
            continue
        m = _NUM_PREFIX_RE.match(line)
        if m:
            idx = int(m.group(1) or m.group(2))
            if 1 <= idx <= expected and idx not in raw_parsed:
                raw_parsed[idx] = m.group(3).strip().strip("*").strip()
                last = idx
            else:
                last = None  # garbage line: continuations after it are orphaned
        elif last is not None:
            raw_parsed[last] = (raw_parsed[last] + " " + line).strip()
    parsed = {i: t.strip() for i, t in raw_parsed.items() if t.strip()}
    missing = [i for i in range(1, expected + 1) if i not in parsed]
    return parsed, missing


def _split_full_context_windows(chunks: list[str]) -> list[tuple[int, int]]:
    """Group consecutive chunk indices into windows of at most FULL_CONTEXT_WINDOW_CHARS.

    A single chunk longer than the window forms a window of its own.
    """
    windows: list[tuple[int, int]] = []
    start = 0
    total = 0
    for i, c in enumerate(chunks):
        add = len(c) + (1 if total else 0)
        if total and total + add > FULL_CONTEXT_WINDOW_CHARS:
            windows.append((start, i))
            start = i
            total = len(c)
        else:
            total += add
    windows.append((start, len(chunks)))
    return windows


def _full_context_messages(segments: list[str], tail: list[str], glossary: dict[str, str],
                           source_lang: str, target_lang: str,
                           brief: str = "",
                           budgets: list[int | None] | None = None) -> list[dict]:
    """Build a numbered-segments translation prompt for one window.

    `budgets` carries a per-segment spoken-length limit (see
    _slot_length_target) for segments whose slot cannot hold a natural-pace
    translation: those are marked "(max N chars)" so the first pass aims at
    the slot instead of relying on suspect re-rolls and condensation later.
    """
    def _line(i: int, s: str) -> str:
        b = budgets[i - 1] if budgets and i - 1 < len(budgets) else None
        return f"[{i}] (max {b} chars) {s}" if b else f"[{i}] {s}"

    numbered = "\n".join(_line(i, s) for i, s in enumerate(segments, 1))
    system = (
        f"You are a professional dubbing translator. Translate the user's numbered "
        f"{source_lang} segments into natural, fluent, spoken {target_lang}."
    )
    if brief:
        system += (
            "\n\n---CONTEXT BRIEF (what the whole video is about; go with it, do not lose it)---\n"
            f"{brief}\n"
        )
    if glossary:
        terms = ", ".join(f'{k} → {v}' for k, v in list(glossary.items())[:20])
        system += (
            f"\n\nUse these translations for recurring terms:\n{terms}\n"
        )
    rules = (
        "\n\nRules:\n"
        f"- Write ONLY in {target_lang}; the source language must not appear in the output\n"
        "- Keep the meaning exact; do not add, omit, or invent content\n"
        "- Keep numbers, quantities, and who-does-what-to-whom exactly as in the source\n"
        "- Use well-established, commonly used words; never invent a word or use one "
        "that does not exist in the language\n"
        "- Write it as natural spoken dialogue, not written prose\n"
        "- Output EXACTLY ONE LINE per segment, numbered with the segment number "
        "from the input followed by a colon, one segment per line (never two "
        "segments on one line). No sample lines: translate the segments, do not "
        "copy any example wording.\n"
        "- Do not merge segments, do not split a segment across lines, do not skip or "
        "renumber segments\n"
        "- Do not add comments, explanations, or preamble"
    )
    if budgets and any(b for b in budgets):
        rules += (
            "\n- Segments marked (max N chars) must be at most N characters: drop "
            "modifiers and redundant clauses, never meaning, numbers or names"
        )
    system += rules
    user = (
        f"Translate these {source_lang} segments into {target_lang}.\n\n"
        f"---SEGMENTS:\n{numbered}\n\n"
    )
    if tail:
        user += (
            "---PREVIOUS TRANSLATION (context for continuity; do not re-translate it)---\n"
            + "\n".join(tail) + "\n\n"
        )
    user += (f"Output the {target_lang} translation numbered by segment, one segment "
             f"per line, each line starting with its segment number and a colon. "
             f"Translate every segment; output nothing else.")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _window_repair_messages(translation_text: str, n_segments: int, target_lang: str) -> list[dict]:
    """Re-format prompt for a window whose translation is good but unnumbered.

    The model sometimes translates all segments into one unnumbered prose
    block (or with a format the parser rejects). The repair pass must not
    re-translate - it only re-emits the given text as numbered lines, one
    segment per line. No sample lines: this model copies any example
    verbatim instead of applying it.
    """
    return [
        {"role": "system", "content":
         f"You re-format {target_lang} translations. You are given a translation "
         f"of {n_segments} segments in one block. Re-emit it exactly as numbered "
         f"lines: one segment per line, each line starting with its segment number "
         f"followed by a colon. Do not translate again, do not change, add, or "
         f"remove any words, and do not output anything else."},
        {"role": "user", "content":
         f"---TRANSLATION TO RE-FORMAT---\n{translation_text}\n\n"
         f"Re-emit the translation above as {n_segments} numbered lines, one segment per line."},
    ]


def _repair_window_numbering(trans_model, trans_tok, raw: str, n_segments: int,
                             target_lang: str, device, verbose: bool) -> dict[int, str] | None:
    """One greedy repair attempt for an unparseable window output.

    Returns the parsed dict when the re-formatted output parses, else None
    (the caller then salvages what it can and falls back per-chunk).
    """
    if not raw.strip():
        return None
    repaired = _generate(trans_model, trans_tok,
                         _window_repair_messages(raw, n_segments, target_lang),
                         device, FULL_CONTEXT_MAX_NEW_TOKENS)
    parsed = _parse_numbered_translation(repaired, n_segments)
    if parsed is not None:
        log(f"    format-repair pass recovered all {n_segments} segment(s)", verbose)
    return parsed


def translate_full_context(trans_model, trans_tok, chunks: list[str], device, verbose,
                           source_lang: str, target_lang: str, brief: str = "",
                           glossary: dict[str, str] | None = None,
                           capacities: list[float] | None = None) -> list[str]:
    """Translate the whole transcript in context windows, split back per chunk.

    Each window is one numbered-segments generation (FULL_CONTEXT_MAX_NEW_TOKENS);
    its output is parsed with _parse_numbered_translation and each segment becomes
    one chunk translation. A window that fails to parse is retried once with
    sampling, then re-formatted once (a repair pass re-emits the model's own
    output as numbered lines without re-translating). If it still fails, its
    chunks are translated individually so one bad window cannot lose the whole
    transcript. Windows see the previous window's last
    FULL_CONTEXT_TAIL_UNITS translations for continuity.
    """
    glossary = glossary or {}
    out: list[str] = [""] * len(chunks)
    tail: list[str] = []
    windows = _split_full_context_windows(chunks)
    # The window index/total doubles as progress for the UI progress bar (app.py
    # parses "window [i/M]" lines); the plan line gives the total up front.
    log(f"  translating {len(chunks)} chunk(s) in {len(windows)} context window(s) ...", verbose)
    def _budget(idx: int) -> int | None:
        cap = capacities[idx] if capacities and idx < len(capacities) else 0.0
        return _slot_length_target(chunks[idx], cap)

    for wi, (a, b) in enumerate(windows, 1):
        segments = chunks[a:b]
        log(f"  window [{wi}/{len(windows)}] [{a + 1}-{b}] ({len(segments)} segment(s), "
            f"{sum(len(s) for s in segments)} chars) ...", verbose)
        messages = _full_context_messages(segments, tail[-FULL_CONTEXT_TAIL_UNITS:],
                                          glossary, source_lang, target_lang, brief,
                                          budgets=[_budget(a + j) for j in range(len(segments))])
        raw = _generate(trans_model, trans_tok, messages, device, FULL_CONTEXT_MAX_NEW_TOKENS)
        parsed = _parse_numbered_translation(raw, len(segments))
        raw2 = None
        if parsed is None:
            # Show what the model actually emitted: without this, a parse
            # failure (format drift vs token-limit truncation) is invisible.
            log(f"    window output did not parse ({len(raw)} chars); retrying with sampling ... "
                f"first 400 chars: {raw[:400]!r}", verbose)
            raw2 = _generate(trans_model, trans_tok, messages, device, FULL_CONTEXT_MAX_NEW_TOKENS,
                             temperature=QA_RETRY_TEMPERATURE, top_p=QA_RETRY_TOP_P)
            parsed = _parse_numbered_translation(raw2, len(segments))
            if parsed is None:
                log(f"    sampled retry also did not parse ({len(raw2)} chars); "
                    f"first 400 chars: {raw2[:400]!r}", verbose)
                # The text may be a good translation in the wrong format;
                # re-emit it numbered instead of discarding it.
                parsed = _repair_window_numbering(trans_model, trans_tok, raw2,
                                                  len(segments), target_lang, device, verbose)
        if parsed is not None:
            for j, text in parsed.items():
                out[a + j - 1] = clean_translation(text) or text
            tail.extend(out[a:b])
            continue

        # Salvage what both attempts produced, re-ask only for the segments still
        # missing (one targeted window instead of one call per chunk), and fall back
        # to per-chunk translation only for whatever remains - a window that is
        # partly broken must not cost the whole transcript its full-context pass.
        salvaged, missing = _scan_numbered_translation(raw, len(segments))
        if raw2 is not None:
            salvaged2, _ = _scan_numbered_translation(raw2, len(segments))
            for j, text in salvaged2.items():
                salvaged.setdefault(j, text)
            missing = [j for j in missing if j not in salvaged]
        if missing and len(missing) < len(segments):
            log(f"    salvaged {len(segments) - len(missing)}/{len(segments)} segment(s); "
                f"re-asking for the {len(missing)} missing one(s) ...", verbose)
            sub = [chunks[a + j - 1] for j in missing]
            sub_msgs = _full_context_messages(sub, tail[-FULL_CONTEXT_TAIL_UNITS:],
                                              glossary, source_lang, target_lang, brief,
                                              budgets=[_budget(a + j - 1) for j in missing])
            raw3 = _generate(trans_model, trans_tok, sub_msgs, device, FULL_CONTEXT_MAX_NEW_TOKENS)
            parsed3, missing3 = _scan_numbered_translation(raw3, len(sub))
            for j, text in parsed3.items():
                salvaged[missing[j - 1]] = text
            missing = [missing[j - 1] for j in missing3]
        still = sorted(missing)
        if still:
            log(f"    {len(still)} segment(s) still missing; translating them individually ...",
                verbose)
        for j in salvaged:
            out[a + j - 1] = clean_translation(salvaged[j]) or salvaged[j]
        for j in still:
            idx = a + j - 1
            msgs = _translation_messages(chunks[idx], chunks[max(0, idx - CONTEXT_WINDOW_CHUNKS):idx],
                                         glossary, source_lang, target_lang, brief,
                                         length_target=_budget(idx))
            out[idx] = _generate(trans_model, trans_tok, msgs, device,
                                 DEFAULT_MAX_NEW_TOKENS_TRANSLATE)
        tail.extend(out[a:b])
    return out


def classify_unit_fit(n_chars: int, capacity_chars: float, max_shift: float) -> str:
    """Classify a translated unit against its slot: "fits", "stretch", or "suspect".

    capacity_chars is what the voice can say in the slot at natural pace (safety
    factor included). Up to capacity x (1 + max_shift) the placement tempo-match
    covers the unit; beyond that ceiling x ALIGN_OVER_MARGIN the translation is
    suspected of window bleed and gets re-translated on its own (meaning-focused,
    never length-pressured).
    """
    if capacity_chars <= 0:
        # No capacity information (missing slot): do not suspect every unit.
        return "fits"
    if n_chars <= capacity_chars:
        return "fits"
    if n_chars <= capacity_chars * (1.0 + max(0.0, max_shift)) * ALIGN_OVER_MARGIN:
        return "stretch"
    return "suspect"

def step_translate(trans_model, trans_tok, text_chunks, device, verbose, skip_qa: bool = False,
                   source_lang: str = "en", target_lang: str = "Russian",
                   user_glossary: dict[str, str] | None = None,
                   capacities: list[float] | None = None,
                   max_tempo_shift: float = TEMPO_MAX_SHIFT,
                   mode: str = "full_context") -> tuple[list[str], str, dict]:
    """Translation with full-document context; length is never a translation constraint
    except for extreme overflow (a unit that would need more than
    CONDENSE_OVERFLOW_FACTOR x its slot speed gets one compressed re-translation).

    0. Build a one-time context brief (what the content is, who speaks, tone) and a
       terminology glossary from the full source text; terms whose every proposed
       rendering fails the round-trip check are reported as risky
    1. mode="full_context" (default): translate the whole transcript in windows of at
       most FULL_CONTEXT_WINDOW_CHARS source chars (translate_full_context), one output
       line per dubbing chunk, so every chunk is translated with the full document in
       context. mode="per_chunk" translates each chunk with a sliding window of the
       previous chunks instead (legacy path, --no-full-context).
    2. Slot alignment (full_context mode with `capacities`): classify each chunk
       against its slot capacity - "fits", "stretch" (placement tempo-match covers
       it), or "suspect" (beyond the ceiling x ALIGN_OVER_MARGIN: likely window
       bleed, re-translated on its own).
    3. Review pass per chunk, skipped when the chunk already passes the semantic QA
       gate (one LLM call saved per clean chunk) - unless the chunk mentions a risky
       term, which always goes through review (the prompt names those terms), or a
       deterministic check finds a hard error (a pinned glossary rendering dropped,
       a number lost or invented), which also blocks the fast path and is named in
       the review prompt; condensation never reintroduces such an error, and a
       surviving violation gets one targeted fix attempt
    4. QA gate: embedding similarity + back-translation verification, with sampled
       retries that see what their rejected candidate actually meant (skippable).
       Meaning only - no length pressure: over-long chunks are sped up at placement,
       under-long chunks simply pause. The one exception is extreme overflow (more
       than CONDENSE_OVERFLOW_FACTOR x the slot speed would be needed): the chunk
       gets one compressed re-translation, kept only if it survives the relaxed
       meaning gate (`condensed_indices` records which chunks were compressed).
    5. Terminology consistency: hallucinated proper nouns are flagged and the chunk
       re-translated once with the term named as wrong

    Returns (translations, brief, info) where info carries "terminology_flags"
    (per-flag log lines for the sidecar), "qa_failed_indices" (chunks whose QA
    gate exhausted retries; kept best-effort, flagged for human review),
    "risky_terms"/"risky_by_chunk" (glossary-unverified terms, globally and per
    chunk), "embedding_qa" ("available"/"unavailable"/"not_used": whether the
    semantic QA signal actually ran) and "mode" (the translation mode used).
    """
    log(f"Translating {len(text_chunks)} chunk(s) from {source_lang} to {target_lang} "
        f"({'full context' if mode == 'full_context' else 'per chunk'}"
        f"{', with QA' if not skip_qa else ', without QA'}) ...", verbose)
    source_text = "\n".join(text_chunks)

    # Build context brief and glossary once from all source text. `risky_terms`
    # are terms whose every proposed rendering failed the round-trip check: they
    # get no pinned translation, and every chunk that mentions one is forced
    # through the review pass (the embedding fast path cannot be trusted on a
    # term the glossary could not verify).
    brief = build_context_brief(trans_model, trans_tok, source_text, source_lang, target_lang, device, verbose)
    glossary, risky_terms = build_glossary(trans_model, trans_tok, source_text, target_lang, device, verbose,
                                           source_lang=source_lang, user_glossary=user_glossary)

    if mode == "full_context":
        translated = translate_full_context(trans_model, trans_tok, text_chunks, device, verbose,
                                            source_lang, target_lang, brief=brief, glossary=glossary,
                                            capacities=capacities)
    else:
        translated = []
        for i, chunk in enumerate(text_chunks):
            prev = text_chunks[max(0, i - CONTEXT_WINDOW_CHUNKS):i]
            log(f"  [{i+1}/{len(text_chunks)}] translating ({len(chunk)} chars) ...", verbose)
            cap = capacities[i] if capacities and i < len(capacities) else 0.0
            messages = _translation_messages(chunk, prev, glossary, source_lang, target_lang, brief,
                                             length_target=_slot_length_target(chunk, cap))
            translated.append(_generate(trans_model, trans_tok, messages, device,
                                        DEFAULT_MAX_NEW_TOKENS_TRANSLATE))

    # Slot alignment: re-translate chunks the tempo-match ceiling cannot cover
    # (suspected window bleed). Meaning-focused; never a length demand.
    qa_failed: list[int] = []
    condensed_indices: list[int] = []
    violation_fixed: list[int] = []
    if capacities and mode == "full_context":
        counts = {"fits": 0, "stretch": 0, "suspect": 0}
        suspects: list[int] = []
        for i, tr in enumerate(translated):
            cap = capacities[i] if i < len(capacities) else 0.0
            fit = classify_unit_fit(len(tr), cap, max_tempo_shift)
            counts[fit] += 1
            if fit == "suspect":
                suspects.append(i)
                log(f"  [{i+1}/{len(text_chunks)}] {len(tr)} chars vs capacity {cap:.0f}: "
                    f"suspect (window bleed) - re-translating individually", verbose)
            elif fit == "stretch":
                log(f"  [{i+1}/{len(text_chunks)}] {len(tr)} chars vs capacity {cap:.0f}: "
                    f"stretch", verbose)
        log(f"  alignment: {counts['fits']} fit, {counts['stretch']} stretch, "
            f"{counts['suspect']} suspect", verbose)
        if suspects:
            # Independent re-rolls (each with its own sliding-window context):
            # one batched sampled generate instead of one call per chunk.
            # Each re-roll carries a soft length target (capacity x
            # SUSPECT_LENGTH_FACTOR): suspect units are over-long by
            # definition, so a re-roll that is not shorter than the original
            # cannot help - stretching it at placement would be no better.
            def _suspect_target(i: int) -> int:
                cap = capacities[i] if i < len(capacities) else 0.0
                return max(20, int(cap * SUSPECT_LENGTH_FACTOR))

            msgs = [_translation_messages(text_chunks[i],
                                          text_chunks[max(0, i - CONTEXT_WINDOW_CHUNKS):i],
                                          glossary, source_lang, target_lang, brief,
                                          length_target=_suspect_target(i))
                    for i in suspects]
            cands = _generate_batch(trans_model, trans_tok, msgs, device,
                                    DEFAULT_MAX_NEW_TOKENS_TRANSLATE,
                                    temperature=QA_RETRY_TEMPERATURE, top_p=QA_RETRY_TOP_P)
            for i, cand in zip(suspects, cands):
                if _suspect_reroll_acceptable(text_chunks[i], translated[i], cand,
                                              glossary, device):
                    translated[i] = cand.strip()

    final: list[str] = []
    risky_by_chunk: list[list[str]] = [[] for _ in text_chunks]
    for i, chunk in enumerate(text_chunks):
        draft = translated[i]
        cap = capacities[i] if capacities and i < len(capacities) else 0.0
        # Terms the glossary could not verify: a chunk mentioning one never takes
        # the embedding fast path (sentence-level similarity barely moves on a
        # wrong key term, which is how coinages like "фароль" survived review),
        # and the review prompt names them so the reviewer can fix them directly.
        risky_here = [t for t in risky_terms if t.lower() in chunk.lower()] if risky_terms else []
        risky_by_chunk[i] = risky_here
        # Deterministic hard errors (wrong pinned glossary rendering, lost or
        # invented number): embedding similarity barely moves on one wrong
        # number/term, so these block the fast path and are named in the
        # review prompt instead of being trusted to the prompt alone.
        draft_violations = _translation_violations(chunk, draft, glossary)
        # Fast path: a draft that already passes the semantic QA gate skips the review pass.
        if not skip_qa and not risky_here and not draft_violations:
            sem = _embedding_similarity(chunk, draft, device)
            if sem is not None and sem >= SEMANTIC_QA_THRESHOLD:
                log(f"  [{i+1}/{len(text_chunks)}] passes QA (embedding {sem:.2f}): "
                    "skipping review", verbose)
                draft, cnd = _safe_condense(trans_model, trans_tok, chunk, draft, cap,
                                            source_lang, target_lang, brief, device,
                                            verbose, i, len(text_chunks), glossary)
                if cnd:
                    condensed_indices.append(i)
                # Same last deterministic gate as the review path: a surviving
                # number/pinned-term error in a condensed line still gets one fix.
                draft, fixed = _fix_violations(trans_model, trans_tok, chunk, draft,
                                               source_lang, target_lang, device, verbose,
                                               brief=brief, glossary=glossary)
                if fixed:
                    violation_fixed.append(i)
                final.append(draft)
                log(f"    -> {draft[:120]!r}", verbose)
                continue

        if risky_here:
            log(f"  [{i+1}/{len(text_chunks)}] mentions unverified term(s) "
                f"{', '.join(risky_here)}: reviewing", verbose)
        if draft_violations:
            log(f"  [{i+1}/{len(text_chunks)}] violation(s) in draft: "
                f"{'; '.join(draft_violations)}: reviewing", verbose)
        log(f"  [{i+1}/{len(text_chunks)}] reviewing translation ...", verbose)
        messages = _review_messages(chunk, draft, glossary, source_lang, target_lang, brief,
                                    risky_terms=risky_here, pinned_violations=draft_violations)
        reviewed = _generate(trans_model, trans_tok, messages, device, DEFAULT_MAX_NEW_TOKENS_REVIEW)

        # Use reviewed if non-empty, else fall back to draft. With QA off
        # nothing else would catch the review making a hard error worse.
        cand = reviewed if reviewed.strip() else draft
        if skip_qa and set(_translation_violations(chunk, cand, glossary)) - set(draft_violations):
            log(f"  [{i+1}/{len(text_chunks)}] review introduced new violation(s); "
                "keeping draft", verbose)
            cand = draft

        # QA gate: back-translate and verify (skippable with --no-qa)
        if skip_qa:
            log(f"  [{i+1}/{len(text_chunks)}] QA check skipped (--no-qa)", verbose)
        else:
            log(f"  [{i+1}/{len(text_chunks)}] QA check (back-translation)...", verbose)
            cand, passed = _qa_gate(trans_model, trans_tok, chunk, cand, source_lang,
                                    target_lang, device, verbose, brief=brief)
            if not passed:
                qa_failed.append(i)

            cand, cnd = _safe_condense(trans_model, trans_tok, chunk, cand, cap,
                                       source_lang, target_lang, brief, device,
                                       verbose, i, len(text_chunks), glossary)
            if cnd:
                condensed_indices.append(i)

        # Last deterministic gate: one targeted fix if a number/pinned term
        # still does not survive (QA scores meaning, not these facts).
        cand, fixed = _fix_violations(trans_model, trans_tok, chunk, cand, source_lang,
                                      target_lang, device, verbose, brief=brief,
                                      glossary=glossary)
        if fixed:
            violation_fixed.append(i)

        final.append(cand)
        log(f"    -> {cand[:120]!r}", verbose)

    # Surviving hard violations (numbers / pinned renderings still wrong after
    # the fix attempt): surfaced in info for the quality sidecar instead of
    # living only in the run log.
    surviving_violations: dict[int, list[str]] = {}
    for i, (chunk, tr_text) in enumerate(zip(text_chunks, final)):
        remaining = _translation_violations(chunk, tr_text, glossary)
        if remaining:
            surviving_violations[i] = remaining
            log(f"  [{i+1}/{len(text_chunks)}] WARNING: surviving violation(s): "
                f"{'; '.join(remaining)}", verbose)

    # Terminology consistency post-check (hallucinated proper nouns).
    term_flags = check_terminology(trans_model, trans_tok, text_chunks, final, glossary,
                                   source_lang, target_lang, device, verbose, brief=brief)

    # Embedding-availability flag for the sidecar: when the embedder failed to
    # load, the semantic QA gate and the fast path silently degrade to
    # back-translation overlap only, so a reviewer reading the sidecar needs to
    # know which signal actually decided each chunk.
    embedding_qa = ("unavailable" if _embed_state["failed"]
                    else ("available" if _embed_state["model"] is not None else "not_used"))

    return final, brief, {"terminology_flags": term_flags, "qa_failed_indices": qa_failed,
                          "condensed_indices": condensed_indices, "risky_terms": risky_terms,
                          "risky_by_chunk": risky_by_chunk, "embedding_qa": embedding_qa,
                          "mode": mode, "violation_fixed_indices": violation_fixed,
                          "surviving_violations": surviving_violations}

def _retry_translation_messages(source_text: str, source_lang: str, target_lang: str,
                                 heard_text: str, brief: str = "",
                                 length_target: int | None = None) -> list[dict]:
    """Build a re-translation prompt that tells the model what was misheard last time.

    With `length_target` (the fitted line's length) the retry is told not to
    outgrow the line the slot already holds: an unbounded retry balloons to
    several times the fitted length and is then rejected anyway, wasting the
    round. Without a target, meaning-focused only.
    """
    system = (
        f"You are a professional dubbing translator. Your previous {target_lang} translation "
        f"was either incorrect or was synthesized into audio that cannot be understood. "
        f"Translate the source text again into natural, fluent {target_lang} that is easy "
        "for a TTS voice to pronounce clearly."
    )
    if length_target:
        system += (
            f"\nKeep the translation at most {length_target} characters: drop modifiers, "
            "never meaning, and keep every number and pinned term."
        )
    if brief:
        system += (
            "\n\n---CONTEXT BRIEF (what the whole video is about; go with it, do not lose it)---\n"
            f"{brief}\n"
        )
    user = (
        f"Translate this transcript from {source_lang} into {target_lang}, so the meaning is "
        "unambiguous and the words are easy to pronounce clearly.\n\n"
        f"---SOURCE TEXT:\n{source_text}\n\n"
        f"---YOUR PREVIOUS OUTPUT (it was heard as, which is wrong):\n{heard_text}\n\n"
        f"Translate ONLY the source text above into {target_lang}, preserving the meaning exactly. "
        f"Write only the {target_lang} translation, no explanations."
    )
    if length_target:
        user += f" Aim for at most {length_target} characters."
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

def _load_translation_model(model_path: Path, device: str, dtype, verbose: bool = True):
    """Load a translation model + tokenizer, or None on failure."""
    try:
        tok = AutoTokenizer.from_pretrained(str(model_path))
        model = AutoModelForCausalLM.from_pretrained(str(model_path), dtype=dtype, device_map=device)
        return model, tok
    except Exception as e:  # noqa: BLE001
        log(f"  WARNING: could not load translation model: {e}", verbose)
        return None, None


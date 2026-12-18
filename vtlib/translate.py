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
from .text import (clean_translation, _fix_repeated_words, _words, _text_similarity, _char_budget,
                   _dice_on_ngrams)


# Module-level cache for the multilingual sentence-embedding model (model,
# tokenizer, device). Populated lazily by _load_embedding_model(); reset to
# None-valued entries by _free_embedding_model(). "failed" remembers a failed
# load so every QA call doesn't retry it (each retry is a Hub round-trip).
_embed_state: dict = {"model": None, "tokenizer": None, "device": None, "failed": False}


def _load_embedding_model(device: str) -> bool:
    """Load the multilingual sentence-embedding model (cached at module level).

    Returns True if the model is available (already loaded or just loaded).
    """
    if _embed_state["model"] is not None:
        return True
    if _embed_state["failed"]:
        return False
    try:
        dtype = torch.float32 if device == "cpu" else torch.bfloat16
        tok = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_ID)
        model = AutoModel.from_pretrained(EMBEDDING_MODEL_ID, dtype=dtype, device_map=device)
        model.eval()
        _embed_state.update(model=model, tokenizer=tok, device=device)
        return True
    except Exception as e:  # noqa: BLE001
        _embed_state["failed"] = True
        log(f"  WARNING: could not load embedding model {EMBEDDING_MODEL_ID!r} ({e}); "
            "translation QA falls back to back-translation overlap only")
        return False

def _free_embedding_model():
    """Free the embedding model and clear the device cache (MPS memory budget)."""
    _embed_state.update(model=None, tokenizer=None, device=None, failed=False)
    gc.collect()
    try:
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass

def _embedding_similarity(a: str, b: str) -> float | None:
    """Cosine similarity between two texts under a multilingual sentence-embedding model.

    Both texts are encoded in one batched forward pass (mean-pooled, L2-normalized),
    so the score is the plain dot product of the two embeddings. Returns 0.0 when
    either text is empty, and None when the model is unavailable, so the caller can
    fall back to another signal instead of failing every translation.
    """
    if not a.strip() or not b.strip():
        return 0.0
    if not _load_embedding_model(_embed_state["device"] or "cpu"):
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
    except Exception:  # noqa: BLE001
        return 0.0

def _generate(trans_model, trans_tok, messages, device, max_new_tokens):
    """Generate LLM response with token-level timing."""
    prompt = trans_tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = trans_tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        output_ids = trans_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    new_ids = output_ids[0][inputs["input_ids"].shape[1]:]
    raw = trans_tok.decode(new_ids, skip_special_tokens=True)
    cleaned = clean_translation(raw)
    return _fix_repeated_words(cleaned)

def _backtranslate(trans_model, trans_tok, text: str, source_lang: str, target_lang: str,
                   device, verbose: bool) -> str:
    """Translate the (target-language) translation back to the source language for QA verification."""
    messages = [
        {"role": "system", "content": f"You are a translator. Translate the following {target_lang} text into {source_lang}. Preserve the meaning exactly, do not improve or polish it."},
        {"role": "user", "content": text},
    ]
    return _generate(trans_model, trans_tok, messages, device, DEFAULT_MAX_NEW_TOKENS_BACKTRANSLATE)

def _retry_translation(trans_model, trans_tok, chunk: str, source_lang: str,
                       target_lang: str, device, verbose: bool, char_budget: int,
                       brief: str, attempt: int) -> str:
    """Re-translate a chunk with an explicit instruction to preserve the meaning."""
    budget_rule = (f" Keep the result within {char_budget} characters." if char_budget else "")
    brief_block = (f"\n\n---CONTEXT BRIEF (what the whole video is about; go with it, do not lose it)---\n{brief}"
                  if brief else "")
    messages = [
        {"role": "system", "content": f"You are a professional translator. Translate the following {source_lang} text into {target_lang}, preserving the meaning exactly. Output ONLY the {target_lang} translation, nothing else.{budget_rule} This is attempt {attempt}.{brief_block}"},
        {"role": "user", "content": chunk},
    ]
    new_translation = _generate(trans_model, trans_tok, messages, device, DEFAULT_MAX_NEW_TOKENS_TRANSLATE)
    new_translation = _fix_repeated_words(new_translation)
    return new_translation

def _qa_gate(trans_model, trans_tok, chunk: str, translation: str, source_lang: str,
             target_lang: str, device, verbose: bool, max_retries: int = 2,
             char_budget: int = 0, brief: str = "") -> tuple[str, bool]:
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
        semantic = _embedding_similarity(chunk, translation)
        lexical = None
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
        new_translation = _retry_translation(trans_model, trans_tok, chunk, source_lang,
                                             target_lang, device, verbose, char_budget, brief,
                                             attempt + 2)
        if not new_translation.strip() or new_translation.strip() == translation.strip():
            log("    QA: retry produced the same text, stopping", verbose)
            break
        translation = new_translation

    log(f"    QA: kept best candidate (score {best_key[0]:.2f})", verbose)
    return best_text, False

def _parse_term_pairs(raw: str) -> dict[str, str]:
    """Parse a {"term": "translation"} reply, salvaging complete pairs from a truncated one."""
    cleaned = re.sub(r"^```(?:json)?\s*", "", clean_translation(raw))
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    if start != -1:
        try:
            obj = json.loads(cleaned[start:cleaned.rfind("}") + 1])
            if isinstance(obj, dict):
                return {str(k).strip(): v.strip() for k, v in obj.items()
                        if isinstance(v, str) and str(k).strip() and v.strip()}
        except json.JSONDecodeError:
            pass
    return {k.strip(): v.strip() for k, v in re.findall(r'"([^"\n]+)"\s*:\s*"([^"\n]+)"', cleaned)
            if k.strip() and v.strip()}


def _term_round_trips(term: str, back: str) -> bool:
    """True if a back-translated rendering reproduces the source term (word- or spelling-level)."""
    t, b = _words(term), _words(back)
    return bool(t) and (t <= b or _dice_on_ngrams(term.lower(), back.lower()) >= 0.7)


def build_glossary(trans_model, trans_tok, source_text: str, target_lang: str,
                   device, verbose: bool, source_lang: str = "English",
                   user_glossary: dict[str, str] | None = None) -> dict[str, str]:
    """Build the term map pinned into every translation prompt.

    The model proposes at most GLOSSARY_MAX_TERMS recurring names and key terms with
    their in-context renderings (parsed tolerantly, so a truncated reply still yields
    its complete pairs). Each rendering is then back-translated on its own and kept
    only if it maps back to the source term: a small model can confidently propose a
    wrong rendering (e.g. "lighthouse" -> "фарфор"/"фонарь"), and pinning it into every
    prompt would spread the error to the whole video. `user_glossary` entries
    (--glossary FILE) are trusted as-is and take precedence.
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
    for term, rendering in list(proposed.items())[:GLOSSARY_MAX_TERMS]:
        if term in user_glossary:
            continue
        messages = [
            {"role": "system", "content": f"Translate the user's {target_lang} term into {source_lang}. "
                                          "Output only the translation."},
            {"role": "user", "content": rendering},
        ]
        back = _generate(trans_model, trans_tok, messages, device, DEFAULT_MAX_NEW_TOKENS_GLOSSARY_TERM)
        if _term_round_trips(term, back):
            verified[term] = rendering
        else:
            rejected.append(f"{term} → {rendering} (back: {back!r})")

    glossary = {**user_glossary, **verified}  # user entries first: prompts pin the first 20
    if user_glossary:
        log(f"  glossary: {len(user_glossary)} user term(s) from --glossary", verbose)
    log(f"  glossary: {len(verified)} verified term(s)"
        + (": " + ", ".join(f"{k} → {v}" for k, v in verified.items()) if verified else ""), verbose)
    if rejected:
        log(f"  glossary: dropped {len(rejected)} rendering(s) that do not round-trip: "
            + "; ".join(rejected), verbose)
    return glossary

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
                          source_lang: str, target_lang: str, char_budget: int = 0,
                          brief: str = "") -> list[dict]:
    """Build translation messages with context brief, glossary, and sliding-window context."""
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
    if char_budget:
        rules += (
            f"\n- The speaker has only a few seconds for this line: keep the translation "
            f"within {char_budget} characters total"
        )
    rules += "\n- Do not repeat lines or add comments, explanations, or preamble"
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
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

def _review_messages(chunk: str, translation: str, glossary: dict[str, str],
                     source_lang: str, target_lang: str, char_budget: int = 0,
                     brief: str = "") -> list[dict]:
    """Build review messages for the review step."""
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
    rules = (
        "\n\nRules:\n"
        f"- The source text is:\n{chunk}\n"
        "- Keep the meaning correct; do not add anything new and do not delete anything\n"
        f"- Output the corrected text in {target_lang} only\n"
        "- Do not repeat one line more than once\n"
        "- Output ONLY the corrected translation, no explanations, no preamble"
    )
    if char_budget:
        rules += f"\n- Keep the result within {char_budget} characters total"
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

def _budget_retry_messages(chunk: str, translation: str, glossary: dict[str, str],
                           source_lang: str, target_lang: str, char_budget: int,
                           brief: str = "", attempt: int = 2) -> list[dict]:
    """Build a re-translation prompt that reports the overage and demands a shorter line.

    The model sees its own previous output verbatim plus the exact overage, and is
    told which attempt this is, so every retry has to make the text genuinely shorter.
    """
    overage = len(translation) - char_budget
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
        "- Write it as natural spoken dialogue, not written prose\n"
        f"- Your previous output was {overage} characters over the budget: try again and "
        f"stay within {char_budget} characters total (this is attempt {attempt})\n"
        "- Do not repeat lines or add comments, explanations, or preamble"
    )
    system += rules

    user = (
        f"Translate this transcript from {source_lang} into {target_lang}.\n\n"
        f"---SOURCE TEXT:\n"
        f"{chunk}\n\n"
        f"---PREVIOUS OUTPUT (too long, it didn't fit the speaker's timing):\n"
        f"{translation}\n\n"
        f"Rewrite it as one natural spoken line within {char_budget} characters, "
        f"preserving the meaning exactly. No explanations."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

def _enforce_char_budget(trans_model, trans_tok, chunk: str, translation: str,
                         source_lang: str, target_lang: str, device, verbose: bool,
                         char_budget: int, glossary: dict[str, str], brief: str = "") -> tuple[str, bool]:
    """Rephrase an over-budget translation until it fits, preserving meaning.

    Returns (translation, fit). Only strictly-shorter candidates replace the current
    text, so the retry loop can never make the line longer between attempts; if the
    budget still isn't met after DEFAULT_MAX_BUDGET_RETRIES attempts, the best
    (shortest) text seen is used and fit=False is reported.
    """
    if char_budget <= 0 or len(translation) <= char_budget:
        return translation, True

    for attempt in range(2, DEFAULT_MAX_BUDGET_RETRIES + 2):
        log(f"    line exceeds budget ({len(translation)} > {char_budget} chars), "
            f"rephrasing (attempt {attempt - 1}/{DEFAULT_MAX_BUDGET_RETRIES}) ...", verbose)
        messages = _budget_retry_messages(chunk, translation, glossary, source_lang,
                                          target_lang, char_budget, brief, attempt)
        candidate = _generate(trans_model, trans_tok, messages, device,
                              DEFAULT_MAX_NEW_TOKENS_TRANSLATE)
        if candidate.strip() and len(candidate) < len(translation):
            translation = candidate

        if len(translation) <= char_budget:
            return translation, True

    log(f"    WARNING: still over budget after {DEFAULT_MAX_BUDGET_RETRIES} "
        f"rephrase attempts ({len(translation)} > {char_budget}), using best effort", verbose)
    return translation, False

def step_translate(trans_model, trans_tok, text_chunks, device, verbose, skip_qa: bool = False,
                   source_lang: str = "en", target_lang: str = "Russian",
                   chunk_ranges: list[tuple[float, float]] | None = None,
                   user_glossary: dict[str, str] | None = None,
                   budgets: list[int] | None = None) -> tuple[list[str], str]:
    """Multi-pass translation: brief + glossary → translate → review → QA gate.

    0. Build a one-time context brief (what the content is, who speaks, tone) and a
       terminology glossary from the full source text
    1. Translate each chunk with the brief, glossary, and surrounding context
    2. Review and fix errors
    3. Rephrase over-budget lines until they fit the segment's character budget
    4. QA gate: back-translate to verify meaning was preserved (skippable)

    When `chunk_ranges` is provided, each chunk gets a character budget derived
    from its source duration, so the translation is speakable within the timing;
    `budgets` overrides that with explicit per-chunk budgets (the pipeline passes a
    generous ceiling and fits the measured audio later, see qa.step_speech_qa).
    """
    log(f"Translating {len(text_chunks)} chunk(s) from {source_lang} to {target_lang} "
        f"(Qwen3, three-pass{' with QA' if not skip_qa else ' without QA'}) ...", verbose)
    source_text = "\n".join(text_chunks)

    # Build context brief and glossary once from all source text.
    brief = build_context_brief(trans_model, trans_tok, source_text, source_lang, target_lang, device, verbose)
    glossary = build_glossary(trans_model, trans_tok, source_text, target_lang, device, verbose,
                              source_lang=source_lang, user_glossary=user_glossary)

    translated: list[str] = []
    for i, chunk in enumerate(text_chunks):
        # Character budget: given per chunk (`budgets`), else from the chunk's source
        # duration (0 = no constraint).
        char_budget = 0
        if budgets and i < len(budgets):
            char_budget = max(0, int(budgets[i]))
        elif chunk_ranges and i < len(chunk_ranges):
            dur = chunk_ranges[i][1] - chunk_ranges[i][0]
            char_budget = _char_budget(dur, target_lang)
        prev = text_chunks[max(0, i - CONTEXT_WINDOW_CHUNKS):i]
        log(f"  [{i+1}/{len(text_chunks)}] translating ({len(chunk)} chars, budget {char_budget}) ...", verbose)
        messages = _translation_messages(chunk, prev, glossary, source_lang, target_lang, char_budget, brief)
        draft = _generate(trans_model, trans_tok, messages, device, DEFAULT_MAX_NEW_TOKENS_TRANSLATE)

        log(f"  [{i+1}/{len(text_chunks)}] reviewing translation ...", verbose)
        messages = _review_messages(chunk, draft, glossary, source_lang, target_lang, char_budget, brief)
        reviewed = _generate(trans_model, trans_tok, messages, device, DEFAULT_MAX_NEW_TOKENS_REVIEW)

        # Use reviewed if non-empty, else fall back to draft
        final = reviewed if reviewed.strip() else draft

        # Fit to the source segment's timing: rephrase while the line exceeds the
        # character budget (runs before QA so the shortened text is what gets verified).
        if char_budget:
            final, _ = _enforce_char_budget(trans_model, trans_tok, chunk, final,
                                            source_lang, target_lang, device, verbose,
                                            char_budget, glossary, brief)

        # QA gate: back-translate and verify (skippable with --no-qa)
        if skip_qa:
            log(f"  [{i+1}/{len(text_chunks)}] QA check skipped (--no-qa)", verbose)
        else:
            log(f"  [{i+1}/{len(text_chunks)}] QA check (back-translation)...", verbose)
            final, passed = _qa_gate(trans_model, trans_tok, chunk, final, source_lang,
                                     target_lang, device, verbose, char_budget=char_budget,
                                     brief=brief)

        translated.append(final)
        log(f"    -> {final[:120]!r}", verbose)

    return translated, brief

def _condense_messages(source_text: str, current: str, max_chars: int, source_lang: str,
                       target_lang: str, brief: str = "") -> list[dict]:
    """Build a prompt that shortens a dub line to `max_chars` while keeping its meaning.

    Used when the synthesized line is measured to be too long for its time slot even
    at the fast pace: condensing deliberately (drop filler, keep facts) beats both
    cutting the audio off and crushing the tempo.
    """
    system = (
        f"You are a professional dubbing translator. The {target_lang} line below is too long to "
        f"be spoken in the time the speaker has. Rewrite it shorter, as natural spoken "
        f"{target_lang}, keeping the essential meaning of the {source_lang} source: keep names, "
        "numbers, facts and negations; drop filler, repetition and secondary detail. "
        f"Output ONLY the rewritten {target_lang} line."
    )
    if brief:
        system += (
            "\n\n---CONTEXT BRIEF (what the whole video is about; go with it, do not lose it)---\n"
            f"{brief}\n"
        )
    over = max(0, round(100 * (len(current) - max_chars) / max(1, len(current))))
    user = (
        f"---SOURCE ({source_lang}):\n{source_text}\n\n"
        f"---CURRENT {target_lang} LINE ({len(current)} characters, about {over}% too long):\n"
        f"{current}\n\n"
        f"Rewrite it in at most {max_chars} characters."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

def _retry_translation_messages(source_text: str, source_lang: str, target_lang: str,
                                 heard_text: str, brief: str = "",
                                 max_chars: int | None = None) -> list[dict]:
    """Build a re-translation prompt that tells the model what was misheard last time.

    `max_chars`, when given, caps the length so a retry cannot outgrow the time slot.
    """
    system = (
        f"You are a professional dubbing translator. Your previous {target_lang} translation "
        f"was either incorrect or was synthesized into audio that cannot be understood. "
        f"Translate the source text again into natural, fluent {target_lang} that is easy "
        "for a TTS voice to pronounce clearly."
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
        + (f" Keep it within {max_chars} characters." if max_chars else "")
    )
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


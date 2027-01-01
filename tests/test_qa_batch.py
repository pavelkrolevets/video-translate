#!/usr/bin/env python3
"""Model-free unit tests for the batched QA generation helpers.

No models load and no GPU is touched: the translation model and the ASR model
are replaced by stubs that record how they were called. The helpers under test
are what the QA loops use to send many independent prompts/clips over in one
batched call instead of one model call per unit:

  - vtlib.translate._generate_batch: left-padded batched generation, one
    response per message list, output cleaned like _generate
  - vtlib.asr._transcribe_batch: clips go over in ASR_VERIFY_BATCH_SIZE-sized
    batches, one text per clip, in order
  - vtlib.translate.build_glossary: a term whose first rendering fails the
    round-trip check gets one best-of-N retry (up to GLOSSARY_TERM_CANDIDATES
    established alternatives, the best round-tripping one kept); a term whose
    candidates all fail is dropped and reported as risky
  - vtlib.translate._review_messages: the review prompt carries the
    agent/patient, number/name/unit and anti-coinage rules, and names the
    risky terms when there are any
  - vtlib.translate.step_translate: a chunk mentioning a risky term never takes
    the embedding fast path - it is forced through the review pass
  - vtlib.translate._maybe_condense: an extreme-overflow unit (translation
    longer than capacity x CONDENSE_OVERFLOW_FACTOR) is compressed once with a
    char budget of capacity x CONDENSE_TARGET_FACTOR; the compressed line is
    kept only if it clears the relaxed meaning gate, otherwise the full line
    stays and placement ratchets exactly as before
  - pipeline._resident_qa_asr_fits: the free-memory guard for keeping the ASR
    model resident across the QA stages

Run: .venv/bin/python tests/test_qa_batch.py
Exit code is 0 only if every check passed.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import vtlib.asr as asr_mod
from vtlib.asr import _transcribe_batch
from vtlib.translate import _generate_batch

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok  ' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


class _StubBatch(dict):
    """Dict of tensors that supports .to(device) like a BatchEncoding."""
    def to(self, device):  # noqa: ANN001, ARG002
        return self


class _StubTokenizer:
    """Minimal tokenizer stand-in: records the batch shape and decodes generated
    rows back to the strings the stub model produced."""
    def __init__(self, outputs: list[str]):
        self._outputs = outputs
        self.padding_side_seen: str | None = None
        self.prompt_count = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True,  # noqa: ARG002
                            enable_thinking=False):  # noqa: ARG002
        return " ".join(m["content"] for m in messages)

    def __call__(self, prompts, return_tensors=None, padding=False, padding_side=None):  # noqa: ARG002
        self.padding_side_seen = padding_side
        self.prompt_count = len(prompts)
        width = max(1, max(len(p) for p in prompts))
        return _StubBatch({"input_ids": torch.zeros(len(prompts), width, dtype=torch.long)})

    def batch_decode(self, new_ids, skip_special_tokens=True):  # noqa: ARG002
        return [self._outputs[int(row[-1]) - 1] for row in new_ids]


class _StubModel:
    """Minimal generate() stand-in: one call for the whole batch, the generated
    column encodes the response index (1-based) for the stub tokenizer."""
    def __init__(self):
        self.calls = 0
        self.kwargs_seen: dict | None = None

    def generate(self, **inputs):
        self.calls += 1
        self.kwargs_seen = inputs
        ids = inputs["input_ids"]
        extra = torch.arange(1, ids.shape[0] + 1, dtype=torch.long).unsqueeze(1)
        return torch.cat([ids, extra], dim=1)


def _msgs(*contents: str) -> list[list[dict]]:
    return [[{"role": "user", "content": c}] for c in contents]


def test_generate_batch() -> None:
    print("_generate_batch:")
    model, tok = _StubModel(), _StubTokenizer([])
    check("empty list -> no call, no output",
          _generate_batch(model, tok, [], "cpu", 16) == [] and model.calls == 0)

    outputs = ["«Привет»", "да да да", "мир"]
    tok = _StubTokenizer(outputs)
    model = _StubModel()
    out = _generate_batch(model, tok, _msgs("a", "bb", "ccc"), "cpu", 16)
    check("one generate call for the whole batch", model.calls == 1, f"calls={model.calls}")
    check("prompts padded on the left", tok.padding_side_seen == "left",
          f"padding_side={tok.padding_side_seen!r}")
    check("greedy by default (do_sample=False)",
          model.kwargs_seen is not None and model.kwargs_seen.get("do_sample") is False)
    check("max_new_tokens forwarded",
          model.kwargs_seen is not None and model.kwargs_seen.get("max_new_tokens") == 16)
    check("one response per message, in order", out == ["Привет", "да да", "мир"], repr(out))

    model, tok = _StubModel(), _StubTokenizer(["x", "y"])
    _generate_batch(model, tok, _msgs("a", "b"), "cpu", 32,
                    temperature=0.7, top_p=0.9)
    check("sampling kwargs forwarded",
          model.kwargs_seen is not None
          and model.kwargs_seen.get("do_sample") is True
          and model.kwargs_seen.get("temperature") == 0.7
          and model.kwargs_seen.get("top_p") == 0.9,
          repr(model.kwargs_seen))


class _BatchLimitModel(_StubModel):
    """Fails with an MPS-style OOM whenever the batch exceeds `limit`."""

    def __init__(self, limit: int):
        super().__init__()
        self.limit = limit

    def generate(self, **inputs):
        if inputs["input_ids"].shape[0] > self.limit:
            self.calls += 1  # count the failed attempt too
            raise RuntimeError("MPS backend out of memory")
        return super().generate(**inputs)


class _BoomModel(_StubModel):
    def generate(self, **inputs):
        self.calls += 1
        raise ValueError("not an OOM")


def test_generate_batch_bounded_and_oom_split() -> None:
    print("_generate_batch bounded + OOM split:")
    import vtlib.translate as tr

    real_size = tr.TRANSLATE_BATCH_SIZE
    try:
        # 10 prompts at batch size 4 -> 3 generate calls (4/4/2), never one
        # unbounded call over the whole set (the suspects/misheard callers
        # pass every unit; that is what OOMed on long videos).
        tr.TRANSLATE_BATCH_SIZE = 4
        model, tok = _StubModel(), _StubTokenizer(["a", "b", "c", "d"])
        out = _generate_batch(model, tok, _msgs(*[str(i) for i in range(10)]), "cpu", 16)
        check("oversized set is split into TRANSLATE_BATCH_SIZE sub-batches",
              model.calls == 3, f"calls={model.calls}")
        check("chunked batch returns one response per prompt", len(out) == 10, repr(out))

        # A sub-batch that OOMs is halved until it fits, order preserved.
        tr.TRANSLATE_BATCH_SIZE = 4
        model, tok = _BatchLimitModel(limit=2), _StubTokenizer(["a", "b"])
        out = _generate_batch(model, tok, _msgs("a", "b", "c", "d"), "cpu", 16)
        check("OOM sub-batch splits in half and recovers", len(out) == 4, repr(out))
        check("OOM recovery made 1 failed + 2 successful calls", model.calls == 3,
              f"calls={model.calls}")

        # Non-OOM errors propagate immediately, without splitting.
        tr.TRANSLATE_BATCH_SIZE = 4
        model, tok = _BoomModel(), _StubTokenizer(["a"])
        try:
            _generate_batch(model, tok, _msgs("a", "b", "c"), "cpu", 16)
            raised = False
        except ValueError:
            raised = True
        check("non-OOM error propagates without splitting", raised and model.calls == 1,
              f"raised={raised} calls={model.calls}")
    finally:
        tr.TRANSLATE_BATCH_SIZE = real_size
    check("_is_oom recognises MPS and CUDA OOM, not other errors",
          tr._is_oom(RuntimeError("MPS backend out of memory"))
          and tr._is_oom(RuntimeError("CUDA out of memory"))
          and not tr._is_oom(ValueError("nope")))


class _StubASR:
    """Records the batch sizes it receives; returns identifiable texts."""
    def __init__(self):
        self.batch_sizes: list[int] = []

    def transcribe(self, clips, language=None):  # noqa: ARG002
        self.batch_sizes.append(len(clips))
        b = len(self.batch_sizes)
        return [SimpleNamespace(text=f"b{b}t{i}") for i in range(len(clips))]


def test_transcribe_batch() -> None:
    print("_transcribe_batch:")
    clips = [(np.zeros(160, dtype=np.float32), 16000)] * 40
    stub = _StubASR()
    size = asr_mod.ASR_VERIFY_BATCH_SIZE
    asr_mod.ASR_VERIFY_BATCH_SIZE = 16
    try:
        out = _transcribe_batch(stub, clips, "Russian", False)
        check("40 clips -> batches of 16/16/8", stub.batch_sizes == [16, 16, 8],
              repr(stub.batch_sizes))
        check("one text per clip, in order",
              len(out) == 40 and out[0] == "b1t0" and out[15] == "b1t15"
              and out[16] == "b2t0" and out[39] == "b3t7",
              f"len={len(out)} first={out[0]!r} mid={out[39]!r}")
        check("empty clip list -> no call",
              _transcribe_batch(stub, [], "Russian", False) == [])
    finally:
        asr_mod.ASR_VERIFY_BATCH_SIZE = size
    check("batch size config is positive", size >= 1, f"size={size}")


def test_resident_asr_guard() -> None:
    print("_resident_qa_asr_fits:")
    import pipeline
    import psutil

    real_vm = psutil.virtual_memory

    class _FakeVM:
        def __init__(self, avail_gb: float):
            self.available = int(avail_gb * 2**30)

    try:
        psutil.virtual_memory = lambda: _FakeVM(40.0)
        check("40 GB available -> resident", pipeline._resident_qa_asr_fits() is True)
        psutil.virtual_memory = lambda: _FakeVM(24.0)
        check("24 GB available -> resident (threshold)",
              pipeline._resident_qa_asr_fits() is True)
        psutil.virtual_memory = lambda: _FakeVM(23.9)
        check("23.9 GB available -> not resident",
              pipeline._resident_qa_asr_fits() is False)

        def _boom():
            raise RuntimeError("no memory info")
        psutil.virtual_memory = _boom
        check("psutil failure -> not resident (conservative)",
              pipeline._resident_qa_asr_fits() is False)
    finally:
        psutil.virtual_memory = real_vm


def test_glossary_best_of_n() -> None:
    print("build_glossary best-of-N retry:")
    import vtlib.translate as tr

    # A term whose first rendering fails the round-trip check gets one best-of-N
    # retry: up to GLOSSARY_TERM_CANDIDATES established alternatives in a single
    # prompt (naming the failed rendering AND its back-translation as the
    # direction), all candidates back-translated in one batch, and the best
    # round-tripping candidate kept. A weak model's second guess is often as
    # wrong as its first, so the retry keeps the best of several instead of
    # betting on one (the vacuum then gets filled by a hallucinated one:
    # "lighthouse" -> "фароль").
    scripted: list[list[str]] = [
        ["traffic light", "шторм"],        # call 1: back-translations of the first renderings
        ["1. маяк\n2. фонарь\n3. лампа"],  # call 2: candidate renderings for the failed term
        ["beacon", "lamp", "light"],       # call 3: back-translations of the candidates
    ]
    sem_scores = {"traffic light": 0.30, "шторм": 0.90,
                  "beacon": 0.80, "lamp": 0.20, "light": 0.10}
    calls: list[list[list[dict]]] = []

    def fake_generate(*a, **k):  # noqa: ARG001
        return '{"lighthouse": "светофор", "storm": "буря"}'

    def fake_generate_batch(model, tok, messages_list, device, max_new_tokens, **k):  # noqa: ARG001
        calls.append(messages_list)
        return scripted.pop(0)

    def fake_similarity(term, back, device):  # noqa: ARG001
        return sem_scores.get(back, 0.1)

    real = (tr._generate, tr._generate_batch, tr._embedding_similarity)
    tr._generate, tr._generate_batch, tr._embedding_similarity = \
        fake_generate, fake_generate_batch, fake_similarity
    try:
        glossary, risky = tr.build_glossary(None, None, "The lighthouse and the storm.",
                                            "Russian", "cpu", False, source_lang="English")
    finally:
        tr._generate, tr._generate_batch, tr._embedding_similarity = real

    check("best-of-N retry pins the best round-tripping candidate",
          glossary.get("lighthouse") == "маяк", repr(glossary))
    check("round-tripping term verified on the first pass",
          glossary.get("storm") == "буря", repr(glossary))
    check("no risky terms when a candidate round-trips", risky == [], repr(risky))
    check("three batched calls (first backs, candidates, candidate backs)",
          len(calls) == 3, f"calls={len(calls)}")
    hint = " ".join(m["content"] for m in calls[1][0]) if len(calls) > 1 else ""
    check("retry hint names the failed rendering and its back-translation",
          "светофор" in hint and "traffic light" in hint, hint[:200])
    check("retry hint asks for up to GLOSSARY_TERM_CANDIDATES renderings",
          f"up to {tr.GLOSSARY_TERM_CANDIDATES}" in hint, hint[:200])

    # Candidates that all fail: the term is dropped and reported as risky, never
    # pinned with a wrong word.
    scripted2: list[list[str]] = [["traffic light"], ["1. фонарь\n2. лампа"],
                                  ["lamp", "lantern"]]
    sem2 = {"traffic light": 0.30, "lamp": 0.20, "lantern": 0.10}
    calls2: list[list[list[dict]]] = []
    tr._generate = lambda *a, **k: '{"lighthouse": "светофор"}'
    tr._generate_batch = lambda m, t, ml, d, n, **k: (calls2.append(ml), scripted2.pop(0))[1]
    tr._embedding_similarity = lambda term, back, device: sem2.get(back, 0.1)
    try:
        glossary2, risky2 = tr.build_glossary(None, None, "The lighthouse.", "Russian",
                                              "cpu", False, source_lang="English")
    finally:
        tr._generate, tr._generate_batch, tr._embedding_similarity = real
    check("all candidates failing drops the term instead of pinning it",
          "lighthouse" not in glossary2, repr(glossary2))
    check("a fully failed term is reported as risky", risky2 == ["lighthouse"], repr(risky2))


def test_parse_candidate_lines() -> None:
    print("_parse_candidate_lines:")
    import vtlib.translate as tr

    raw = "1. маяк\n2)фонарь\n- лампа\nмаяк\nпропуск"
    check("numbered/bulleted lines parse, duplicates drop, limit holds",
          tr._parse_candidate_lines(raw, 3) == ["маяк", "фонарь", "лампа"],
          repr(tr._parse_candidate_lines(raw, 3)))
    check("empty output parses to nothing", tr._parse_candidate_lines("", 3) == [])
    check("unnumbered plain lines are kept",
          tr._parse_candidate_lines("маяк\nлампа", 5) == ["маяк", "лампа"])
    check("one-line numbered list splits into separate candidates",
          tr._parse_candidate_lines("1. маяк 2. световой сигнал 3. фонарь", 3)
          == ["маяк", "световой сигнал", "фонарь"],
          repr(tr._parse_candidate_lines("1. маяк 2. световой сигнал 3. фонарь", 3)))
    check("one-line list respects the limit",
          tr._parse_candidate_lines("1. маяк 2. фонарь 3. лампа", 2)
          == ["маяк", "фонарь"])
    print("_parse_term_pairs:")
    pairs = tr._parse_term_pairs(
        '{"flash pattern": "режим мигания 2. схема миганий 3. последовательность вспышек", '
        '"logbook": "журнал"}')
    check("JSON value with numbered alternatives pins only the first",
          pairs == {"flash pattern": "режим мигания", "logbook": "журнал"}, repr(pairs))
    pairs = tr._parse_term_pairs('{"rate": "1.5 (decimal)"}')
    check("decimal values are not split", pairs == {"rate": "1.5 (decimal)"}, repr(pairs))


def test_review_messages_rules() -> None:
    print("_review_messages rules:")
    import vtlib.translate as tr

    msgs = tr._review_messages("The worker replaced the oil lamps.",
                               "Масляные лампы заменили рабочие.", {}, "English", "Russian")
    sys_txt = msgs[0]["content"]
    check("review prompt keeps the agent/patient rule",
          "agent and the patient" in sys_txt)
    check("review prompt keeps the number/name/unit rule",
          "number, quantity, name and unit" in sys_txt)
    check("review prompt keeps the anti-coinage rule",
          "never invent or coin" in sys_txt)
    check("no risky-terms block without risky terms",
          "no verified" not in sys_txt)

    msgs2 = tr._review_messages("The Fresnel lens focuses the light.", "reviewed", {},
                                "English", "Russian", risky_terms=["Fresnel lens"])
    sys2 = msgs2[0]["content"]
    check("risky terms are named in the review prompt",
          "Fresnel lens" in sys2 and "never with an invented word" in sys2, sys2[-400:])


def test_step_translate_risky_bypass() -> None:
    print("step_translate risky-term bypass:")
    import vtlib.translate as tr

    # A chunk mentioning a term the glossary could not verify never takes the
    # embedding fast path: sentence-level similarity barely moves on a wrong key
    # term (that is how coinages like "фароль" survived review), so the chunk is
    # forced through the review pass, whose prompt names the risky term.
    chunks = ["The Fresnel lens focuses the light.", "The storm is coming."]
    gen_calls: list[list[dict]] = []

    def fake_generate(model, tok, messages, device, max_new_tokens, **k):  # noqa: ARG001
        gen_calls.append(messages)
        return "reviewed" if "reviewer" in messages[0]["content"] else "draft"

    real = (tr.build_context_brief, tr.build_glossary, tr._generate,
            tr._embedding_similarity, tr._qa_gate, tr.check_terminology)
    tr.build_context_brief = lambda *a, **k: ""
    tr.build_glossary = lambda *a, **k: ({}, ["Fresnel lens"])
    tr._generate = fake_generate
    tr._embedding_similarity = lambda a, b, device: 0.95   # above the fast-path threshold
    tr._qa_gate = lambda *a, **k: (a[3], True)
    tr.check_terminology = lambda *a, **k: []
    try:
        final, _brief, info = tr.step_translate(None, None, chunks, "cpu", False,
                                                source_lang="English",
                                                target_lang="Russian", mode="per_chunk")
    finally:
        (tr.build_context_brief, tr.build_glossary, tr._generate,
         tr._embedding_similarity, tr._qa_gate, tr.check_terminology) = real

    review_calls = [m for m in gen_calls if "reviewer" in m[0]["content"]]
    check("risky chunk is reviewed despite a passing embedding score",
          len(review_calls) == 1, f"reviews={len(review_calls)}")
    check("reviewed chunk keeps the review output",
          final == ["reviewed", "draft"], repr(final))
    check("review prompt names the risky term",
          review_calls and "Fresnel lens" in review_calls[0][0]["content"])
    check("clean chunk takes the fast path (no review)",
          len(gen_calls) == 3, f"calls={len(gen_calls)}")
    check("info carries risky terms per chunk",
          info.get("risky_by_chunk") == [["Fresnel lens"], []], repr(info.get("risky_by_chunk")))
    check("info carries the risky-terms list",
          info.get("risky_terms") == ["Fresnel lens"], repr(info.get("risky_terms")))
    check("info reports the embedding QA signal state",
          info.get("embedding_qa") == "not_used", repr(info.get("embedding_qa")))


def test_maybe_condense() -> None:
    print("_maybe_condense:")
    import vtlib.translate as tr

    cap = 40.0  # capacity in chars; overflow threshold = cap * CONDENSE_OVERFLOW_FACTOR
    of = tr.CONDENSE_OVERFLOW_FACTOR
    tf = tr.CONDENSE_TARGET_FACTOR
    budget = max(20, int(cap * tf))

    real = (tr._generate, tr._embedding_similarity, tr._backtranslate, tr._text_similarity)

    def _no_generate(*a, **k):  # noqa: ARG001
        raise AssertionError("condensation must not call the model here")

    try:
        # 1. Sub-threshold unit: no condensation call at all.
        short = "x" * int(cap * (of - 0.5))  # comfortably below the overflow threshold
        tr._generate = _no_generate
        tr._embedding_similarity = lambda chunk, cand, device: 0.99  # noqa: ARG005
        text, condensed = tr._maybe_condense(None, None, "source", short, cap,
                                             "English", "Russian", "", "cpu", False, 0, 1)
        check("sub-threshold unit passes through untouched",
              text == short and not condensed, f"condensed={condensed}")

        # 2. Exactly at the overflow threshold: still not condensed (strictly longer needed).
        at = "x" * int(cap * of)
        text, condensed = tr._maybe_condense(None, None, "source", at, cap,
                                             "English", "Russian", "", "cpu", False, 0, 1)
        check("unit at exactly cap x OVERFLOW_FACTOR is not condensed",
              text == at and not condensed)

        # 2b. Just above the (lowered) trigger: condensation fires.
        over = "x" * int(cap * (of + 0.1))
        tr._generate = lambda *a, **k: "z" * budget  # noqa: ARG005
        tr._embedding_similarity = lambda chunk, cand, device: 0.90  # noqa: ARG005
        text, condensed = tr._maybe_condense(None, None, "source", over, cap,
                                             "English", "Russian", "", "cpu", False, 0, 1)
        check("unit just above cap x OVERFLOW_FACTOR is condensed",
              condensed and text == "z" * budget, f"condensed={condensed}")

        # 3. Extreme overflow, condensation passes the semantic gate -> compressed line kept.
        long = "y" * int(cap * (of + 0.5))
        tr._generate = lambda *a, **k: "z" * budget  # stub compressed reply within budget
        tr._embedding_similarity = lambda chunk, cand, device: \
            0.90 if cand == "z" * budget else 0.10
        text, condensed = tr._maybe_condense(None, None, "source", long, cap,
                                             "English", "Russian", "", "cpu", False, 3, 7)
        check("passing candidate is kept and flagged condensed",
              condensed and text == "z" * budget, f"len={len(text)} condensed={condensed}")

        # 4. Extreme overflow, condensation fails the gate -> full line stays.
        tr._embedding_similarity = lambda chunk, cand, device: 0.30  # noqa: ARG005
        text, condensed = tr._maybe_condense(None, None, "source", long, cap,
                                             "English", "Russian", "", "cpu", False, 3, 7)
        check("failing candidate falls back to the full line",
              not condensed and text == long, f"condensed={condensed}")

        # 5. Empty condensation output -> full line stays.
        tr._generate = lambda *a, **k: "   "
        tr._embedding_similarity = lambda chunk, cand, device: 0.90  # noqa: ARG005
        text, condensed = tr._maybe_condense(None, None, "source", long, cap,
                                             "English", "Russian", "", "cpu", False, 3, 7)
        check("empty condensation output keeps the full line",
              not condensed and text == long)

        # 6. No embedder -> the gate falls back to back-translation overlap.
        tr._generate = lambda *a, **k: "z" * budget
        tr._embedding_similarity = lambda chunk, cand, device: None  # embedder unavailable
        tr._backtranslate = lambda m, t, text_, sl, tl, d, v: "the source says it"  # noqa: ARG005
        tr._text_similarity = lambda a, b: 0.80  # above CONDENSE_LEXICAL_FLOOR
        text, condensed = tr._maybe_condense(None, None, "source", long, cap,
                                             "English", "Russian", "", "cpu", False, 3, 7)
        check("lexical fallback keeps a passing candidate",
              condensed and text == "z" * budget)
        tr._text_similarity = lambda a, b: 0.20  # below CONDENSE_LEXICAL_FLOOR
        text, condensed = tr._maybe_condense(None, None, "source", long, cap,
                                             "English", "Russian", "", "cpu", False, 3, 7)
        check("lexical fallback rejects a failing candidate",
              not condensed and text == long)

        # 8. Over-budget but gate-passing and shorter: accepted as the best
        # available compression (chains are capped at two attempts).
        tr._generate = lambda *a, **k: "z" * (budget + 20)  # noqa: ARG005
        tr._embedding_similarity = lambda chunk, cand, device: 0.99  # noqa: ARG005
        text, condensed = tr._maybe_condense(None, None, "source", long, cap,
                                             "English", "Russian", "", "cpu", False, 3, 7)
        check("over-budget gate-passing candidate accepted",
              condensed and text == "z" * (budget + 20), f"condensed={condensed}")

        # 9. Greedy attempt over budget, sampled retry within budget and passing.
        calls = []
        def _greedy_then_sampled(*a, **k):  # noqa: ARG001
            calls.append(bool(k.get("temperature")))
            return "z" * (budget + 20) if not k.get("temperature") else "z" * budget
        tr._generate = _greedy_then_sampled
        tr._embedding_similarity = lambda chunk, cand, device: 0.90  # noqa: ARG005
        text, condensed = tr._maybe_condense(None, None, "source", long, cap,
                                             "English", "Russian", "", "cpu", False, 3, 7)
        check("sampled retry accepted when greedy attempt is over budget",
              condensed and text == "z" * budget and calls == [False, True],
              f"condensed={condensed} calls={calls}")

        # 10. Second-attempt gate failure keeps the first gate-passing
        # over-budget candidate instead of falling back to the full line.
        tr._embedding_similarity = lambda chunk, cand, device: \
            0.90 if len(cand) == budget + 20 else 0.30  # noqa: ARG005
        calls = {"n": 0}
        def _first_pass_then_fail(*a, **k):  # noqa: ARG001
            calls["n"] += 1
            return "z" * (budget + 20) if calls["n"] == 1 else "z" * (budget + 30)
        tr._generate = _first_pass_then_fail
        text, condensed = tr._maybe_condense(None, None, "source", long, cap,
                                             "English", "Russian", "", "cpu", False, 3, 7)
        check("second-attempt gate failure keeps first candidate",
              condensed and text == "z" * (budget + 20),
              f"condensed={condensed} len={len(text)}")

        # 11. Chained compressions are capped at three attempts (the third
        # against a stricter budget): the shortest gate-passing candidate is
        # kept even if it is still over the first budget.
        lengths = iter([budget + 20, budget + 10, budget])
        calls = {"n": 0}
        def _chain(*a, **k):  # noqa: ARG001,ARG005
            calls["n"] += 1
            return "z" * next(lengths)
        tr._generate = _chain
        tr._embedding_similarity = lambda chunk, cand, device: 0.90  # noqa: ARG005
        text, condensed = tr._maybe_condense(None, None, "source", long, cap,
                                              "English", "Russian", "", "cpu", False, 3, 7)
        check("three-attempt chain keeps shortest gate-passing candidate",
              condensed and text == "z" * budget and calls["n"] == 3,
              f"condensed={condensed} calls={calls['n']}")
    finally:
        tr._generate, tr._embedding_similarity, tr._backtranslate, tr._text_similarity = real

    # 7. The compression prompt carries the char budget and the current line.
    msgs = tr._condense_messages("The old lighthouse stood above the storm.",
                                 "Старый маяк стоял над бурей.", 33,
                                 "English", "Russian", "brief text")
    sys_txt = msgs[0]["content"]
    usr_txt = msgs[1]["content"]
    check("condensation prompt states the char budget",
          "33 characters" in sys_txt and "33 characters" in usr_txt)
    check("condensation prompt carries the source and the current line",
          "The old lighthouse" in usr_txt and "Старый маяк" in usr_txt)
    check("condensation prompt carries the context brief",
          "brief text" in sys_txt)
    check("condensation prompt keeps the anti-coinage rule",
          "never invent" in sys_txt)


def test_speech_qa_fast_pace() -> None:
    print("step_speech_qa fast-pace / Clone re-render:")
    import vtlib.qa as qa
    from vtlib.config import FAST_PACE_INSTRUCT

    SR = 100
    texts = ["first line", "short", "third line"]
    sources = ["First line.", "Short.", "Third line."]

    def _run(speaker: str, scripted: list[list[float]]) -> tuple[list, list, list]:
        calls: list[tuple[list[str], list[str], str]] = []

        def fake_synthesize(model, texts_, speaker_, language, ref_audio=None, **k):  # noqa: ARG001
            calls.append((list(texts_), list(k.get("instructs") or []), speaker_))
            durations = scripted.pop(0)
            if k.get("phrase_timings") is not None:
                k["phrase_timings"][:] = [None] * len(texts_)
            return [(np.zeros(int(d * SR), dtype=np.float32), SR) for d in durations]

        real = (qa._load_tts_model, qa.synthesize_units)
        qa._load_tts_model = lambda *a, **k: object()  # noqa: ARG005
        qa.synthesize_units = fake_synthesize
        try:
            texts_out, audios, kept, meta = qa.step_speech_qa(
                list(texts), list(sources), ("English", "Russian"), speaker,
                "ref.wav" if speaker == "Clone" else None,
                Path("unused"), Path("unused"), (Path("a"), Path("b")),
                "cpu", None, False, slots=[1.0] * 3, verify=False)
        finally:
            qa._load_tts_model, qa.synthesize_units = real
        return calls, meta, kept

    # Clone: units 0 (need 2.0) and 2 (need 1.2) are over the 1.15 comfort;
    # the re-render is shorter, but must not be marked fast (no instruct exists).
    calls, meta, kept = _run("Clone", [[2.0, 0.5, 1.2], [1.0, 1.0]])
    check("Clone: over-comfort units re-rendered", len(calls) == 2 and calls[1][0] == ["first line", "third line"],
          repr(calls))
    check("Clone: re-render kept the shorter audio",
          abs(meta[0]["natural"] - 1.0) < 1e-9 and abs(meta[2]["natural"] - 1.0) < 1e-9, repr(meta))
    check("Clone: re-rendered units are not marked fast",
          all(not m["fast"] for m in meta), repr(meta))
    check("Clone: fitting unit not re-rendered", kept == [0, 1, 2])

    # Named speaker: same geometry takes the fast-pace instruction and is marked fast.
    calls, meta, _kept = _run("Riley", [[2.0, 0.5, 1.2], [1.0, 1.0]])
    check("named speaker: fast-pace instruction on the re-render",
          len(calls) == 2 and calls[1][1] == [FAST_PACE_INSTRUCT] * 2, repr(calls))
    check("named speaker: re-rendered units marked fast",
          meta[0]["fast"] and not meta[1]["fast"] and meta[2]["fast"], repr(meta))


def main() -> int:
    test_speech_qa_fast_pace()
    test_generate_batch()
    test_generate_batch_bounded_and_oom_split()
    test_transcribe_batch()
    test_resident_asr_guard()
    test_glossary_best_of_n()
    test_parse_candidate_lines()
    test_review_messages_rules()
    test_step_translate_risky_bypass()
    test_maybe_condense()
    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {', '.join(FAILURES)}")
        return 1
    print("All unit tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
#!/usr/bin/env python3
"""Model-free unit tests for the deterministic translation guards.

No models load. Covers the hard-error checks the embedding QA gate cannot
make reliably (one wrong number or pinned glossary rendering in an otherwise
identical sentence): _number_tokens / _normalize_number_token,
_glossary_violations, _translation_violations, _fix_violations (scripted
_generate), _safe_condense reverting a number-dropping compression, and
step_translate blocking the embedding fast path on a violation.

Run: .venv/bin/python tests/test_translation_guards.py
Exit code is 0 only if every check passed.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import vtlib.translate as tmod
from vtlib.translate import (_number_tokens, _glossary_violations, _translation_violations,
                             _fix_violations, _safe_condense, _review_messages,
                             step_translate)

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok  ' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def test_numbers() -> None:
    print("_number_tokens:")
    check("thousands + decimal stay separate",
          _number_tokens("1,000 3.5 12:30 42") == ["1000", "3.5", "42"],
          repr(_number_tokens("1,000 3.5 12:30 42")))
    check("space thousands separator", _number_tokens("1 000 ватт") == ["1000"])
    check("European decimal", _number_tokens("1.234,56") == ["1234.56"])
    check("US decimal", _number_tokens("1,234.56") == ["1234.56"])
    check("time-of-day excluded", _number_tokens("at 2:30 pm and 14:30") == [])
    check("decimal separator presentation is free",
          _translation_violations("3.5 volts", "3,5 вольт") == [])
    check("swapped number reported both ways",
          _translation_violations("42 lamps", "24 лампы") ==
          ["number '42' from the source is missing", "number '24' was invented (not in the source)"],
          repr(_translation_violations("42 lamps", "24 лампы")))
    check("invented year", _translation_violations("In 2024", "В 2025") != [])
    check("duplicate source number must appear twice",
          _translation_violations("5 and 5", "5 и один") != [])


def test_glossary() -> None:
    print("_glossary_violations:")
    g = {"lighthouse": "маяк", "Fresnel lens": "линза Френеля"}
    check("pinned rendering present", _glossary_violations("The lighthouse glowed", "Маяк светил", g) == [])
    check("inflected rendering counts", _glossary_violations("The lighthouse glowed", "Маяка светил", g) == [])
    check("wrong rendering flagged",
          _glossary_violations("The lighthouse glowed", "Фонарь светил", g) == [("lighthouse", "маяк")])
    check("term absent from source is not required",
          _glossary_violations("The house glowed", "Дом светил", g) == [])
    check("case-insensitive term match",
          _glossary_violations("The LIGHTHOUSE glowed", "Фонарь светил", g) != [])
    check("multiword term, inflected second word",
          _glossary_violations("A Fresnel lens", "Линза Френеля", g) == [])


class _StubTokenizer:
    def apply_chat_template(self, messages, **kwargs):  # noqa: ARG002
        return " ".join(m["content"] for m in messages)


def _patched_generate(script: dict[str, str]):
    """Return (fake _generate, calls) dispatching on a marker in the system prompt."""
    calls: list[str] = []

    def fake(model, tok, messages, device, max_new_tokens, temperature=None, top_p=None):  # noqa: ARG001
        system = messages[0]["content"]
        for marker, out in script.items():
            if marker in system:
                calls.append(marker)
                return out
        raise AssertionError(f"unexpected prompt: {system[:120]!r}")

    return fake, calls


def test_fix_violations() -> None:
    print("_fix_violations:")
    src, bad, good = "The lighthouse had 42 lamps", "Фонарь имел 24 лампы", "Маяк имел 42 лампы"
    g = {"lighthouse": "маяк"}
    check("precondition: bad candidate violates",
          _translation_violations(src, bad, g) != [])
    fake, _ = _patched_generate({"exact errors": good})
    real = tmod._generate
    tmod._generate = fake
    try:
        out, fixed = _fix_violations(None, _StubTokenizer(), src, bad, "English", "Russian",
                                     "cpu", False, glossary=g)
    finally:
        tmod._generate = real
    check("violation-clearing candidate is kept", fixed and out == good, f"{out!r} {fixed}")
    fake, _ = _patched_generate({"exact errors": bad})
    tmod._generate = fake
    try:
        out, fixed = _fix_violations(None, _StubTokenizer(), src, bad, "English", "Russian",
                                     "cpu", False, glossary=g)
    finally:
        tmod._generate = real
    check("non-improving candidate keeps the original", not fixed and out == bad, f"{out!r} {fixed}")


def test_safe_condense() -> None:
    print("_safe_condense:")
    real = tmod._maybe_condense
    tmod._maybe_condense = lambda *a, **k: ("Маяк имел лампы", True)  # drops the number
    try:
        out, cnd = _safe_condense(None, _StubTokenizer(), "The lighthouse had 42 lamps",
                                  "Маяк имел 42 лампы", 100.0, "English", "Russian", "",
                                  "cpu", False, 0, 1, {"lighthouse": "маяк"})
    finally:
        tmod._maybe_condense = real
    check("condensation dropping a number is reverted", not cnd and out == "Маяк имел 42 лампы",
          f"{out!r} {cnd}")


def test_review_prompt_names_violations() -> None:
    print("_review_messages:")
    msgs = _review_messages("42 lamps", "24 лампы", {"lighthouse": "маяк"}, "English",
                            "Russian", pinned_violations=["number '42' from the source is missing"])
    check("violations listed in review prompt",
          "number '42' from the source is missing" in msgs[0]["content"])


def _step_translate_script(review_out: str, fix_out: str | None = None):
    def fake(model, tok, messages, device, max_new_tokens, temperature=None, top_p=None):  # noqa: ARG001
        system, user = messages[0]["content"], messages[1]["content"]
        if "dubbing translation reviewer" in system:
            return review_out
        if "exact errors" in system:
            return fix_out if fix_out is not None else review_out
        if "Translate this transcript" in user:
            return "Фонарь имел 24 лампы"  # draft: wrong term + wrong number
        raise AssertionError(f"unexpected prompt: {system[:100]!r} / {user[:60]!r}")
    return fake


def _run_step_translate(review_out: str, fix_out: str | None = None):
    saved = {name: getattr(tmod, name) for name in
             ("_generate", "build_context_brief", "build_glossary", "_embedding_similarity",
              "check_terminology", "_embed_state")}
    tmod._generate = _step_translate_script(review_out, fix_out)
    tmod.build_context_brief = lambda *a, **k: ""
    tmod.build_glossary = lambda *a, **k: ({"lighthouse": "маяк"}, [])
    tmod._embedding_similarity = lambda *a, **k: 0.95  # would fast-path without the guard
    tmod.check_terminology = lambda *a, **k: []
    tmod._embed_state.update(model=None, tokenizer=None, device=None, failed=False)
    try:
        return step_translate(None, _StubTokenizer(), ["The lighthouse had 42 lamps"],
                              "cpu", False, source_lang="English", target_lang="Russian",
                              mode="per_chunk")
    finally:
        for name, value in saved.items():
            setattr(tmod, name, value)


def test_step_translate_guards() -> None:
    print("step_translate guard wiring:")
    out, _, info = _run_step_translate("Маяк имел 42 лампы")
    check("violation blocks fast path, review fixes it",
          out == ["Маяк имел 42 лампы"], repr(out))
    check("no fix pass needed when review fixes it", info["violation_fixed_indices"] == [],
          repr(info))
    out, _, info = _run_step_translate("Фонарь имел 24 лампы", fix_out="Маяк имел 42 лампы")
    check("surviving violation gets one targeted fix",
          out == ["Маяк имел 42 лампы"] and info["violation_fixed_indices"] == [0],
          f"{out!r} {info!r}")


def main() -> int:
    test_numbers()
    test_glossary()
    test_fix_violations()
    test_safe_condense()
    test_review_prompt_names_violations()
    test_step_translate_guards()
    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {', '.join(FAILURES)}")
        return 1
    print("All unit tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

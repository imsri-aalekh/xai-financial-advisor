"""
LLM extraction of client details from free text, with a regex safety net
=========================================================================

`text_parser.extract_fields_from_text` is a hand-written regex reader. It is
fast and deterministic, which is exactly what the live checklist needs, but it
only understands the phrasings someone thought to write down. Paraphrase
("I bring home a little over six figures"), a currency other than dollars, or
an unusual sentence order all read as nothing.

This module puts a language model in front of it and keeps the regex behind it:

    values, source = extract(text)     # source: "llm" | "regex" | "llm+regex"

Four rules govern everything here.

1. **The regex always runs.** It is cheap, it cannot fail, and its result is
   both the fallback and the gap-filler. If the model is missing, slow, broken
   or babbling, `extract()` returns exactly what the app returned before this
   module existed. No LLM installed must remain a supported configuration.

2. **Nothing the model says is trusted.** Every value goes through the same
   coercion the manual form uses (`session._coerce`) plus a range check, and
   anything that does not survive is dropped rather than clamped. A clamped
   hallucination is worse than a missing field: the checklist shows the client
   what was picked up, so an omission is visible and correctable, while a
   confident wrong number is not. Unknown keys are dropped too.

3. **Bounded time, always.** The call runs on a daemon thread and is joined
   with a timeout. `session.py` explains at length why an unbounded wait in the
   request path is unacceptable (that is the `streamlit-local-storage` note) —
   the same reasoning applies to a model that has decided to think for a
   minute. A slow model degrades to regex; it never holds the page.

4. **Never on the keystroke path.** `extract()` is for the explicit commit
   only. The live checklist in `views/details.py` stays regex-only.
"""

from __future__ import annotations

import json
import os
import re
import threading
from typing import Any, Callable

from src.app import session
from src.app.text_parser import extract_fields_from_text

__all__ = ["extract", "available", "build_prompt", "reset_availability"]


# How long the whole model call may take before we give up on it and use the
# regex result. Override per call, or globally with LLM_EXTRACT_TIMEOUT.
DEFAULT_TIMEOUT = float(os.getenv("LLM_EXTRACT_TIMEOUT", "25") or 25)

# The probe in `available()` is a liveness check, not a generation call, so it
# gets a much shorter leash.
_PROBE_TIMEOUT = 1.5

# Fields the model is asked for. `literacy_level` is excluded deliberately: it
# is how the client wants the explanation written, not a fact about them, and
# the model has no business inferring it.
_FIELDS = session.TRACKED


# ── The prompt ────────────────────────────────────────────────────────────────
def _field_spec(field: dict[str, Any]) -> str:
    """One line of the schema description, derived from the field itself.

    Built from `session.FIELDS` rather than written out by hand so the prompt
    cannot drift away from the schema when a field is added or its range moves.
    """
    kind = field["kind"]
    key = field["key"]

    if kind == "bool":
        shape = "true or false"
    elif kind == "select":
        shape = "exactly one of: " + ", ".join(field.get("options", []))
    elif kind == "money":
        shape = f"whole number, no currency symbol or commas, {field['min']}-{field['max']}"
    elif kind == "float":
        shape = f"number, {field['min']}-{field['max']}"
    elif kind in ("int", "slider"):
        shape = f"whole number, {field['min']}-{field['max']}"
    else:
        shape = "short string"

    note = ""
    if kind == "money":
        note = " (annual)" if key == "income" else (
            " (per month)" if key.startswith("monthly_") else ""
        )
    elif field.get("suffix") == "%":
        note = " (a percentage, e.g. 4 for 4%)"
    return f'- "{key}" ({shape}){note}: {field["label"]}'


def build_prompt(text: str) -> tuple[str, str]:
    """(system, user) messages for the extraction call.

    The two rules called out at the bottom are the ones the regex reader gets
    wrong often enough to be worth spending prompt on. Both are covered by
    tests in `tests/test_intake.py`.
    """
    schema = "\n".join(_field_spec(f) for f in _FIELDS)

    system = (
        "You extract structured data from a person's description of their "
        "finances. You return JSON and nothing else.\n\n"
        "FIELDS (omit any field the person does not clearly state):\n"
        f"{schema}\n\n"
        "RULES\n"
        "1. Return a single JSON object. No prose, no explanation, no markdown "
        "code fences.\n"
        "2. Include a field ONLY when the text clearly states it. Do not guess, "
        "infer, estimate or fill in a typical value. An omitted field is "
        "correct; an invented one is not.\n"
        "3. Numbers must be plain digits: no currency symbols, no thousands "
        "separators, no 'k' or 'm' suffixes. Write 120000, not '$120k'. "
        "Convert any currency (£, €, ₹, ¥) to its plain number and keep the "
        "magnitude the person stated.\n"
        "4. risk_tolerance_score uses this scale: 15 very conservative, "
        "30 conservative, 50 moderate, 75 aggressive, 90 very aggressive. "
        "\"very aggressive\" is 90, plain \"aggressive\" is 75. The "
        "intensifier changes the answer. The same holds at the other end: "
        "\"very conservative\" is 15, plain \"conservative\" is 30.\n"
        "5. Attach every amount to the right field. A number next to a count "
        "of people is not money. \"I have 2 kids and $3,000 of debt\" is "
        '{"dependents": 2, "debt_total": 3000}. There is no savings figure '
        "in that sentence, so current_savings must be absent. Likewise "
        "income is annual pay, current_savings is the balance already held, "
        "monthly_contribution is what goes in each month, and "
        "monthly_expenses is what goes out each month. Never carry one "
        "figure into more than one of them.\n"
        "6. income is ALWAYS an annual figure. If the person gives pay per month, per week or per hour, convert it to a year before answering: \"I take home about ten thousand a month\" is {\"income\": 120000}, not 10000. By contrast monthly_contribution and monthly_expenses are always monthly. If those are given per year, divide by 12.\n"
        "7. Numbers written as words must be converted to digits: \"a quarter million\" is 250000, \"ten thousand\" is 10000, \"one point five million\" is 1500000.\n"
        "8. name is the person's own name only, never a job title or a place.\n"
    )

    user = (
        "Extract the fields from this description. JSON only.\n\n"
        f"---\n{text.strip()}\n---"
    )
    return system, user


# ── Defensive JSON parsing ────────────────────────────────────────────────────
_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")


def _parse_json(raw: str) -> dict[str, Any] | None:
    """Pull an object out of whatever the model actually emitted.

    Small models wrap JSON in fences, prefix it with "Here is the JSON:", and
    leave trailing commas. None of that is worth failing over; genuinely
    unparseable output returns None and the caller falls back.
    """
    if not raw or not isinstance(raw, str):
        return None

    fenced = _FENCE.search(raw)
    if fenced:
        raw = fenced.group(1)

    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end <= start:
        return None
    blob = raw[start : end + 1]

    for candidate in (blob, _TRAILING_COMMA.sub(r"\1", blob)):
        try:
            parsed = json.loads(candidate)
        except (ValueError, TypeError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


# ── Validation ────────────────────────────────────────────────────────────────
_CURRENCY = re.compile(r"[^\d.\-]")
_TRUE = {"true", "yes", "y", "1", "t"}
_FALSE = {"false", "no", "n", "0", "f", "none", "null"}


def _numeric(raw: Any) -> float:
    """A number from a model that may have sent '$120,000' or '120000'."""
    if isinstance(raw, bool):
        raise ValueError("bool is not a number")
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        cleaned = _CURRENCY.sub("", raw.strip())
        if cleaned not in ("", "-", ".", "-."):
            return float(cleaned)
    raise ValueError(f"not numeric: {raw!r}")


# Words that must appear in the description before a field is believed.
#
# Measured failure: asked about a client who mentioned only age, retirement age,
# pay and savings, llama3 returned the *whole* schema filled with defaults —
# `risk_tolerance_score: 0`, `monthly_contribution: 0`, `has_401k: false`. Those
# are inventions, and `risk 0` would silently make a client maximally
# conservative. Prompting alone did not stop it, so the values are gated on
# evidence in the source text as well.
_EVIDENCE: dict[str, tuple[str, ...]] = {
    "name": (),  # handled separately — the name itself must appear
    "age": ("age", "old", "i'm", "i am", "im ", "yo", "year"),
    "gender": ("man", "woman", "male", "female", "non-binary", "he ", "she ", "gender"),
    "income": ("income", "salary", "earn", "pay", "wage", "take-home", "take home",
               "bring home", "bringing home", "brings home", "six figure",
               "making", "make", "paid", "ctc", "compensation", "package",
               "gross", "net ", "per annum", "a year", "annually"),
    "monthly_expenses": ("spend", "expense", "outgoing", "bills", "cost", "budget"),
    "current_savings": ("saved", "saving", "nest egg", "portfolio", "invested",
                        "investments", "balance", "have", "got", "hold", "corpus",
                        "put by", "set by", "stashed", "pot"),
    "monthly_contribution": ("contribut", "put away", "putting away", "set aside",
                             "save", "saving", "invest", "deposit", "sip", "top up"),
    "retirement_age": ("retire", "retirement", "stop working", "finish work",
                       "give up work"),
    "risk_tolerance_score": ("risk", "aggressive", "conservative", "cautious",
                             "safe", "moderate", "balanced", "growth", "volatil"),
    "investment_experience_years": ("experience", "investing", "invested",
                                    "new to", "beginner", "novice", "years of"),
    "filing_status": ("married", "single", "spouse", "wife", "husband", "partner",
                      "divorced", "widow", "unmarried"),
    "has_401k": ("401",),
    "has_ira": ("ira", "roth"),
    "employer_match_pct": ("match", "employer"),
    "debt_total": ("debt", "loan", "owe", "mortgage", "credit", "emi"),
    "dependents": ("kid", "child", "children", "dependent", "son", "daughter",
                   "family"),
    "literacy_level": ("explain", "jargon", "beginner", "expert", "simple"),
}


# An explicit "none" has to be said out loud before a zero is believed.
_ZERO_MARKERS = ("no ", "none", "zero", "nothing", "not have", "don't have",
                 "dont have", "haven't", "havent", " 0", "nil")


def is_invented_zero(key: str, value: Any, text: str) -> bool:
    """True when a zero looks like a filled-in blank rather than a statement.

    Measured: asked about someone who never mentioned contributions, llama3
    answered `monthly_contribution: 0`. Zero is a meaningful answer only if the
    person actually said so ("I contribute nothing"), and every numeric field
    already defaults sensibly, so a silent zero costs nothing to drop.
    """
    field = session.BY_KEY.get(key)
    if field is None or field["kind"] not in ("money", "int", "slider", "float"):
        return False
    try:
        if float(value) != 0:
            return False
    except (TypeError, ValueError):
        return False
    return not any(marker in text.lower() for marker in _ZERO_MARKERS)


def has_evidence(key: str, text: str) -> bool:
    """True when the description actually mentions this field's subject.

    A guard against the model completing the schema from its own priors rather
    than from what the person wrote. An omitted field is correct; an invented
    one is a false statement about a client's finances.
    """
    lowered = text.lower()
    if key == "name":
        return True  # checked against the text itself in `validate`
    keywords = _EVIDENCE.get(key)
    if not keywords:
        return True
    return any(word in lowered for word in keywords)


def validate(raw_values: dict[str, Any], text: str = "") -> dict[str, Any]:
    """Keep only the values that are real fields, the right type and in range.

    Two deliberate departures from `session.apply_values`, which clamps:

    * **Out of range is rejected, not clamped.** `apply_values` clamps because
      its input is the client's own form. Here the input is a model, and an age
      of 150 is not a client who is slightly too old — it is evidence the model
      read the wrong number. Dropping it lets the regex result fill the gap.
    * **Booleans from strings are decoded, not truthiness-tested.**
      `bool("false")` is True, which would turn "no 401k" into has_401k=True.
    """
    clean: dict[str, Any] = {}
    if not isinstance(raw_values, dict):
        return clean

    for key, raw in raw_values.items():
        field = session.BY_KEY.get(key)
        if field is None:
            continue  # hallucinated field name
        if raw is None or isinstance(raw, (dict, list)):
            continue
        if text and not has_evidence(key, text):
            continue  # the description never mentions this — the model filled it in
        if text and is_invented_zero(key, raw, text):
            continue  # a zero nobody actually stated
        kind = field["kind"]

        try:
            if kind == "bool":
                if isinstance(raw, bool):
                    value = raw
                else:
                    token = str(raw).strip().lower()
                    if token in _TRUE:
                        value = True
                    elif token in _FALSE:
                        value = False
                    else:
                        continue
            elif kind in ("int", "slider", "money", "float"):
                number = _numeric(raw)
                # Reject rather than clamp — see the docstring.
                if "min" in field and number < field["min"]:
                    continue
                if "max" in field and number > field["max"]:
                    continue
                value = number
            else:
                value = str(raw).strip()
                # A free-text field with no schema maximum still needs a bound:
                # the only text field is `name`, and a model that answers a
                # name question with a paragraph has not answered it.
                if not value or len(value) > 60:
                    continue
                # A name must actually appear in the description. Models are
                # happy to supply a plausible one when none was given.
                if key == "name" and text and value.lower() not in text.lower():
                    continue
        except (TypeError, ValueError):
            continue

        # Final gate: the exact coercion the manual form uses, so an LLM value
        # and a typed value are indistinguishable by the time they land.
        try:
            clean[key] = session._coerce(field, value)
        except ValueError:
            continue

    return clean


# ── Provider selection ────────────────────────────────────────────────────────
# Same order as `src/xai/educator.py`: Ollama (local, free) → OpenAI (paid) →
# nothing. Every import is lazy so a missing package cannot break the import of
# this module, and therefore cannot break the page.
def _ollama_complete(system: str, user: str, timeout: float) -> str:
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_ollama import ChatOllama

    from src.config import OLLAMA_BASE_URL, OLLAMA_MODEL

    llm = ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.0,          # extraction, not writing
        num_predict=400,
        format="json",            # Ollama's own JSON mode, when the model has it
        client_kwargs={"timeout": timeout},
    )
    response = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    return str(getattr(response, "content", "") or "")


def _openai_complete(system: str, user: str, timeout: float) -> str:
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model=os.getenv("LLM_EXTRACT_MODEL", "gpt-4o-mini"),
        temperature=0.0,
        max_tokens=400,
        timeout=timeout,
        response_format={"type": "json_object"},
    )
    response = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    return str(getattr(response, "content", "") or "")


def _providers() -> list[Callable[[str, str, float], str]]:
    """The completion functions to try, in order, for the configured provider."""
    from src.config import EDUCATOR_LLM_PROVIDER

    provider = (EDUCATOR_LLM_PROVIDER or "").strip().lower()
    chain: list[Callable[[str, str, float], str]] = []
    if provider in ("ollama", "auto", ""):
        chain.append(_ollama_complete)
    if provider in ("openai", "auto"):
        if len(os.getenv("OPENAI_API_KEY", "")) > 10:
            chain.append(_openai_complete)
    return chain


def _complete(system: str, user: str, timeout: float) -> str | None:
    """First provider that answers, or None. Never raises."""
    try:
        chain = _providers()
    except Exception:
        return None
    for call in chain:
        try:
            text = call(system, user, timeout)
        except Exception:
            continue  # missing package, connection refused, model not pulled…
        if text and text.strip():
            return text
    return None


# ── Bounded execution ─────────────────────────────────────────────────────────
def _with_timeout(fn: Callable[[], Any], timeout: float) -> Any | None:
    """Run `fn` on a daemon thread; return None if it has not finished in time.

    A daemon thread rather than `ThreadPoolExecutor`: the executor joins its
    workers at interpreter exit, so a stuck HTTP call would hang the process on
    shutdown — the exact failure mode `session.py` refuses to accept. A daemon
    thread that overruns is simply abandoned.
    """
    box: dict[str, Any] = {}

    def runner() -> None:
        try:
            box["value"] = fn()
        except Exception:
            box["value"] = None

    thread = threading.Thread(target=runner, name="llm-extract", daemon=True)
    thread.start()
    thread.join(max(0.1, float(timeout)))
    if thread.is_alive():
        return None  # overran; the regex result is already in hand
    return box.get("value")


# ── Availability ──────────────────────────────────────────────────────────────
# Cached for the life of the process. `available()` may be called during a
# render, and a render happens on every keystroke, so it must not put a socket
# connection on that path more than once.
_available_cache: bool | None = None
_available_lock = threading.Lock()


def reset_availability() -> None:
    """Forget the cached probe result. For tests and for a manual retry."""
    global _available_cache
    with _available_lock:
        _available_cache = None


def _probe() -> bool:
    try:
        from src.config import EDUCATOR_LLM_PROVIDER
    except Exception:
        return False

    provider = (EDUCATOR_LLM_PROVIDER or "").strip().lower()

    if provider in ("openai", "auto") and len(os.getenv("OPENAI_API_KEY", "")) > 10:
        return True

    if provider in ("ollama", "auto", ""):
        try:
            import urllib.request

            from src.config import OLLAMA_BASE_URL

            url = f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags"
            with urllib.request.urlopen(url, timeout=_PROBE_TIMEOUT) as response:
                return 200 <= getattr(response, "status", 200) < 300
        except Exception:
            return False
    return False


def available() -> bool:
    """Whether an LLM backend looks reachable. Probes once per process.

    Only a hint for the UI. `extract()` does not consult it — the call has its
    own timeout and its own fallback, and a backend that was up a minute ago
    can be down now.
    """
    global _available_cache
    with _available_lock:
        if _available_cache is None:
            try:
                _available_cache = bool(_with_timeout(_probe, _PROBE_TIMEOUT + 0.5))
            except Exception:
                _available_cache = False
        return _available_cache


# ── The entry point ───────────────────────────────────────────────────────────
def extract(text: str, timeout: float | None = None) -> tuple[dict[str, Any], str]:
    """Read client fields out of free text.

    Returns `({profile_key: value}, source)` where source is one of:

    * `"regex"`     — the model gave nothing usable (or is not installed)
    * `"llm"`       — every returned field came from the model
    * `"llm+regex"`: the model's fields, with regex filling what it missed

    Never raises. The worst case is the regex result, which is what the app
    used before this module existed.
    """
    if not text or not text.strip():
        return {}, "regex"

    # Always available, always cheap, and the answer if anything below fails.
    regex_values = extract_fields_from_text(text)

    system, user = build_prompt(text)
    limit = DEFAULT_TIMEOUT if timeout is None else float(timeout)
    raw = _with_timeout(lambda: _complete(system, user, limit), limit)

    llm_values = validate(_parse_json(raw) or {}, text) if raw else {}
    if not llm_values:
        return regex_values, "regex"

    # Prefer the model where it spoke, the regex where it did not. Neither
    # reader is reliably better field by field, but "has a value" beats
    # "silent", so the union is more complete than either alone.
    merged = dict(llm_values)
    filled = 0
    for key, value in regex_values.items():
        if key not in merged:
            merged[key] = value
            filled += 1

    return merged, "llm+regex" if filled else "llm"


# Human-readable labels for the three sources, so the UI says the same thing
# everywhere and says it honestly.
SOURCE_LABELS = {
    "llm": "Read by the language model",
    "llm+regex": "Read by the language model, with pattern rules filling the gaps",
    "regex": "Read by pattern rules",
}


def source_label(source: str) -> str:
    return SOURCE_LABELS.get(source, SOURCE_LABELS["regex"])

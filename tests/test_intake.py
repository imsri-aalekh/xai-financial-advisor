"""
Tests for free-text intake and the input schema
================================================
Regression tests for bugs found during the UI rewrite. Each test names the
specific defect it guards so the reason for the assertion survives.
"""

import json
import time

import pytest

from src.app import llm_extractor
from src.app.session import FIELDS, TRACKED, _coerce, format_value
from src.app.text_parser import extract_fields_from_text, validate_financial_input


# ── Parser regressions ────────────────────────────────────────────────────────
def test_very_aggressive_outranks_aggressive():
    """"aggressive" was tested before "very aggressive", so 90 was unreachable."""
    assert extract_fields_from_text("I am very aggressive")["risk_tolerance_score"] == 90
    assert extract_fields_from_text("I am aggressive")["risk_tolerance_score"] == 75


def test_bare_growth_does_not_imply_high_risk():
    """"growth" alone forced a 75, but "I want steady growth" is not aggressive."""
    assert "risk_tolerance_score" not in extract_fields_from_text("I want steady growth")


def test_kids_and_debt_are_not_savings():
    """`have` anchored the savings pattern, so "2 kids" parsed as $2,000 saved."""
    result = extract_fields_from_text("I have 2 kids and $3,000 of debt")
    assert "current_savings" not in result
    assert result["debt_total"] == 3000
    assert result["dependents"] == 2


def test_literal_amounts_are_not_multiplied():
    """Any value under 1,000 was multiplied by 1,000, so $500 became $500,000."""
    assert extract_fields_from_text("I spend $500 a month on expenses")["monthly_expenses"] == 500


def test_k_suffix_is_honoured():
    assert extract_fields_from_text("I earn $120k")["income"] == 120000
    assert extract_fields_from_text("savings of 250k")["current_savings"] == 250000


def test_contribution_is_not_read_as_expenses():
    """The expenses pattern had an optional noun, so any "$X a month" matched."""
    result = extract_fields_from_text("I put away $2,000 a month")
    assert result["monthly_contribution"] == 2000
    assert "monthly_expenses" not in result


def test_expenses_still_parse_with_filler_words():
    """A single optional connective could not span "are about"."""
    assert extract_fields_from_text("My expenses are about $3,200")["monthly_expenses"] == 3200


def test_ira_requires_a_word_boundary():
    """A substring test for "ira" also matched "spiral" and "admiral"."""
    assert "has_ira" not in extract_fields_from_text("I have a spiral notebook")
    assert extract_fields_from_text("I have a Roth IRA")["has_ira"] is True


def test_full_description_populates_the_expected_fields():
    text = (
        "I'm 34, earn about $120k a year and spend around $3,500 a month. "
        "I have $85,000 saved and put away $2,000 a month. I want to retire at 60 "
        "and I'm fairly aggressive. Married with 2 kids, a 401(k) and a Roth IRA, "
        "$15,000 of debt, investing for 6 years."
    )
    result = extract_fields_from_text(text)
    expected = {
        "age": 34,
        "income": 120000,
        "monthly_expenses": 3500,
        "current_savings": 85000,
        "monthly_contribution": 2000,
        "retirement_age": 60,
        "risk_tolerance_score": 75,
        "filing_status": "married",
        "dependents": 2,
        "has_401k": True,
        "has_ira": True,
        "debt_total": 15000,
        "investment_experience_years": 6,
    }
    for key, value in expected.items():
        assert result.get(key) == value, f"{key}: expected {value}, got {result.get(key)!r}"


def test_irrelevant_text_is_rejected():
    is_valid, message = validate_financial_input("my favourite colour is blue and I like cats")
    assert is_valid is False
    assert message


# ── Schema ────────────────────────────────────────────────────────────────────
def test_every_parser_field_exists_in_the_schema():
    """A parsed field with no schema entry would be silently dropped on apply."""
    text = (
        "I'm 34, a man, earn $120k, spend $3,500 a month, have $85,000 saved, "
        "put away $2,000 a month, retire at 60, aggressive, married, 2 kids, "
        "401(k), Roth IRA, $15,000 debt, investing 6 years"
    )
    schema_keys = {field["key"] for field in FIELDS}
    unknown = set(extract_fields_from_text(text)) - schema_keys
    assert not unknown, f"parser produces fields absent from the schema: {unknown}"


def test_checklist_tracks_client_data_only():
    keys = {field["key"] for field in TRACKED}
    assert "name" in keys, "name is a real field, not an optional extra"
    assert "literacy_level" not in keys, "literacy is a display preference, not client data"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("My name is Aalekh, I'm 34", "Aalekh"),
        ("I am called Ravi Kumar, age 50", "Ravi Kumar"),
        ("Hi, I'm Priya. I am 41", "Priya"),
    ],
)
def test_name_is_extracted(text, expected):
    assert extract_fields_from_text(text).get("name") == expected


@pytest.mark.parametrize("text", ["I'm 34 and earn $120k", "i'm 29, aggressive"])
def test_age_is_never_mistaken_for_a_name(text):
    assert "name" not in extract_fields_from_text(text)


@pytest.mark.parametrize(
    "key, raw, expected",
    [
        ("age", "42", 42),          # strings from the parser must coerce
        ("age", 12, 18),            # clamp to the field minimum
        ("age", 200, 85),           # clamp to the field maximum
        ("income", 95000.7, 95001),  # round to whole dollars
        ("employer_match_pct", 3, 3.0),
        ("has_401k", 1, True),
        ("filing_status", "MARRIED", "married"),  # case-insensitive option match
    ],
)
def test_coercion_and_clamping(key, raw, expected):
    field = next(f for f in FIELDS if f["key"] == key)
    assert _coerce(field, raw) == expected


def test_coercion_rejects_unmappable_values():
    field = next(f for f in FIELDS if f["key"] == "filing_status")
    with pytest.raises(ValueError):
        _coerce(field, "civil partnership")


@pytest.mark.parametrize(
    "key, value, expected",
    [
        ("current_savings", 85000, "$85,000"),
        ("employer_match_pct", 4.0, "4.0%"),
        ("has_ira", False, "No"),
        ("risk_tolerance_score", 75, "75/100"),
        ("age", None, "n/a"),
    ],
)
def test_display_formatting(key, value, expected):
    field = next(f for f in FIELDS if f["key"] == key)
    assert format_value(field, value) == expected


# ── LLM extraction ────────────────────────────────────────────────────────────
# Every test here mocks the model. Nothing in this file may require Ollama, an
# API key, or a network: the app is required to work without any of them, and
# the tests have to prove that rather than depend on it.

SAMPLE = "I'm 34, earn $120k a year and want to retire at 60. Very aggressive."


@pytest.fixture
def no_llm(monkeypatch):
    """No backend at all: the state a machine without Ollama is in."""
    monkeypatch.setattr(llm_extractor, "_complete", lambda *a, **k: None)


def _responds(monkeypatch, payload):
    """Make the model return `payload` verbatim (a str) or as JSON (a dict)."""
    text = payload if isinstance(payload, str) else json.dumps(payload)
    monkeypatch.setattr(llm_extractor, "_complete", lambda *a, **k: text)


def test_falls_back_to_regex_when_no_llm(no_llm):
    values, source = llm_extractor.extract(SAMPLE)
    assert source == "regex"
    assert values == extract_fields_from_text(SAMPLE)
    assert values["risk_tolerance_score"] == 90


def test_a_raising_llm_never_reaches_the_caller(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("connection refused")

    monkeypatch.setattr(llm_extractor, "_ollama_complete", boom)
    monkeypatch.setattr(llm_extractor, "_providers", lambda: [boom])
    values, source = llm_extractor.extract(SAMPLE)
    assert source == "regex"
    assert values == extract_fields_from_text(SAMPLE)


def test_a_slow_llm_degrades_instead_of_hanging(monkeypatch):
    def slow(*a, **k):
        time.sleep(5)
        return '{"age": 34}'

    monkeypatch.setattr(llm_extractor, "_complete", slow)
    started = time.monotonic()
    values, source = llm_extractor.extract(SAMPLE, timeout=0.2)
    elapsed = time.monotonic() - started
    assert source == "regex"
    assert values == extract_fields_from_text(SAMPLE)
    assert elapsed < 2, f"the timeout did not bound the call ({elapsed:.1f}s)"


def test_empty_text_asks_no_model(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the model must not be called for empty input")

    monkeypatch.setattr(llm_extractor, "_complete", boom)
    assert llm_extractor.extract("   ") == ({}, "regex")


# ── Validation of model output ────────────────────────────────────────────────
def test_out_of_range_values_are_dropped_not_clamped():
    """A 150-year-old is a mis-read, not an old client. Clamping to 85 would
    hide that; dropping it lets the regex answer stand."""
    clean = llm_extractor.validate(
        {"age": 150, "retirement_age": 12, "income": -5000, "dependents": 99}
    )
    assert clean == {}


def test_in_range_values_survive_validation():
    clean = llm_extractor.validate({"age": 34, "income": 120000, "retirement_age": 60})
    assert clean == {"age": 34, "income": 120000, "retirement_age": 60}


def test_wrong_types_are_dropped_or_coerced():
    clean = llm_extractor.validate(
        {
            "age": "thirty-four",        # not a number at all → dropped
            "income": "$120,000",        # a number wearing a currency symbol → kept
            "current_savings": None,     # explicit null → dropped
            "dependents": {"count": 2},  # nested object → dropped
            "monthly_contribution": [500],
        }
    )
    assert clean == {"income": 120000}


def test_free_text_is_bounded():
    """`name` has no schema maximum, so the module supplies one."""
    assert llm_extractor.validate({"name": "Ada Lovelace"}) == {"name": "Ada Lovelace"}
    assert llm_extractor.validate({"name": "  "}) == {}
    assert llm_extractor.validate({"name": "Ada " * 40}) == {}


def test_hallucinated_fields_are_dropped():
    clean = llm_extractor.validate({"crypto_holdings": 50000, "age": 40})
    assert clean == {"age": 40}, "a field outside the schema must never pass"


def test_boolean_strings_are_decoded_not_truthiness_tested():
    """bool("false") is True: that would turn "no 401(k)" into has_401k=True."""
    assert llm_extractor.validate({"has_401k": "false"}) == {"has_401k": False}
    assert llm_extractor.validate({"has_ira": "yes"}) == {"has_ira": True}
    assert llm_extractor.validate({"has_401k": "maybe"}) == {}


def test_select_options_are_enforced():
    assert llm_extractor.validate({"filing_status": "MARRIED"}) == {"filing_status": "married"}
    assert llm_extractor.validate({"filing_status": "civil partnership"}) == {}


# ── Malformed JSON ────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    "raw",
    [
        '{"age": 34}',
        '```json\n{"age": 34}\n```',
        'Here is the JSON you asked for:\n{"age": 34}\nHope that helps.',
        '{"age": 34,}',                       # trailing comma
        '{\n  "age": 34,\n  "name": "Ada",\n}',
    ],
)
def test_defensive_json_parsing(raw):
    parsed = llm_extractor._parse_json(raw)
    assert parsed is not None and parsed.get("age") == 34


@pytest.mark.parametrize("raw", ["", "no json here", "{ definitely not json", None, "[1, 2]"])
def test_unparseable_output_returns_none(raw):
    assert llm_extractor._parse_json(raw) is None


def test_garbage_from_the_model_falls_back_to_regex(monkeypatch):
    _responds(monkeypatch, "I'm sorry, I can't help with that.")
    values, source = llm_extractor.extract(SAMPLE)
    assert source == "regex"
    assert values == extract_fields_from_text(SAMPLE)


def test_fenced_json_is_still_used(monkeypatch):
    _responds(monkeypatch, '```json\n{"age": 41, "income": 90000,}\n```')
    values, source = llm_extractor.extract("I am 41 and earn ninety thousand")
    assert values["age"] == 41
    assert values["income"] == 90000
    assert source in ("llm", "llm+regex")


def test_all_llm_fields_invalid_falls_back_to_regex(monkeypatch):
    _responds(monkeypatch, {"age": 900, "unicorn": True})
    values, source = llm_extractor.extract(SAMPLE)
    assert source == "regex"
    assert values == extract_fields_from_text(SAMPLE)


# ── Merge ─────────────────────────────────────────────────────────────────────
def test_regex_fills_the_gaps_the_llm_left(monkeypatch):
    """The model reads the paraphrase; the regex still contributes what it saw."""
    _responds(monkeypatch, {"age": 34, "risk_tolerance_score": 90})
    values, source = llm_extractor.extract(SAMPLE)
    assert source == "llm+regex"
    assert values["age"] == 34
    assert values["risk_tolerance_score"] == 90
    assert values["income"] == 120000, "regex-only field must survive the merge"
    assert values["retirement_age"] == 60


def test_llm_wins_where_both_read_the_same_field(monkeypatch):
    _responds(monkeypatch, {"income": 999000})
    values, _ = llm_extractor.extract(SAMPLE)
    assert values["income"] == 999000, "the model's value takes precedence"


def test_source_is_plain_llm_when_regex_adds_nothing(monkeypatch):
    text = "I bring home a little over six figures each year."
    assert extract_fields_from_text(text) == {}, "fixture assumes the regex sees nothing"
    _responds(monkeypatch, {"income": 105000})
    values, source = llm_extractor.extract(text)
    assert (values, source) == ({"income": 105000}, "llm")


def test_every_source_has_an_honest_label():
    for source in ("llm", "regex", "llm+regex"):
        assert llm_extractor.source_label(source)
    assert "pattern rules" in llm_extractor.source_label("regex")
    assert "language model" in llm_extractor.source_label("llm")


# ── Prompt ────────────────────────────────────────────────────────────────────
def test_prompt_is_generated_from_the_schema():
    system, user = llm_extractor.build_prompt("hello")
    for field in TRACKED:
        assert f'"{field["key"]}"' in system, f"{field['key']} missing from the prompt"
    assert "18-85" in system, "the age range must come from the schema"
    assert "single, married" in system
    assert "hello" in user


def test_prompt_states_the_two_rules_the_regex_gets_wrong():
    system, _ = llm_extractor.build_prompt("x")
    assert "very aggressive" in system and "90" in system
    assert "75" in system
    assert "dependents" in system and "3000" in system
    assert "Do not guess" in system


# ── Availability ──────────────────────────────────────────────────────────────
def test_available_probes_once_per_process(monkeypatch):
    calls = []

    def probe():
        calls.append(1)
        return True

    monkeypatch.setattr(llm_extractor, "_probe", probe)
    llm_extractor.reset_availability()
    try:
        assert llm_extractor.available() is True
        assert llm_extractor.available() is True
        assert len(calls) == 1, "the probe must be cached, not run on every render"
    finally:
        llm_extractor.reset_availability()


def test_available_is_false_when_the_probe_fails(monkeypatch):
    monkeypatch.setattr(llm_extractor, "_probe", lambda: (_ for _ in ()).throw(OSError()))
    llm_extractor.reset_availability()
    try:
        assert llm_extractor.available() is False
    finally:
        llm_extractor.reset_availability()


def test_template_provider_means_no_llm_calls(monkeypatch):
    monkeypatch.setattr("src.config.EDUCATOR_LLM_PROVIDER", "template")
    assert llm_extractor._providers() == []
    values, source = llm_extractor.extract(SAMPLE)
    assert source == "regex"

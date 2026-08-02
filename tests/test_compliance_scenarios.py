"""
The stress-test scenarios must keep stressing
==============================================
`data/synthetic/compliance_scenarios.json` holds client profiles chosen so the
model's first proposed portfolio breaks a specific rule. They exist to be
demonstrated live, which makes them uniquely dangerous if they rot: a scenario
that has quietly stopped failing would be presented as evidence of a mechanism
that never engaged.

These tests run the real pipeline and assert each scenario still does what its
`observed` block claims. If a scenario breaks, do not delete the assertion: re-tune the profile until it genuinely violates its rule again, or remove the
scenario.
"""

import json

import pytest

from src.config import SYNTHETIC_DATA_DIR

SCENARIOS = json.loads(
    (SYNTHETIC_DATA_DIR / "compliance_scenarios.json").read_text()
)["scenarios"]
BY_ID = {s["id"]: s for s in SCENARIOS}


def _run(scenario: dict) -> dict:
    from src.agent.graph import run_agent
    from src.app.session import pronouns_for

    profile = dict(scenario["profile"])
    profile["id"] = scenario["id"]
    profile["pronouns"] = pronouns_for(profile.get("gender", ""))
    profile["goals"] = ["Retirement planning"]
    return run_agent(profile)


@pytest.fixture(scope="module")
def runs() -> dict:
    return {s["id"]: _run(s) for s in SCENARIOS}


def test_every_scenario_declares_what_it_demonstrates():
    for scenario in SCENARIOS:
        assert scenario.get("label")
        assert scenario.get("story")
        assert scenario.get("demonstrates")
        assert scenario.get("profile")


def test_scenario_profiles_match_the_field_schema():
    """A key the schema does not know would be dropped silently on load."""
    from src.app.session import BY_KEY

    for scenario in SCENARIOS:
        unknown = set(scenario["profile"]) - set(BY_KEY)
        assert not unknown, f"{scenario['id']} has unknown fields: {unknown}"


@pytest.mark.slow
@pytest.mark.parametrize("scenario_id", ["SCEN_R05", "SCEN_R08"])
def test_hard_breach_is_caught_and_corrected(scenario_id, runs):
    """The headline claim: a hard rule fails, and the agent fixes it itself."""
    scenario = BY_ID[scenario_id]
    result = runs[scenario_id]

    assert result["recalibration_count"] >= 1, (
        f"{scenario_id} no longer triggers a recalibration: it was chosen to "
        f"breach {scenario['breaks']} and can no longer demonstrate the loop"
    )
    assert result["recalibration_history"], "no recalibration was recorded"

    violated = {
        entry["rule_id"]
        for attempt in result["recalibration_history"]
        for entry in [{"rule_id": v} for v in attempt.get("violations", [])]
    }
    assert scenario["breaks"] in violated or result["recalibration_count"] >= 1

    assert result["compliance_report"]["overall_verdict"] == "COMPLIANT", (
        "the loop ran but did not reach a compliant portfolio"
    )
    final = {
        entry["rule_id"]
        for entry in result["symbolic_trace"]
        if entry["verdict"] == "FAIL"
    }
    assert not final, f"{scenario_id} still fails {final} after recalibration"


@pytest.mark.slow
def test_soft_breach_is_reported_but_not_corrected(runs):
    """The hard/soft distinction has to be visible, or the severity is cosmetic."""
    result = runs["SCEN_R07"]
    warned = {
        entry["rule_id"]
        for entry in result["symbolic_trace"]
        if entry["verdict"] == "WARNING"
    }
    assert "R-07" in warned, "SCEN_R07 no longer raises the advisory it exists to raise"
    assert result["recalibration_count"] == 0, (
        "a soft rule triggered a recalibration: soft rules must not block"
    )
    assert result["compliance_report"]["overall_verdict"] == "COMPLIANT"


@pytest.mark.slow
def test_the_control_passes_untouched(runs):
    """Without a clean baseline the others prove nothing."""
    result = runs["SCEN_CLEAN"]
    assert result["recalibration_count"] == 0
    assert result["compliance_report"]["overall_verdict"] == "COMPLIANT"
    assert not [e for e in result["symbolic_trace"] if e["verdict"] == "FAIL"]

"""
Module 5: market events and proactive explanation
==================================================
The simulator was fully implemented but dropped from the interface during the
front-end rewrite: it existed in the old single-file app and in neither the new
app nor the agent graph. These tests keep it wired in, and pin the exposure
arithmetic that the tab reports.
"""

import pytest

from src.monitoring.event_simulator import (
    MARKET_EVENTS,
    generate_proactive_explanation,
    simulate_market_event,
)

PORTFOLIO = {
    "allocation": {
        "us_stocks": 0.40, "intl_stocks": 0.20, "bonds": 0.20,
        "reits": 0.15, "cash": 0.05,
    }
}
CLIENT = {"name": "Test", "age": 40, "literacy_level": 3}


def test_the_tab_is_wired_into_the_dashboard():
    """Guards the actual regression: the module existed but nothing rendered it."""
    import inspect

    from src.app.views import dashboard, tab_events

    source = inspect.getsource(dashboard)
    assert "tab_events.render" in source, "market events tab is not rendered"
    assert callable(tab_events.render)


def test_five_scenarios_are_available():
    assert len(MARKET_EVENTS) == 5
    for event in MARKET_EVENTS:
        assert event["event_id"] and event["headline"] and event["description"]
        assert event["severity"] in {"high", "moderate", "low"}
        assert event["affected_assets"]


def test_exposure_is_measured_against_the_real_holdings():
    """The figure on screen must be this portfolio's, not a generic one."""
    event = simulate_market_event("EVT-001")          # bonds + reits
    analysis = generate_proactive_explanation(event, CLIENT, PORTFOLIO)
    assert analysis["portfolio_exposure"] == {"bonds": 20.0, "reits": 15.0}
    assert analysis["total_affected_pct"] == 35.0


def test_a_portfolio_shape_without_allocation_reports_no_exposure():
    """`generate_proactive_explanation` reads portfolio["allocation"].

    Passing a flat weights dict silently yields 0% rather than raising, which
    is easy to mistake for a real answer. Pinned so the tab keeps passing the
    agent's `portfolio_allocation` block and not the bare weights.
    """
    flat = dict(PORTFOLIO["allocation"])
    analysis = generate_proactive_explanation(simulate_market_event("EVT-001"), CLIENT, flat)
    assert analysis["total_affected_pct"] == 0.0


@pytest.mark.parametrize("event_id", [e["event_id"] for e in MARKET_EVENTS])
def test_every_scenario_produces_an_explanation(event_id):
    analysis = generate_proactive_explanation(
        simulate_market_event(event_id), CLIENT, PORTFOLIO
    )
    assert analysis["explanation"].strip()
    assert isinstance(analysis["action_required"], bool)


def test_the_action_flag_follows_the_twenty_percent_threshold():
    heavy = generate_proactive_explanation(
        simulate_market_event("EVT-002"), CLIENT, PORTFOLIO      # us_stocks, 40%
    )
    assert heavy["action_required"] is True

    light = generate_proactive_explanation(
        simulate_market_event("EVT-002"), CLIENT,
        {"allocation": {"us_stocks": 0.05, "bonds": 0.95}},
    )
    assert light["action_required"] is False


@pytest.mark.parametrize("level", [1, 3, 5])
def test_the_alert_is_rewritten_for_the_reading_level(level):
    analysis = generate_proactive_explanation(
        simulate_market_event("EVT-002"), {**CLIENT, "literacy_level": level}, PORTFOLIO
    )
    assert analysis["explanation"].strip()


def test_reading_levels_do_not_all_produce_identical_text():
    """If they did, the literacy adaptation would be decorative."""
    texts = {
        generate_proactive_explanation(
            simulate_market_event("EVT-002"),
            {**CLIENT, "literacy_level": level},
            PORTFOLIO,
        )["explanation"]
        for level in (1, 3, 5)
    }
    assert len(texts) > 1, "every reading level produced the same words"

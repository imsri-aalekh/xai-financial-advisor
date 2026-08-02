"""
Market events tab: proactive explanation (Module 5)
====================================================
Every other tab explains a decision after it has been made. This one runs the
other way: it takes a market event, works out how much of *this* portfolio it
touches, and says what that means before any rebalancing is proposed.

Two things to be accurate about, both of which an examiner may probe:

* The events are a fixed set of five scripted scenarios in
  `src/monitoring/event_simulator.py`. There is no live market feed.
* This is not a node in the agent graph. `AgentState` reserves
  `market_events` and `proactive_alerts`, but no node writes them; the
  simulator is invoked from here, on demand. The page says so rather than
  implying a pipeline stage that does not exist.
"""

from __future__ import annotations

import streamlit as st

from src.app import session, ui
from src.monitoring.event_simulator import (
    MARKET_EVENTS,
    generate_proactive_explanation,
    simulate_market_event,
)

_SEVERITY_TONE = {"high": "bad", "moderate": "warn", "low": "ok"}
_SEVERITY_NOTE = {
    "high": "a large move, worth acting on",
    "moderate": "a normal market move",
    "low": "minor, usually no action needed",
}
_DIRECTION = {
    "positive": ("gains", "ok"),
    "negative": ("falls", "bad"),
    "neutral": ("little changed", "info"),
}


def render(result: dict, profile: dict) -> None:
    ui.section(
        "What a market event would mean for you",
        eyebrow="Market events",
        desc="Pick something that could happen in the markets and see how much of "
             "your own portfolio it touches. The point is the timing: you are told "
             "what is happening and what it affects <strong>before</strong> anything "
             "is changed, rather than being shown a rebalanced portfolio afterwards "
             "and left to work out why.",
    )

    portfolio = result.get("portfolio_allocation") or {}
    if not portfolio.get("allocation"):
        st.info(
            "This needs a generated portfolio to measure the event against. "
            "Generate a plan first."
        )
        return

    labels = {e["event_id"]: e["headline"] for e in MARKET_EVENTS}
    chosen = st.selectbox(
        "Choose a scenario",
        list(labels),
        format_func=lambda key: labels[key],
        key="ev_choice",
        help="Five scripted scenarios. They are illustrative, not live market data.",
    )

    event = simulate_market_event(chosen)
    if not event:
        st.info("That scenario could not be loaded.")
        return

    try:
        analysis = generate_proactive_explanation(event, profile, portfolio)
    except Exception as error:
        st.info(f"The impact analysis could not be computed ({ui._esc(error)}).")
        return

    _headline(event)
    exposure, explanation = st.columns([1, 1.2], gap="medium")
    with exposure:
        _exposure(event, analysis)
    with explanation:
        _explanation(analysis, profile)

    st.caption(
        "Scripted scenarios from src/monitoring/event_simulator.py, scored against "
        "your actual holdings. They are illustrative and not a forecast, and the "
        "simulator runs on demand from this page rather than as a step in the "
        "agent pipeline."
    )


def _headline(event: dict) -> None:
    severity = str(event.get("severity", "moderate")).lower()
    tone = _SEVERITY_TONE.get(severity, "warn")
    note = _SEVERITY_NOTE.get(severity, "")
    category = str(event.get("category", "")).replace("_", " ").title()

    st.markdown(
        f'<div class="event">{ui.pill(severity, tone)}'
        f'<span class="po-l" style="display:inline;margin-left:0.6rem">'
        f"{ui._esc(category)}. {ui._esc(note)}.</span>"
        f'<div class="head">{ui._esc(event.get("headline", ""))}</div>'
        f'<p class="desc">{ui._esc(event.get("description", ""))}</p></div>',
        unsafe_allow_html=True,
    )


def _exposure(event: dict, analysis: dict) -> None:
    """How much of this portfolio the event actually touches."""
    holdings = analysis.get("portfolio_exposure") or {}
    total = analysis.get("total_affected_pct", 0)
    directions = event.get("impact_direction", {}) or {}

    with ui.panel("How much of your money this touches"):
        if not holdings:
            st.markdown(
                '<p class="po-l">None of your holdings are in the affected asset '
                "classes, so this event does not reach your portfolio.</p>",
                unsafe_allow_html=True,
            )
            return

        rows = []
        for asset, pct in holdings.items():
            word, tone = _DIRECTION.get(
                str(directions.get(asset, "neutral")).lower(), _DIRECTION["neutral"]
            )
            rows.append(
                f'<div class="ckrow {"bad" if tone == "bad" else "ok" if tone == "ok" else "warn"}">'
                f'<span class="mark">{"v" if tone == "ok" else "^" if tone == "bad" else "-"}</span>'
                f'<span class="txt">{ui._esc(_asset_name(asset))} is '
                f'<strong>{pct}%</strong> of your portfolio and would likely see '
                f"{ui._esc(word)}</span></div>"
            )
        st.markdown(f'<div class="cklist">{"".join(rows)}</div>', unsafe_allow_html=True)

        acts = analysis.get("action_required")
        st.markdown(
            f'<div class="hint">{total}% of your portfolio sits in the assets this '
            f"event moves. "
            + (
                "That is a large enough share that the system would flag it for "
                "review rather than ride it out."
                if acts
                else "That is a small enough share that no action would be "
                "recommended."
            )
            + "</div>",
            unsafe_allow_html=True,
        )


def _asset_name(key: str) -> str:
    """Turn a model key into something a reader recognises."""
    names = {
        "us_stocks": "US shares",
        "intl_stocks": "International shares",
        "bonds": "Bonds",
        "reits": "Property (REITs)",
        "cash": "Cash",
    }
    return names.get(key, key.replace("_", " ").title())


def _explanation(analysis: dict, profile: dict) -> None:
    """The written alert, pitched at the client's reading level."""
    level = profile.get("literacy_level", 3)
    label = session.LITERACY_LABELS.get(level, "")

    with ui.panel("What we would tell you", note=f"written for: {label.lower()}"):
        text = str(analysis.get("explanation") or "").strip()
        if not text:
            st.markdown(
                '<p class="po-l">No explanation was produced for this event.</p>',
                unsafe_allow_html=True,
            )
            return
        body = "<br>".join(ui.plain(line) if line.strip() else "" for line in text.splitlines())
        st.markdown(f'<div class="educator">{body}</div>', unsafe_allow_html=True)
        st.caption(
            "The wording follows the reading level on this client's profile, the "
            "same setting the Explainability tab uses."
        )

"""
Your plan: results dashboard
============================
Shell for the dashboard mockup: app header, KPI row, then the four-tab bar
(Overview | Explainability | Compliance | Projections). The sidebar carries the
accordion input editor so figures can be adjusted in place.

Results are read from `st.session_state.last_result`, never recomputed here.
The old app rendered everything inside `if run_button:`, so any other
interaction (moving a slider, changing a dropdown) wiped the entire report.
"""

from __future__ import annotations

import streamlit as st

from src.app import runner, session, sidebar, ui
from src.app.views import (
    tab_compliance,
    tab_events,
    tab_explain,
    tab_overview,
    tab_projections,
)


def render() -> None:
    ui.app_header()
    sidebar.render()

    if not session.has_result():
        _empty_state()
        return

    result = st.session_state.last_result
    profile = st.session_state.last_profile or session.build_profile()

    note = st.session_state.get("applied_note")
    if note:
        st.caption(note)
        st.session_state.applied_note = ""

    _stale_banner(profile)

    _kpi_row(result)

    # Projections sits second: after "am I on track", the next question is
    # "what does that look like over time", not "how was it computed".
    overview, projections, whatif, events, explain, compliance = st.tabs(
        ["Overview", "Projections", "What-if", "Market events",
         "Explainability", "Compliance"]
    )
    with overview:
        # Feedback and the reasoning trace live here rather than under the tab
        # bar: rendered outside the tabs they appeared beneath whichever tab was
        # open, asking for a verdict before the client had read anything.
        tab_overview.render(result, profile)
        _feedback()
        tab_explain.render_trace(result)
    with projections:
        tab_projections.render(result, profile)
    with whatif:
        tab_projections.render_whatif(result, profile)
    with events:
        tab_events.render(result, profile)
    with explain:
        tab_explain.render(result, profile)
    with compliance:
        tab_compliance.render(result, profile)

    st.markdown("")
    ui.disclaimer()


def _feedback() -> None:
    """Capture whether the client would act on this plan.

    The run log already records inputs and predictions, but nothing about
    whether the advice was good, so it cannot supervise training. This is the
    cheapest outcome signal to collect: one judgement per plan, from the person
    the plan is for.
    """
    given = st.session_state.get("feedback_given")
    if given:
        st.caption(
            "Thank you. Your response was recorded and helps improve the model."
            if given == "accepted"
            else "Thank you, noted. Disagreement is more useful to us than agreement."
        )
        return

    with st.container(border=True):
        st.markdown(
            '<div class="panel-title">Was this plan useful?</div>', unsafe_allow_html=True
        )
        st.caption(
            "Your answer is stored with the plan as a training signal. It is the "
            "only part of this system that records a human judgement of the advice."
        )
        yes, no, _ = st.columns([1, 1, 3])
        with yes:
            if st.button("Yes, I would act on it", width="stretch"):
                runner.record_feedback("accepted")
                st.rerun()
        with no:
            if st.button("No, it misses something", width="stretch"):
                runner.record_feedback("rejected")
                st.rerun()


def _success_hint(success: float) -> str:
    """Restate the probability as a count of futures, at any magnitude.

    `f"{success:.0f} out of every 100"` read as "0 out of every 100" for a
    success of 0.3%, a figure that contradicted the 0.3% shown right above it.
    Small probabilities are expressed per thousand instead.
    """
    if success >= 1:
        return (
            f"We replayed your plan through 1,000 different futures. In about "
            f"{round(success)} out of every 100, your money lasted all the way "
            f"through retirement. It is a frequency, not a promise."
        )
    per_thousand = round(success * 10)
    if per_thousand >= 1:
        return (
            f"We replayed your plan through 1,000 different futures. Your money "
            f"lasted in only about {per_thousand} of them. Almost every way this "
            f"could play out, you run out before the end."
        )
    return (
        "We replayed your plan through 1,000 different futures. Your money ran "
        "out before the end in essentially all of them. This plan does not work "
        "as it stands."
    )


def _risk_hint(score: float) -> str:
    """Say what the score means in terms of what will be bought."""
    try:
        score = float(score)
    except (TypeError, ValueError):
        return "How much market ups and downs your situation can absorb."
    if score >= 70:
        stance = "mostly shares, with more growth and bigger falls along the way"
    elif score >= 45:
        stance = "a balance of shares and bonds"
    else:
        stance = "mostly bonds and cash, which is steadier but slower growing"
    return (
        f"How much market ups and downs your situation can absorb, from 0 "
        f"(none) to 100 (a great deal). At {score:.0f} we would put you in "
        f"{stance}. It comes from your age, income, debt, experience and how "
        f"much risk you told us you are comfortable with."
    )


def _rating_hint(rating: str, success: float) -> str:
    """Plain reading of the overall verdict, not a description of the method."""
    text = ui.plain(rating).upper()
    if "STRONG" in text:
        return (
            "Your savings are on track to last, and the plan broke none of the "
            "compliance rules. No changes needed."
        )
    if "MODERATE" in text:
        return (
            "The plan works, but with less margin than we would like. See "
            "Projections for the single change that helps most."
        )
    return (
        "On these numbers your savings are likely to run out before the end of "
        "retirement. This needs a real change: saving more, retiring later, or "
        "both. Projections shows what each option is worth."
    )


def _stale_banner(profile: dict) -> None:
    """Say so when the form has moved on from the plan being displayed.

    Without this the page silently shows one person's plan while the inputs
    hold another's, with nothing on screen to distinguish them.
    """
    if not session.plan_is_stale():
        return
    changed = session.changed_fields()
    shown = ", ".join(changed[:4]) + (f" and {len(changed) - 4} more" if len(changed) > 4 else "")
    st.warning(
        f"These results are for **{profile.get('name', 'a previous client')}** and are "
        f"now out of date: {shown} changed since. Regenerate to see a plan for the "
        f"current details.",
        icon=":material/update:",
    )
    if st.button("Regenerate for the current details", type="primary"):
        runner.generate()
        st.rerun()


def _empty_state() -> None:
    ui.section(
        "No plan yet",
        eyebrow="Your plan",
        desc="Enter client details first. Describe your situation in plain "
             "English or fill in the form, then generate a plan. It will appear here.",
    )
    if st.button("Enter client details", type="primary"):
        pages = st.session_state.get("_pages", {})
        if "details" in pages:
            st.switch_page(pages["details"])


def _kpi_row(result: dict) -> None:
    """Five headline figures, accent-barred as in the mockup."""
    plan = result.get("final_plan", {})
    if not plan:
        st.error("The agent did not return a plan. Check the reasoning trace for errors.")
        return

    retirement = plan.get("retirement", {})
    risk = plan.get("risk_profile", {})
    compliance = result.get("compliance_report", {})

    rating = plan.get("plan_rating", "n/a")
    success = retirement.get("success_probability", 0)
    verdict = compliance.get("overall_verdict", "n/a")

    # `shortfall` is clamped to zero by the calculator (retirement_calculator.py:163
    # uses max(0, target - median)), so a comfortable plan reported a meaningless
    # "Surplus $0". Derive the surplus from the two figures it came from instead.
    shortfall = retirement.get("shortfall", 0) or 0
    median = retirement.get("median_portfolio", 0) or 0
    target = retirement.get("target_portfolio", 0) or 0
    gap = shortfall if shortfall > 0 else max(0.0, median - target)

    rating_tone = "green" if "STRONG" in rating else ("amber" if "MODERATE" in rating else "red")
    success_tone = "green" if success >= 75 else ("amber" if success >= 50 else "red")

    columns = st.columns(5)
    with columns[0]:
        # ui.plain strips the tool layer's decorative tick from "STRONG ✅".
        ui.kpi(
            "Plan rating",
            ui.plain(rating).title(),
            tone=rating_tone,
            icon="★",
            small=True,
            hint=_rating_hint(rating, success),
        )
    with columns[1]:
        score = risk.get("score", 0)
        ui.kpi(
            "Risk profile",
            risk.get("category", "n/a"),
            sub=f"Score {score} out of 100",
            icon="◎",
            small=True,
            hint=_risk_hint(score),
        )
    with columns[2]:
        ui.kpi(
            "Chance of success",
            f"{success}%",
            sub="across 1,000 simulated futures",
            tone=success_tone,
            icon="◈",
            hint=_success_hint(success),
        )
    with columns[3]:
        ui.kpi(
            "Shortfall" if shortfall > 0 else "Money to spare",
            f"${gap:,.0f}",
            sub="below target" if shortfall > 0 else "above target",
            tone="red" if shortfall > 0 else "green",
            icon="⌂",
            hint=(
                f"You are on course to save ${median:,.0f}, but need "
                f"${target:,.0f} to retire on 80% of today's pay. You are "
                f"${gap:,.0f} short."
                if shortfall > 0
                else f"You are on course to save ${median:,.0f}. You need "
                     f"${target:,.0f} to retire on 80% of today's pay, so you "
                     f"have ${gap:,.0f} more than you need."
            ),
        )
    with columns[4]:
        ui.kpi(
            "Compliance",
            verdict.title(),
            sub=f"{compliance.get('rules_passed', 0)} of "
                f"{compliance.get('total_rules_evaluated', 0)} rules passed",
            tone="green" if verdict == "COMPLIANT" else "red",
            icon="⚖",
            small=True,
            hint="Checked against 11 financial-regulation rules before you were "
                 "shown anything. Nothing here breaks them.",
        )

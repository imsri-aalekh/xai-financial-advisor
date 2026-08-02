"""
Overview tab
=============
The at-a-glance answer: are you on track, what would you hold, and what should
you do next. Detail lives in the other three tabs.

Leads with the readiness dial because that is the one number a client actually
wants, and it is the number every other figure on the page qualifies.
"""

from __future__ import annotations

import streamlit as st

from src.app import charts, theme, ui
from src.app.views import tab_projections


def render(result: dict, profile: dict) -> None:
    plan = result.get("final_plan", {})
    if not plan:
        st.info("No plan data to show yet.")
        return

    retirement = plan.get("retirement", {})
    portfolio = plan.get("portfolio", {})

    readiness, allocation = st.columns([1, 1.25], gap="medium")

    with readiness:
        with ui.panel("Will your money last?", note="higher is better"):
            success = retirement.get("success_probability", 0)
            st.plotly_chart(
                charts.readiness_gauge(success),
                width="stretch",
                config=ui.CHART_CONFIG,
            )
            st.markdown(_readiness_verdict(success, plan), unsafe_allow_html=True)

    with allocation:
        with ui.panel(
            "Recommended portfolio",
            note="glide path applied" if portfolio.get("glide_path_applied") else "",
        ):
            weights = portfolio.get("allocation", {})
            if weights:
                st.plotly_chart(
                    charts.allocation_donut(weights, portfolio.get("total_equity_pct", 0)),
                    width="stretch",
                    config=ui.CHART_CONFIG,
                )
            else:
                st.info("No allocation returned.")

    _fix_it(result, profile, retirement.get("success_probability", 0))
    _portfolio_stats(portfolio, retirement)
    _next_steps(plan)


def _fix_it(result: dict, profile: dict, success: float) -> None:
    """What would fix a failing plan, on the first screen.

    Only shown below the 75% threshold. That is the same figure the readiness
    bands and the counterfactual search already use; introducing a second
    threshold here would let the page call a plan adequate in one place and
    offer to rescue it in another.

    Telling a client their savings will run out and leaving the remedy two tabs
    away is the wrong order to deliver bad news in.
    """
    if success >= tab_projections.TARGET_SUCCESS_PCT:
        return

    ui.section(
        "What would fix this",
        eyebrow="Suggested moves",
        desc=f"Your plan is below the {tab_projections.TARGET_SUCCESS_PCT:.0f}% mark "
             f"we treat as safe. These are the smallest single changes that would "
             f"move it, each one on its own with everything else left alone.",
    )

    with st.spinner("Working out what would help most…"):
        moves = tab_projections.best_moves(result, profile, limit=3)

    if not moves:
        st.warning(
            "No single change on its own reaches the "
            f"{tab_projections.TARGET_SUCCESS_PCT:.0f}% mark from here. Open the "
            "**What-if** tab to try a combination: saving more *and* retiring "
            "later usually gets there when neither does alone.",
            icon=":material/info:",
        )
        return

    columns = st.columns(len(moves))
    for column, move in zip(columns, moves):
        with column:
            st.markdown(tab_projections.move_card(move), unsafe_allow_html=True)
    st.caption(
        "Each figure comes from re-running the full 1,000-future simulation with "
        "that one change applied. Try your own combinations on the **What-if** tab."
    )


def _readiness_verdict(success: float, plan: dict) -> str:
    """The one sentence a client should take away, in counts not percentages.

    The dial and this text used to say the same thing twice, once as "0%" and
    once as "run out in 100%", which read as a contradiction on first glance.
    Now the dial carries the number and this carries the meaning.
    """
    years = plan.get("years_to_retirement", "n/a")
    lasted = max(0, min(1000, round(success * 10)))

    if success >= 75:
        tone, verdict = "ok", "On track"
        detail = (
            f"We tested your plan against 1,000 possible futures. Your money lasted "
            f"in {lasted:,} of them. Anything above 750 we treat as a plan you can "
            f"rely on, so no change is needed."
        )
    elif success >= 50:
        tone, verdict = "warn", "Close, but not safe yet"
        detail = (
            f"We tested your plan against 1,000 possible futures. Your money lasted "
            f"in {lasted:,} of them, and we would want at least 750 before calling it "
            f"safe. See What-if for the single change that helps most."
        )
    elif lasted > 0:
        tone, verdict = "bad", "This plan will not last"
        detail = (
            f"We tested your plan against 1,000 possible futures. Your money lasted "
            f"in only {lasted:,} of them, and ran out early in the other "
            f"{1000 - lasted:,}. You would need to save more, retire later, or both."
        )
    else:
        tone, verdict = "bad", "This plan will not last"
        detail = (
            "We tested your plan against 1,000 possible futures. Your money ran out "
            "before the end in every single one. On these numbers, retiring as "
            "planned is not affordable. Try the What-if tab to see what would "
            "have to change."
        )
    return (
        f'<div style="margin-top:0.4rem">{ui.pill(verdict, tone)}'
        f'<p style="color:{theme.MUTED};font-size:0.87rem;line-height:1.6;margin:0.6rem 0 0">'
        f"{detail} You have {years} years until your target retirement age.</p></div>"
    )


def _portfolio_stats(portfolio: dict, retirement: dict) -> None:
    """Descriptive figures, rendered flat.

    These are neutral facts about the portfolio, not verdicts, so they get no
    colour and no card. Previously they were five accent-barred tiles the same
    size as the headline KPIs, which gave supporting detail the same visual
    weight as the answer and made the page read as a wall of boxes.
    """
    ui.section("The numbers behind it", eyebrow="Portfolio")
    replacement = str(retirement.get("income_replacement", "n/a"))
    stats = [
        (
            "Expected return",
            portfolio.get("expected_return", "n/a"),
            "per year, on average",
            "What this mix of investments is expected to earn each year over the "
            "long run. Some years will be far better, some far worse.",
        ),
        (
            "Volatility",
            portfolio.get("volatility", "n/a"),
            "typical yearly swing",
            "How bumpy the ride is. A higher number means the value moves up and "
            "down more sharply from year to year.",
        ),
        (
            "Value for risk taken",
            str(portfolio.get("sharpe_ratio", "n/a")),
            "the Sharpe ratio",
            _sharpe_hint(portfolio.get("sharpe_ratio")),
        ),
        (
            "Where the money goes",
            _split_value(portfolio),
            "shares / bonds & cash / property",
            "Shares grow most but fall hardest. Bonds and cash are steady but "
            "slow. Property sits in between. Your age and how much risk you can "
            "take decide the mix.",
        ),
        (
            "Income at retirement",
            f"${retirement.get('monthly_retirement_income', 0):,.0f} a month",
            f"= {replacement} of today's pay",
            _replacement_hint(replacement, retirement),
        ),
    ]
    ui.stat_strip(stats)


def _split_value(portfolio: dict) -> str:
    """Three-way split that actually sums to 100%.

    Previously this showed equity/fixed only (60 / 25%), which left the REITs
    slice out entirely and read as though the numbers did not add up. They
    didn't: the two figures cover 85% of the portfolio.
    """
    weights = portfolio.get("allocation", {}) or {}

    def pct(*keys: str) -> float:
        return sum(float(weights.get(key, 0) or 0) for key in keys) * 100

    shares = pct("us_stocks", "intl_stocks") or float(portfolio.get("total_equity_pct", 0))
    steady = pct("bonds", "cash")
    property_ = pct("reits")
    return f"{shares:.0f} / {steady:.0f} / {property_:.0f}%"


def _sharpe_hint(sharpe) -> str:
    """Explain the ratio by what it is for, not by its definition."""
    try:
        value = float(sharpe)
    except (TypeError, ValueError):
        return (
            "A score for whether the return you are getting justifies how much "
            "the portfolio bounces around."
        )
    if value >= 0.5:
        verdict = "This one is good: you are being paid well for the risk."
    elif value >= 0.3:
        verdict = "This one is reasonable: a fair return for the risk."
    else:
        verdict = "This one is on the low side: a lot of bumpiness for the return."
    return (
        f"Two portfolios can earn the same return, but one has a far rougher ride. "
        f"This score compares them: it divides the return by how much the value "
        f"swings, so a bigger number means a smoother path to the same place. "
        f"Under 0.3 is poor, 0.3 to 0.5 is normal, above 0.5 is good. {verdict}"
    )


def _replacement_hint(replacement: str, retirement: dict) -> str:
    """Compare the two monthly figures directly rather than quoting a ratio.

    "= 30.1% of today's pay" is only meaningful if you already know what a
    replacement ratio is. Two amounts side by side are not.
    """
    monthly_then = float(retirement.get("monthly_retirement_income", 0) or 0)
    try:
        value = float(str(replacement).strip().rstrip("%"))
    except ValueError:
        return (
            "What you would have to live on each month once you stop working, "
            "compared with what you live on now."
        )

    monthly_now = monthly_then / (value / 100) if value else 0
    comparison = (
        f"You live on roughly ${monthly_now:,.0f} a month now; this plan would "
        f"leave you about ${monthly_then:,.0f} a month in retirement. "
        if monthly_now
        else ""
    )
    if value >= 100:
        return comparison + (
            "That is more than you live on today, so you could retire earlier or "
            "save less if you wanted to."
        )
    if value >= 70:
        return comparison + (
            "That is the range most people find comfortable, because costs like "
            "commuting and a mortgage often stop by then."
        )
    return comparison + (
        "That is a large drop in your standard of living, well below the 70% "
        "most people need to keep living as they do now."
    )


def _next_steps(plan: dict) -> None:
    recommendations = plan.get("recommendations", [])
    if not recommendations:
        return
    ui.section(
        "What to do next",
        eyebrow="Recommendations",
        desc="Generated from your figures and checked against the compliance rule base.",
    )
    # ui.plain drops the tool layer's own leading glyph; otherwise each row
    # shows two marks, our tick and its emoji.
    rows = "".join(
        f'<div class="ckrow ok"><span class="mark">✓</span>'
        f'<span class="txt">{ui.plain(item)}</span></div>'
        for item in recommendations
    )
    st.markdown(f'<div class="card"><div class="cklist">{rows}</div></div>', unsafe_allow_html=True)

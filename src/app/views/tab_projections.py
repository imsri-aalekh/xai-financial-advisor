"""
Projections tab: outcomes, tax, and what-if
===========================================
The forward-looking half of the plan: where the portfolio lands at retirement,
what tax does to it, what the agent suggests, and the part the client actually
plays with: live sliders that re-score the plan under their own assumptions.

Two design notes worth keeping:

1. **The sliders own their own state.** They write to `wi_*` keys, never to the
   `ss_*` keys behind the sidebar inputs. Dragging a what-if slider must not
   silently rewrite the client's real profile, and writing widget-bound `ss_*`
   state from a page body is exactly the bug that produced the +/- flicker.
   A "Reset to my plan" button re-seeds them, and it does so from an `on_click`
   callback, which is the only safe place to write widget state.

2. **The what-if score comes from the same code path as the suggested moves.**
   Both go through `_run_projection_for_client`, so the two sections can never
   disagree about what a $500 raise in contributions is worth. Recomputing takes
   ~0.2s, and every call is memoised on its scalar inputs, so dragging is cheap.
"""

from __future__ import annotations

import re
from typing import Any

import streamlit as st

from src.app import charts, ui
from src.xai.counterfactual_explainer import (
    _run_projection_for_client,  # the exact scorer the counterfactuals use
    generate_counterfactuals,
)

# Fields the risk → allocation → projection chain reads. All scalar, so the
# whole what-if input is hashable and cacheable.
_PIPELINE_FIELDS = (
    "age",
    "retirement_age",
    "income",
    "current_savings",
    "monthly_contribution",
    "risk_tolerance_score",
    "investment_experience_years",
    "debt_total",
    "employer_match_pct",
)

_PIPELINE_DEFAULTS: dict[str, Any] = {
    "age": 35,
    "retirement_age": 65,
    "income": 100000,
    "current_savings": 0,
    "monthly_contribution": 0,
    "risk_tolerance_score": 50,
    "investment_experience_years": 0,
    "debt_total": 0,
    "employer_match_pct": 0.0,
}

# Slider bounds are deliberately constant, not derived from the profile: a range
# that moved with the data could leave a stored `wi_*` value out of bounds after
# the client regenerates their plan, and the fix for that would mean writing
# widget state from the page body.
_CONTRIB_MAX = 20_000
_CONTRIB_STEP = 100
_SAVINGS_MAX = 5_000_000
_SAVINGS_STEP = 5_000
_RET_AGE_MIN = 40
_RET_AGE_MAX = 85

TARGET_SUCCESS_PCT = 75.0


# ── Small formatters ──────────────────────────────────────────────────────────
def _money(value: Any) -> str:
    try:
        return f"${float(value):,.0f}"
    except (TypeError, ValueError):
        return "n/a"


def _num(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _lean_client(profile: dict) -> dict[str, Any]:
    """The scalar subset of the profile that the projection chain needs."""
    lean: dict[str, Any] = {"name": str(profile.get("name") or "Client")}
    for field in _PIPELINE_FIELDS:
        raw = profile.get(field, _PIPELINE_DEFAULTS[field])
        default = _PIPELINE_DEFAULTS[field]
        value = _num(raw, _num(default))
        lean[field] = value if isinstance(default, float) else int(round(value))
    return lean


# ── Cached scoring ────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False, max_entries=512)
def score_scenario(
    age: int,
    retirement_age: int,
    income: float,
    current_savings: float,
    monthly_contribution: float,
    risk_tolerance_score: float,
    investment_experience_years: int,
    debt_total: float,
    employer_match_pct: float,
) -> dict[str, float]:
    """Score one scenario through the agent's own risk → allocation → Monte Carlo
    chain and return the headline numbers.

    Deliberately takes flat scalars: they are the cache key, so two identical
    slider positions cost one simulation between them. Exposed without an
    underscore because it is the tab's testable core.
    """
    client = {
        "name": "What-if",
        "age": int(age),
        "retirement_age": int(retirement_age),
        "income": float(income),
        "current_savings": float(current_savings),
        "monthly_contribution": float(monthly_contribution),
        "risk_tolerance_score": float(risk_tolerance_score),
        "investment_experience_years": int(investment_experience_years),
        "debt_total": float(debt_total),
        "employer_match_pct": float(employer_match_pct),
    }
    scored = _run_projection_for_client(client)
    return {
        "success_probability": float(scored["success_probability"]),
        "median_portfolio": float(scored["median_portfolio"]),
        "monthly_income": float(scored["monthly_income"]),
    }


def score_profile(client: dict, **overrides: Any) -> dict[str, float] | None:
    """Score a lean client dict, optionally with a few fields overridden."""
    merged = {**client, **overrides}
    if int(merged["retirement_age"]) <= int(merged["age"]):
        return None
    try:
        return score_scenario(
            age=int(merged["age"]),
            retirement_age=int(merged["retirement_age"]),
            income=float(merged["income"]),
            current_savings=float(merged["current_savings"]),
            monthly_contribution=float(merged["monthly_contribution"]),
            risk_tolerance_score=float(merged["risk_tolerance_score"]),
            investment_experience_years=int(merged["investment_experience_years"]),
            debt_total=float(merged["debt_total"]),
            employer_match_pct=float(merged["employer_match_pct"]),
        )
    except Exception:
        return None


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_counterfactuals(_client: dict, _result: dict, cache_key: tuple) -> list[dict]:
    """DiCE-style counterfactuals, memoised on the client's scalar inputs.

    `_client` and `_result` are underscore-prefixed so Streamlit leaves them out
    of the hash. `cache_key` carries the identity, and hashing the whole agent
    result on every rerun would cost more than it saves.
    """
    return generate_counterfactuals(
        client=_client,
        current_result=_result,
        target_success_pct=TARGET_SUCCESS_PCT,
    )


# ── Entry points ──────────────────────────────────────────────────────────────
def render_whatif(result: dict, profile: dict) -> None:
    """The What-if tab: the sandbox plus the suggested single changes.

    Split out of Projections because it is the one part of the app the client
    operates rather than reads, and it was buried under three static sections.
    """
    plan = result.get("final_plan") or {}
    projection = result.get("retirement_projection") or {}
    _what_if(plan, projection, profile)
    st.markdown("")
    _suggested_moves(result, profile, plan, projection)


def render(result: dict, profile: dict) -> None:
    plan = result.get("final_plan") or {}
    projection = result.get("retirement_projection") or {}

    _retirement_projection(plan, projection, profile)
    st.markdown("")
    _tax_and_recommendations(plan)


def best_moves(result: dict, profile: dict, limit: int = 3) -> list[dict]:
    """The strongest single changes available, best improvement first.

    Shared with the Overview tab so a client whose plan is failing is told what
    to do about it on the first screen, rather than having to find the What-if
    tab. Goes through the same cached search, so surfacing it twice costs one
    computation.
    """
    client = _lean_client(profile)
    cache_key = tuple(sorted((k, client[k]) for k in _PIPELINE_FIELDS))
    try:
        moves = _cached_counterfactuals(profile, result, cache_key)
    except Exception:
        return []
    ranked = sorted(moves, key=lambda m: _num(m.get("improvement")), reverse=True)
    return ranked[:limit]


def move_card(entry: dict, tone: str = "") -> str:
    """HTML for one suggested-change card. Rendered on Overview and What-if."""
    improvement = _num(entry.get("improvement"))
    css = tone or _FEASIBILITY.get(entry.get("feasibility", ""), ("cf idea", ""))[0]
    tag = _FEASIBILITY.get(entry.get("feasibility", ""), ("", "Further improvement"))[1]
    return (
        f'<div class="{css}">'
        f'<div class="tag">{ui._esc(tag)}</div>'
        f'<div class="strat">{ui._esc(entry.get("strategy", "Change"))}</div>'
        f'<div class="body">Change: <strong>'
        f'{ui._esc(entry.get("change_display", "n/a"))}</strong><br>'
        f'Chance of success: {_num(entry.get("original_success")):.1f}% to '
        f'<strong>{_num(entry.get("new_success")):.1f}%</strong> '
        f'<span class="delta">{improvement:+.1f} points</span></div></div>'
    )


def _years_note(years: Any) -> str:
    """Avoid "in n/a years" when the horizon is missing."""
    try:
        return f"in {int(years)} years"
    except (TypeError, ValueError):
        return "on the day you retire"


def _target_hint(target: float, profile: dict) -> str:
    income = _num(profile.get("income"))
    if income:
        return (
            f"Not a fixed number: it is worked out from your own salary. "
            f"80% of {_money(income)} is {_money(income * 0.8)} a year, and at a "
            f"4% withdrawal rate that needs {_money(target)} saved."
        )
    return (
        "Not a fixed number: it is worked out from your own salary, so it "
        "changes with your income and target retirement age."
    )


def _target_workings(target: float, profile: dict) -> str:
    """Show the arithmetic. An examiner will ask where the figure came from."""
    income = _num(profile.get("income"))
    annual = income * 0.8 if income else target * 0.04
    return (
        "<p>The target is calculated from your own salary in two steps, using two "
        "standard planning assumptions. It is not a fixed number and it is not the "
        "same for everyone.</p>"
        "<p><strong>Step 1: how much income you will need.</strong> The convention "
        "is that you need about <strong>80%</strong> of your working pay once you "
        "retire, because some costs stop: commuting, the mortgage may be paid off, "
        "and you are no longer saving for retirement out of it."
        + (
            f" 80% of {_money(income)} is <strong>{_money(annual)}</strong> a year."
            if income
            else ""
        )
        + "</p>"
        "<p><strong>Step 2: how much you need saved to pay that.</strong> The "
        "<strong>4% rule</strong> holds that you can withdraw 4% of your savings in "
        "the first year of retirement and keep pace with inflation thereafter, with "
        "the money lasting roughly 30 years. Turning an income into a lump sum means "
        f"dividing by 4%, i.e. multiplying by 25: {_money(annual)} × 25 = "
        f"<strong>{_money(target)}</strong>.</p>"
        "<p><strong>Worth knowing:</strong> both figures are rules of thumb from the "
        "financial-planning literature, not regulation. The 4% rule comes from "
        "Bengen's 1994 study of historical US market returns and is debated; some "
        "argue 3.5% is safer for longer retirements. They are assumptions of this "
        "model, and changing either would move the target.</p>"
    )


# ── 1. Retirement projection ──────────────────────────────────────────────────
def _retirement_projection(plan: dict, projection: dict, profile: dict) -> None:
    retirement = plan.get("retirement") or {}
    if not retirement:
        ui.section("Retirement projection", eyebrow="Projections")
        st.info("The agent did not return a retirement projection for this plan.")
        return

    median = _num(retirement.get("median_portfolio"))
    target = _num(retirement.get("target_portfolio"))
    shortfall = _num(retirement.get("shortfall"))
    # A negative shortfall, or none at all, means the median clears the target.
    surplus = shortfall <= 0
    gap = abs(shortfall) if shortfall else max(0.0, median - target)

    ui.section(
        "Retirement projection",
        eyebrow="Projections",
        desc="We replay your plan through 1,000 different possible futures, each "
             "one a different run of luck in the markets, and record what your "
             "savings are worth on the day you retire. The <strong>target</strong> "
             "is how much you would need saved to live on 80% of your current pay "
             "once you stop working.",
    )

    # The gap is the verdict, so it keeps the coloured card. Median and target
    # are the descriptive figures it is derived from, so they sit flat beside
    # it and leave the Monte Carlo chart as this tab's hero.
    gap_col, detail_col = st.columns([1, 2], gap="medium")
    with gap_col:
        ui.kpi(
            "Surplus" if surplus else "Shortfall",
            _money(gap),
            sub="Median above target" if surplus else "Median below target",
            tone="green" if surplus else "red",
            icon="↑" if surplus else "↓",
        )
    with detail_col:
        ui.stat_strip(
            [
                (
                    "Typical amount saved",
                    _money(median),
                    _years_note(projection.get("years_to_retirement")),
                    "The middle outcome across 1,000 simulated futures. Half "
                    "turned out better than this, half worse.",
                ),
                (
                    "Amount you need",
                    _money(target),
                    "to live on 80% of today's pay",
                    _target_hint(target, profile),
                ),
            ]
        )
        with st.expander("Where does the target figure come from?"):
            st.markdown(_target_workings(target, profile), unsafe_allow_html=True)

    monte_carlo = projection.get("monte_carlo") or {}
    percentiles = monte_carlo.get("terminal_values_percentiles") or {}
    if not percentiles:
        st.caption("No simulation percentiles were recorded for this run.")
        return

    simulations = monte_carlo.get("n_simulations", 0)
    with ui.panel("Range of outcomes", note="Terminal wealth by percentile"):
        st.plotly_chart(
            charts.monte_carlo_bars(percentiles, target),
            width="stretch",
            key="proj_monte_carlo",
            config=ui.CHART_CONFIG,
        )
        st.caption(
            f"Each bar is one kind of luck across {simulations:,} simulated futures. "
            "Read it as: in the worst 1 in 10 futures you end up at the first bar, "
            "in the middle you end up at the third. Bars above the dashed target "
            "line clear your goal; bars below it fall short. Returns are drawn from a "
            "model fitted to synthetic profiles, so read these as projections "
            "of the model, not forecasts of the market."
        )


# ── 2. Tax summary + 3. Recommendations ───────────────────────────────────────
def _tax_and_recommendations(plan: dict) -> None:
    left, right = st.columns([1, 1])
    with left:
        _tax_summary(plan)
    with right:
        _recommendations(plan)


def _tax_summary(plan: dict) -> None:
    tax = plan.get("tax") or {}
    with ui.panel("Tax summary", note="Current filing year"):
        if not tax:
            st.caption("No tax analysis was returned for this plan.")
            return
        cells = [
            (_money(tax.get("federal_tax")), "Federal tax"),
            (ui._esc(tax.get("effective_rate", "n/a")), "Effective rate"),
            (ui._esc(tax.get("marginal_rate", "n/a")), "Marginal rate"),
            (_money(tax.get("annual_tax_savings")), "Annual tax savings"),
        ]
        blocks = "".join(
            f'<div><div class="po-v">{value}</div>'
            f'<div class="po-l">{ui._esc(label)}</div></div>'
            for value, label in cells
        )
        st.markdown(f'<div class="pogrid">{blocks}</div>', unsafe_allow_html=True)
        st.caption(
            "Effective rate is tax over gross income; marginal rate is the "
            "bracket your next dollar falls in. Savings are the tax deferred by "
            "your retirement contributions."
        )


# Severity words the tools put at the front of each recommendation.
_TONE_WORDS = (("CRITICAL", "bad"), ("CAUTION", "warn"), ("STRONG", "ok"))


def _recommendation_tone(text: str) -> str:
    upper = text.upper()
    for word, tone in _TONE_WORDS:
        if word in upper:
            return tone
    return "ok"


def _clean_recommendation(text: str) -> str:
    """Strip the leading emoji and arrow glyphs the tools prepend."""
    stripped = re.sub(r"^[^0-9A-Za-z$]+", "", str(text)).strip()
    return stripped or str(text).strip()


def _recommendations(plan: dict) -> None:
    recommendations = plan.get("recommendations") or []
    with ui.panel("What to do next", note=f"{len(recommendations)} recommendations"):
        if not recommendations:
            st.caption("The agent did not add any recommendations to this plan.")
            return
        rows = []
        for item in recommendations:
            text = _clean_recommendation(item)
            tone = _recommendation_tone(text)
            mark = {"ok": "✓", "warn": "!", "bad": "✕"}[tone]
            rows.append(
                f'<div class="ckrow {tone}"><span class="mark">{mark}</span>'
                f'<span class="txt">{ui._esc(text)}</span></div>'
            )
        st.markdown(f'<div class="cklist">{"".join(rows)}</div>', unsafe_allow_html=True)


# ── 4. Live what-if sliders ───────────────────────────────────────────────────
def _whatif_seeds(client: dict) -> dict[str, int]:
    """Slider start positions, clamped into the fixed slider ranges."""
    return {
        "wi_contribution": int(
            _clamp(round(_num(client["monthly_contribution"])), 0, _CONTRIB_MAX)
        ),
        "wi_ret_age": int(
            _clamp(
                round(_num(client["retirement_age"], 65)),
                max(_RET_AGE_MIN, int(client["age"]) + 1),
                _RET_AGE_MAX,
            )
        ),
        "wi_savings": int(
            _clamp(round(_num(client["current_savings"])), 0, _SAVINGS_MAX)
        ),
    }


def _reset_whatif(seeds: dict[str, int]) -> None:
    """Re-seed the sliders. A callback, which is the only safe place to do this."""
    for key, value in seeds.items():
        st.session_state[key] = value


def _delta_sentence(baseline: float, adjusted: float) -> str:
    delta = adjusted - baseline
    if abs(delta) < 0.05:
        return "That leaves you level with your current plan."
    direction = "better" if delta > 0 else "worse"
    return (
        f"That is {abs(delta):.1f} percentage points {direction} than your "
        "current plan; for example, 90% to 92% is 2 percentage points."
    )


def _change_note(label: str, base: float, now: float, unit: str) -> str:
    if abs(now - base) < 1e-9:
        return f"{label} unchanged"
    sign = "+" if now > base else "−"
    size = abs(now - base)
    amount = f"${size:,.0f}" if unit == "money" else f"{size:,.0f} year" + ("s" if size != 1 else "")
    return f"{label} {sign}{amount}"


def _what_if(plan: dict, projection: dict, profile: dict) -> None:
    ui.section(
        "Try your own changes",
        eyebrow="Live what-if",
        desc="Move a slider and the plan is re-scored through the same "
             "simulation the agent used. Nothing here touches your saved "
             "profile: it is a sandbox.",
    )

    client = _lean_client(profile)
    seeds = _whatif_seeds(client)
    # Seeded before the widgets exist and only when absent, so a slider's own
    # value can never be overwritten on a later rerun.
    for key, value in seeds.items():
        st.session_state.setdefault(key, value)

    ret_age_floor = max(_RET_AGE_MIN, int(client["age"]) + 1)

    controls, outcome = st.columns([1, 1], gap="large")

    with controls:
        with ui.panel("Your assumptions", note="Sandbox only"):
            st.slider(
                "Monthly contribution",
                min_value=0,
                max_value=_CONTRIB_MAX,
                step=_CONTRIB_STEP,
                format="$%d",
                key="wi_contribution",
                help="What you put away each month, before employer match.",
            )
            st.slider(
                "Retirement age",
                min_value=ret_age_floor,
                max_value=_RET_AGE_MAX,
                step=1,
                key="wi_ret_age",
                help="Every extra year is one more year of compounding and one "
                     "fewer year to fund.",
            )
            st.slider(
                "Current savings",
                min_value=0,
                max_value=_SAVINGS_MAX,
                step=_SAVINGS_STEP,
                format="$%d",
                key="wi_savings",
                help="Everything already invested, including a windfall you "
                     "are considering.",
            )
            st.button(
                "Reset to my plan",
                on_click=_reset_whatif,
                args=(seeds,),
                width="stretch",
            )

    adjusted_inputs = {
        "monthly_contribution": st.session_state.wi_contribution,
        "retirement_age": st.session_state.wi_ret_age,
        "current_savings": st.session_state.wi_savings,
    }

    with st.spinner("Re-running the simulation…"):
        baseline_scored = score_profile(client)
        adjusted_scored = score_profile(client, **adjusted_inputs)

    with outcome:
        if baseline_scored is None or adjusted_scored is None:
            with ui.panel("Your what-if"):
                st.warning(
                    "Choose a retirement age above your current age to score "
                    "this scenario."
                )
            return

        baseline = baseline_scored["success_probability"]
        adjusted = adjusted_scored["success_probability"]

        with ui.panel("Your what-if", note="Chance of hitting your income goal"):
            st.plotly_chart(
                charts.whatif_comparison(baseline, adjusted),
                width="stretch",
                key="proj_whatif",
                config=ui.CHART_CONFIG,
            )
            changes = ", ".join(
                [
                    _change_note("contribution", _num(client["monthly_contribution"]),
                                 _num(adjusted_inputs["monthly_contribution"]), "money"),
                    _change_note("retirement age", _num(client["retirement_age"]),
                                 _num(adjusted_inputs["retirement_age"]), "years"),
                    _change_note("savings", _num(client["current_savings"]),
                                 _num(adjusted_inputs["current_savings"]), "money"),
                ]
            )
            st.markdown(
                f'<div class="card"><div class="po-v">{adjusted:.1f}%</div>'
                f'<div class="po-l">chance of reaching your retirement income '
                f"goal. {ui._esc(_delta_sentence(baseline, adjusted))}</div></div>",
                unsafe_allow_html=True,
            )
            # Dollar signs are escaped: two unescaped "$" on one line make
            # Streamlit read the span between them as LaTeX and render it in
            # italic serif.
            st.caption(
                ui.no_math(
                    f"Total saved by retirement "
                    f"{_money(adjusted_scored['median_portfolio'])}, giving about "
                    f"{_money(adjusted_scored['monthly_income'])} a month to live on. "
                    f"Changes applied: {changes}."
                )
            )

    plan_success = _num(
        (plan.get("retirement") or {}).get("success_probability"),
        _num(projection.get("success_probability")),
    )
    if abs(plan_success - baseline_scored["success_probability"]) >= 0.5:
        st.caption(
            f"Both bars are scored on a freshly derived allocation, so the "
            f"baseline reads {baseline_scored['success_probability']:.1f}% here "
            f"against {plan_success:.1f}% on your plan, which the agent "
            "recalibrated. Compare the two bars with each other, not with the "
            "headline figure."
        )


# ── 5. Suggested moves ────────────────────────────────────────────────────────
_FEASIBILITY = {
    "achieves_target": ("cf", "Achieves target"),
    "partial_improvement": ("cf partial", "Partial improvement"),
}


def _suggested_moves(result: dict, profile: dict, plan: dict, projection: dict) -> None:
    success_now = _num(
        (plan.get("retirement") or {}).get("success_probability"),
        _num(projection.get("success_probability")),
    )
    already_there = success_now >= TARGET_SUCCESS_PCT

    # The framing has to change when the plan already clears the bar. Labelling
    # these "improvements towards 75%" while the plan sits at 98% reads as
    # though something is wrong with it.
    if already_there:
        desc = (
            f"Your plan already clears the {TARGET_SUCCESS_PCT:.0f}% bar at "
            f"{success_now:.1f}%, so nothing here is needed. These are simply the "
            "levers with the most room left, if you want extra margin."
        )
    else:
        desc = (
            "The smallest single change on each lever that would move the plan "
            f"towards a {TARGET_SUCCESS_PCT:.0f}% chance of success."
        )
    ui.section("Suggested moves", eyebrow="Counterfactuals", desc=desc)

    client = _lean_client(profile)
    cache_key = tuple(sorted((k, client[k]) for k in _PIPELINE_FIELDS))
    try:
        with st.spinner("Searching for the smallest changes that would help…"):
            counterfactuals = _cached_counterfactuals(profile, result, cache_key)
    except Exception as error:  # a search failure must not take the tab down
        st.caption(f"Counterfactual search did not complete: {ui._esc(error)}")
        return

    if not counterfactuals:
        # An empty list means two different things, and saying the wrong one
        # would be a lie about the plan's health.
        success = success_now
        if already_there:
            st.success(
                f"Your plan already clears the {TARGET_SUCCESS_PCT:.0f}% target "
                f"at {success:.1f}%, so there is no change to suggest here."
            )
        else:
            st.info(
                "No single change on these levers reached the "
                f"{TARGET_SUCCESS_PCT:.0f}% target on its own. Use the sliders "
                "above to test a combination of changes."
            )
        return

    columns = st.columns(min(len(counterfactuals), 3))
    for index, entry in enumerate(counterfactuals):
        css, tag = _FEASIBILITY.get(entry.get("feasibility", ""), ("cf idea", "Further improvement"))
        if already_there:
            css, tag = "cf idea", "Optional: extra margin"
        improvement = _num(entry.get("improvement"))
        with columns[index % len(columns)]:
            st.markdown(
                f"""
                <div class="{css}">
                    <div class="tag">{ui._esc(tag)}</div>
                    <div class="strat">{ui._esc(entry.get('strategy', 'Change'))}</div>
                    <div class="body">
                        Change: <strong>{ui._esc(entry.get('change_display', 'n/a'))}</strong><br>
                        Chance of success: {_num(entry.get('original_success')):.1f}% to
                        <strong>{_num(entry.get('new_success')):.1f}%</strong>
                        <span class="delta">{improvement:+.1f} points</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.caption(
        "A counterfactual answers \"what would have to change for a different "
        "outcome\". Each card alters one input, leaves everything else alone, and "
        "re-runs the full 1,000-future simulation, so the figures are directly "
        "comparable with the sliders above. Method after Mothilal et al. (2020)."
    )

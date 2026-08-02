"""
Compliance tab: symbolic rule engine + Reject & Recalibrate loop
================================================================
Two things are on this page, in the order a compliance officer reads them.

1. The symbolic rule engine report. Eleven rules codified from MiFID II, the
   EU AI Act, GDPR, SEBI and ECOA are evaluated deterministically against every
   plan. Rows are ordered FAIL, then WARNING, then PASS. The old app dumped
   them in rule-id order, which buried the exceptions among the passes. Each
   block is labelled `hard` (blocking) or `soft` (advisory).

2. The Reject & Recalibrate loop, which is the PCA-MSE contribution and was at
   the very bottom of the old page. When the rule engine rejects a portfolio the
   agent corrects it and re-validates, within a bounded attempt budget. The
   replay here shows the equity allocation moving toward compliance across
   attempts, so the correction is visible rather than asserted.

Nothing is recomputed; every figure is read from the agent result.
"""

from __future__ import annotations

import json

import plotly.graph_objects as go
import streamlit as st

from src.app import runner, session, theme, ui
from src.config import SYNTHETIC_DATA_DIR

# FAIL first, then WARNING, then PASS: exceptions belong at the top.
_VERDICT_ORDER = {"FAIL": 0, "WARNING": 1, "PASS": 2}
# Within a verdict, blocking rules before advisory ones.
_SEVERITY_ORDER = {"hard": 0, "soft": 1}

_VERDICT_LABEL = {"FAIL": "Failed", "WARNING": "Warnings", "PASS": "Passed"}
_VERDICT_TONE = {"FAIL": "bad", "WARNING": "warn", "PASS": "ok"}

_SEVERITY_LABEL = {"hard": "Blocking", "soft": "Advisory"}
_SEVERITY_NOTE = {
    "hard": "a breach stops the plan and forces a recalibration",
    "soft": "a breach is recorded and surfaced, but does not block the plan",
}


def render(result: dict, profile: dict) -> None:
    report = result.get("compliance_report") or {}
    trace = result.get("symbolic_trace") or []

    _scenarios()
    _rule_engine(report, trace)
    _recalibration(result, report)


# ── 0. Stress-test scenarios ──────────────────────────────────────────────────
@st.cache_data
def load_scenarios() -> list[dict]:
    """Clients chosen so the model's first proposal breaks a specific rule."""
    try:
        path = SYNTHETIC_DATA_DIR / "compliance_scenarios.json"
        with open(path) as handle:
            return json.load(handle).get("scenarios", [])
    except (OSError, json.JSONDecodeError):
        return []


def _apply_scenario(scenario: dict) -> None:
    """on_click handler. Writes inputs here, defers the run to the page body.

    Widget-bound state may only be written from a callback (see session.py), and
    the agent run must not happen inside one, so the two are split across the
    rerun boundary.
    """
    session.apply_values(scenario.get("profile", {}))
    st.session_state.ss_persona = "Custom Input"
    st.session_state._pending_scenario = scenario.get("label", "scenario")
    session.save()


def _scenarios() -> None:
    """Load a client that deliberately breaks a rule, and watch what happens.

    A compliance engine that has only ever been shown compliant clients has not
    been demonstrated. These four make the engine visibly do its job, including
    one control that passes everything.
    """
    scenarios = load_scenarios()
    if not scenarios:
        return

    pending = st.session_state.pop("_pending_scenario", None)
    if pending:
        runner.generate()
        st.success(
            f"Loaded **{pending}** and re-ran the full pipeline. The results "
            f"above and below are for this client.",
            icon=":material/science:",
        )

    with st.expander("Test the rule engine with a deliberately non-compliant client"):
        st.caption(
            "Each of these is a real client profile chosen so the model's first "
            "proposed portfolio breaks a particular rule. Loading one re-runs the "
            "whole pipeline, so you can watch the engine catch it and the agent "
            "correct it. Your own details are replaced, so reload yourself from the "
            "saved-clients list on the Client profile page afterwards."
        )
        for scenario in scenarios:
            _scenario_card(scenario)


def _scenario_card(scenario: dict) -> None:
    breaks = scenario.get("breaks")
    severity = scenario.get("severity")
    observed = scenario.get("observed", {}) or {}

    if breaks and severity == "hard":
        badge = ui.pill(f"breaks {breaks} (blocking)", "bad")
    elif breaks:
        badge = ui.pill(f"breaks {breaks} (advisory)", "warn")
    else:
        badge = ui.pill("passes all 11", "ok")

    text, button = st.columns([4, 1])
    with text:
        st.markdown(
            f"{badge} &nbsp;<strong>{ui._esc(scenario.get('label', ''))}</strong>"
            f'<p class="po-l" style="margin:0.3rem 0 0">'
            f"{ui._esc(scenario.get('story', ''))}</p>"
            f'<p class="hint">{ui._esc(scenario.get("demonstrates", ""))}</p>',
            unsafe_allow_html=True,
        )
        recals = observed.get("recalibrations")
        if observed:
            st.caption(
                ui.no_math(
                    f"Recorded on a real run: first proposal "
                    f"{observed.get('first_proposal_equity_pct', 'n/a')}% equity, "
                    f"{recals} recalibration{'' if recals == 1 else 's'}, "
                    f"final {observed.get('final_equity_pct', 'n/a')}% equity, "
                    f"{observed.get('final_verdict', 'n/a')}."
                )
            )
    with button:
        st.button(
            "Load",
            key=f"scen_{scenario.get('id')}",
            on_click=_apply_scenario,
            args=(scenario,),
            width="stretch",
        )
    st.markdown("---")


# ── 1. Symbolic rule engine ───────────────────────────────────────────────────
def _rule_engine(report: dict, trace: list[dict]) -> None:
    ui.section(
        "Symbolic rule engine",
        eyebrow="Compliance",
        desc="Eleven rules codified from <strong>MiFID II</strong>, the "
             "<strong>EU AI Act</strong>, <strong>GDPR</strong>, <strong>SEBI</strong> "
             "and <strong>ECOA</strong> are checked deterministically on every plan. "
             "These are not model outputs and not prompts: each rule is an explicit "
             "condition with a regulatory citation, evaluated the same way every "
             "time, so the verdict is reproducible and auditable.",
    )

    if not trace and not report:
        st.info("No compliance report was returned with this plan.")
        return

    _summary_strip(report, trace)

    if not trace:
        st.caption("The report carried no rule-by-rule trace, so only the totals are shown.")
        return

    ordered = sorted(
        trace,
        key=lambda entry: (
            _VERDICT_ORDER.get(entry.get("verdict"), 1),
            _SEVERITY_ORDER.get(entry.get("severity"), 1),
            str(entry.get("rule_id", "")),
        ),
    )

    with ui.panel("Rule-by-rule detail", note=f"{len(ordered)} rules, exceptions first"):
        current: tuple | None = None
        for entry in ordered:
            verdict = entry.get("verdict", "WARNING")
            severity = entry.get("severity", "soft")
            group = (verdict, severity)
            if group != current:
                current = group
                count = sum(
                    1
                    for candidate in ordered
                    if candidate.get("verdict", "WARNING") == verdict
                    and candidate.get("severity", "soft") == severity
                )
                _group_label(verdict, severity, count)
            ui.rule_row(entry)


def _group_label(verdict: str, severity: str, count: int) -> None:
    """Pill-led divider announcing the verdict and severity of the rows below."""
    verdict_pill = ui.pill(
        _VERDICT_LABEL.get(verdict, verdict),
        _VERDICT_TONE.get(verdict, "info"),
    )
    severity_pill = ui.pill(
        _SEVERITY_LABEL.get(severity, severity),
        "bad" if severity == "hard" else "info",
    )
    note = _SEVERITY_NOTE.get(severity, "")
    st.markdown(
        f'<div style="margin:1rem 0 0.5rem;">{verdict_pill} {severity_pill}'
        f'<span class="po-l" style="display:inline;margin-left:0.5rem;">'
        f'{count} rule{"s" if count != 1 else ""}: {ui._esc(note)}</span></div>',
        unsafe_allow_html=True,
    )


def _summary_strip(report: dict, trace: list[dict]) -> None:
    """Totals plus the overall verdict. Counted from the trace when present."""
    if trace:
        total = len(trace)
        passed = sum(1 for entry in trace if entry.get("verdict") == "PASS")
        failed = sum(1 for entry in trace if entry.get("verdict") == "FAIL")
        warned = sum(1 for entry in trace if entry.get("verdict") == "WARNING")
        blocking = sum(
            1
            for entry in trace
            if entry.get("severity") == "hard" and entry.get("verdict") == "FAIL"
        )
    else:
        total = report.get("total_rules_evaluated", 0) or 0
        passed = report.get("rules_passed", 0) or 0
        failed = report.get("rules_failed", 0) or 0
        warned = report.get("rules_warned", 0) or 0
        blocking = failed

    verdict = str(report.get("overall_verdict", "UNKNOWN") or "UNKNOWN")
    upper = verdict.upper()
    if upper == "COMPLIANT":
        verdict_tone = "green"
    elif "WARN" in upper:
        verdict_tone = "amber"
    else:
        verdict_tone = "red"

    # Only the verdict is a judgement, so only the verdict gets colour and a
    # card. The four counts are descriptive, so they sit in a flat strip.
    # Previously all five were accent-barred tiles directly beneath the five
    # global KPIs, ten cards competing before a single rule was visible.
    verdict_col, counts_col = st.columns([1, 3], gap="medium")
    with verdict_col:
        ui.kpi(
            "Verdict",
            verdict.replace("_", " ").title(),
            sub="Rule engine ruling",
            tone=verdict_tone,
            icon="⚖",
            small=True,
        )
    with counts_col:
        ui.stat_strip(
            [
                ("Evaluated", str(total), "every rule, every run"),
                ("Passed", str(passed), _share(passed, total) or "n/a"),
                ("Failed", str(failed), f"{blocking} blocking" if failed else "none"),
                ("Warnings", str(warned), "advisory only" if warned else "none"),
            ]
        )

    article_13 = report.get("eu_ai_act_article_13")
    if article_13:
        satisfied = str(article_13).upper() in {"SATISFIED", "PASS", "COMPLIANT"}
        st.markdown(
            f'<div style="margin:0.85rem 0 0.2rem;">'
            f'{ui.pill(f"EU AI Act Art. 13: {article_13}", "ok" if satisfied else "bad")}'
            f'<span class="po-l" style="display:inline;margin-left:0.5rem;">'
            f'Transparency obligation for high-risk AI systems: the plan ships with a '
            f'machine-readable explanation of how it was reached.</span></div>',
            unsafe_allow_html=True,
        )


def _share(part: int, total: int) -> str:
    if not total:
        return ""
    return f"{part / total * 100:.0f}% of {total}"


# ── 2. Reject & Recalibrate loop ──────────────────────────────────────────────
def _recalibration(result: dict, report: dict) -> None:
    count = result.get("recalibration_count", 0) or 0
    budget = result.get("max_recalibrations", 3) or 3
    history = result.get("recalibration_history") or []
    verdict = str(report.get("overall_verdict", "UNKNOWN") or "UNKNOWN")

    ui.section(
        "Reject and recalibrate",
        eyebrow="PCA-MSE feedback loop",
        desc="A rule engine that only reports violations leaves the client with a "
             "non-compliant plan. This one rejects it. When a hard rule fails, the "
             "portfolio is sent back to the agent, corrected, and re-validated, "
             "repeatedly, within a bounded attempt budget so the loop cannot spin. "
             "Every attempt is recorded below, which is what makes the correction "
             "auditable rather than invisible.",
    )

    # Descriptive counts, so no cards and no colour. The verdict already
    # carries the judgement in the strip above.
    ui.stat_strip(
        [
            ("Recalibration loops", str(count), "corrections the engine forced"),
            ("Final verdict", verdict.replace("_", " ").title(), "after the loop settled"),
            ("Safety budget", f"{count} / {budget}", "attempts before escalation"),
        ]
    )

    if not history:
        _no_recalibration_state(count, budget, verdict)
        return

    _progression(history)

    with ui.panel("Attempt replay", note=f"{len(history)} recorded"):
        for entry in history:
            _recal_row(entry)


def _no_recalibration_state(count: int, budget: int, verdict: str) -> None:
    """Explain the quiet case rather than hiding the section."""
    with ui.panel("No correction was needed"):
        if count:
            st.markdown(
                f"The engine ran **{count}** recalibration "
                f"{'loop' if count == 1 else 'loops'} on this plan, but the "
                "per-attempt history was not recorded, so there is nothing to replay."
            )
            return
        st.markdown(
            "The first portfolio the agent proposed passed every rule, so the loop "
            "never engaged. Nothing here was corrected after the fact. The plan you "
            f"are looking at is the original one, and its verdict is "
            f"**{verdict.replace('_', ' ').title()}**."
        )
        st.markdown(
            f"Had a hard rule failed (an equity weight above the age-and-risk "
            f"ceiling, say), the portfolio would have been rejected and returned to "
            f"the agent for correction, then re-validated, for up to **{budget}** "
            "attempts. Each of those attempts would appear here with the rules it "
            "violated and the allocation it tried."
        )


def _equity_pct(entry: dict) -> float | None:
    snapshot = entry.get("portfolio_snapshot") or {}
    if not snapshot:
        return None
    equity = (snapshot.get("us_stocks") or 0) + (snapshot.get("intl_stocks") or 0)
    return equity * 100


def _recal_row(entry: dict) -> None:
    attempt = entry.get("attempt", "?")
    verdict = str(entry.get("verdict", "") or "")
    violations = [str(item) for item in (entry.get("violations") or [])]
    violated = ", ".join(violations) if violations else "none recorded"
    rejected = "REJECTED" in verdict.upper()

    equity = _equity_pct(entry)
    equity_html = ""
    if equity is not None:
        equity_html = (
            f'<span class="vi" style="display:block;margin-top:0.3rem;">'
            f"Portfolio tried: {equity:.1f}% equity</span>"
        )
    verdict_html = (
        f'<span class="vd">{ui._esc(verdict)}</span>' if verdict else ""
    )

    st.markdown(
        f"""
        <div class="recal{'' if rejected else ' ok'}">
            <span class="at">Attempt {ui._esc(attempt)}</span>
            <span class="vi" style="margin-left:0.5rem;">Violated: {ui._esc(violated)}</span>
            {verdict_html}
            {equity_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _progression(history: list[dict]) -> None:
    """Show the equity weight moving across attempts: the correction, made visible."""
    points = [
        (entry.get("attempt", index + 1), _equity_pct(entry))
        for index, entry in enumerate(history)
    ]
    points = [(attempt, value) for attempt, value in points if value is not None]
    if len(points) < 2:
        return

    first = points[0][1]
    last = points[-1][1]

    with ui.panel("How the portfolio moved", note="equity weight per attempt"):
        left, right = st.columns([1, 2.2])
        with left:
            st.metric(
                "Equity weight after correction",
                f"{last:.1f}%",
                delta=f"{last - first:+.1f} pts",
                delta_color="off",
            )
            st.caption(
                f"Started at {first:.1f}% equity on attempt {points[0][0]} "
                f"and settled at {last:.1f}% after "
                f"{len(points) - 1} correction{'s' if len(points) > 2 else ''}."
            )
        with right:
            st.plotly_chart(
                _progression_chart(points),
                width="stretch",
                config=ui.CHART_CONFIG,
            )


def _progression_chart(points: list[tuple]) -> go.Figure:
    labels = [f"Attempt {attempt}" for attempt, _ in points]
    values = [value for _, value in points]
    span = max(values) - min(values)
    pad = max(span * 0.45, 3.0)

    fig = go.Figure(
        go.Scatter(
            x=labels,
            y=values,
            mode="lines+markers+text",
            line={"color": theme.NAVY, "width": 2},
            marker={
                "size": 11,
                "color": [theme.NAVY] * (len(values) - 1) + [theme.GREEN],
                "line": {"color": theme.SURFACE, "width": 2},
            },
            text=[f"{value:.1f}%" for value in values],
            textposition="top center",
            textfont={"size": 11, "color": theme.MUTED},
            hovertemplate="<b>%{x}</b><br>%{y:.1f}% equity<extra></extra>",
        )
    )
    fig.update_layout(
        **theme.plotly_layout(
            height=210,
            margin={"t": 30, "b": 30, "l": 40, "r": 20},
            showlegend=False,
            yaxis={
                "title": {"text": "Equity weight", "font": {"size": 11}},
                "range": [min(values) - pad, max(values) + pad],
                "ticksuffix": "%",
            },
            xaxis={"gridcolor": "rgba(0,0,0,0)"},
        )
    )
    return fig

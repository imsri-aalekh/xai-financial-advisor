"""
Explainability tab: the dual-layer core of PCA-MSE
==================================================
One decision, narrated twice. Layer 1 (the Educator) answers "what does this
mean for me" in the client's own register; Layer 2 (the Auditor) answers "show
me the record" with a deterministic, regulation-mapped, hash-sealed log. The
attribution chart above them shows which factors moved the risk score, and the
reasoning trace below shows the ReAct steps that produced the plan.

Everything on this page is read from the agent result. Nothing is recomputed
except the SHAP decomposition, which is a pure function of `risk_assessment`.
Agent and LLM text is escaped before it enters any HTML block.
"""

from __future__ import annotations

import json

import streamlit as st

from src.app import charts, session, ui
from src.xai.auditor import format_auditor_summary
from src.xai.educator import generate_educator_explanation
from src.xai.shap_explainer import compute_risk_shap_values


def render(result: dict, profile: dict) -> None:
    ui.section(
        "How this plan was reached",
        eyebrow="Explainability",
        desc="Every figure on this page can be traced back to a reason. Below you "
             "will find what moved your risk score, the same plan written twice "
             "(once in plain language for you, once as a formal record for a "
             "compliance officer), and the full list of steps the system took to "
             "reach its answer.",
    )

    _attribution(result)
    st.markdown("")
    _dual_layer(result, profile)


# ── 1. Risk attribution ───────────────────────────────────────────────────────
def _attribution(result: dict) -> None:
    """Additive decomposition of the composite risk score."""
    risk = result.get("risk_assessment")
    if not risk:
        st.info(
            "No risk assessment was returned for this run, so there is nothing to "
            "attribute. Generate the plan again to produce one."
        )
        return

    try:
        shap = compute_risk_shap_values(risk)
    except Exception as exc:  # attribution must never take the page down
        st.info(f"The risk attribution could not be computed for this run ({exc}).")
        return

    features = shap.get("sorted_features") or []
    if not features:
        st.info("The risk model returned no per-factor contributions for this run.")
        return

    base = _number(shap.get("base_value"))
    predicted = _number(shap.get("predicted_value", risk.get("composite_score")))

    with ui.panel(
        "What drove your risk score",
        note=str(risk.get("risk_category", "")),
    ):
        if base is not None and predicted is not None:
            st.markdown(
                f'<p class="num">Every profile starts from a neutral baseline of '
                f"<strong>{base:.0f}</strong>. The six factors below move it, and "
                f"they sum exactly to your score of <strong>{predicted:.1f}</strong> "
                f"out of 100.</p>",
                unsafe_allow_html=True,
            )

        st.plotly_chart(charts.shap_bars(features), config=ui.CHART_CONFIG)

        st.markdown(
            '<p>Green bars are reasons the score went <strong>up</strong>: you can '
            'afford to take more risk, usually because retirement is far away or you '
            'said you are comfortable with risk. Navy bars are reasons it went '
            '<strong>down</strong>: less investing experience, or debt relative to '
            'income. The longer the bar, the more points that reason moved the score.'
            '</p>',
            unsafe_allow_html=True,
        )
        st.caption(
            "Why this matters: the score is not a black box. Start at 50, add and "
            "subtract the bars above, and you land exactly on the final number, so "
            "every point is traceable to a reason. Technical note for the record: "
            "this is exact additive attribution over the six-factor weighted model, "
            "not TreeSHAP over the gradient-boosting model."
        )


# ── 2. The dual layer ─────────────────────────────────────────────────────────
def _dual_layer(result: dict, profile: dict) -> None:
    investor, officer = st.tabs(["For you", "For a compliance officer"])
    with investor:
        _educator(result, profile)
    with officer:
        _auditor(result, profile)


@st.cache_data(show_spinner=False, max_entries=32)
def _narrate(_result: dict, _profile: dict, level: int, cache_key: str) -> str | None:
    """Re-narrate the existing plan at a different reading level.

    Only the Educator step re-runs. The risk model, the allocation, the Monte
    Carlo and the compliance pass are all untouched. The plan is identical, and
    only the words describing it change. Re-running the whole agent to reword a
    paragraph would take seconds and, because the simulation is stochastic,
    would also move the numbers, making it look as though changing the reading
    level changed the advice.

    `_result` and `_profile` are underscore-prefixed so Streamlit does not hash
    them; `cache_key` carries the identity.
    """
    try:
        return generate_educator_explanation(
            client={**_profile, "literacy_level": level},
            portfolio=_result.get("portfolio_allocation") or {},
            risk_assessment=_result.get("risk_assessment") or {},
            symbolic_trace=_result.get("symbolic_trace") or [],
            compliance_report=_result.get("compliance_report") or {},
            retirement_projection=_result.get("retirement_projection") or {},
        )
    except Exception:
        return None


def _educator(result: dict, profile: dict) -> None:
    """Layer 1: narration pitched at the client's chosen reading level."""
    default_level = profile.get("literacy_level", 3)
    if default_level not in session.LITERACY_LABELS:
        default_level = 3
    st.session_state.setdefault("ex_literacy", default_level)

    st.radio(
        "Explain this to me as:",
        options=list(session.LITERACY_LABELS),
        format_func=lambda n: f"{session.LITERACY_LABELS[n]}",
        horizontal=True,
        key="ex_literacy",
        help="Rewrites the explanation below at a different level of detail. "
             "The plan itself does not change, only the words.",
    )
    level = st.session_state.ex_literacy

    text = result.get("educator_explanation")
    if level != default_level:
        key = f"{profile.get('id', '')}-{profile.get('name', '')}-{level}"
        with st.spinner("Rewriting the explanation…"):
            rewritten = _narrate(result, profile, level, key)
        if rewritten:
            text = rewritten
            st.caption(
                f"Rewritten at the {session.LITERACY_LABELS[level].lower()} level. "
                f"Same plan, same numbers; only the wording changed."
            )
        else:
            st.caption(
                "Could not rewrite at that level, so the original explanation is "
                "shown. The language model may be unavailable."
            )

    if not text or not str(text).strip():
        st.info(
            "The plain-language explanation is missing for this run. It is written "
            "in the final agent step, so an interrupted run can leave it empty."
        )
        return

    st.markdown(f'<div class="educator">{_html_text(text)}</div>', unsafe_allow_html=True)


def _auditor(result: dict, profile: dict) -> None:
    """Layer 2: deterministic, machine-readable, regulation-mapped log."""
    log = result.get("auditor_log") or []
    if not log:
        st.info(
            "No audit log was produced for this run. The log is assembled after "
            "compliance validation, so it is empty if the run stopped earlier."
        )
        return

    st.markdown(
        f'<p>{ui.pill("deterministic record", "info")} Every entry is generated by '
        "rule, not by a language model, and each is mapped to the regulation it "
        "satisfies: EU AI Act Article 13, GDPR Article 22, MiFID II suitability.</p>",
        unsafe_allow_html=True,
    )

    try:
        summary = format_auditor_summary(log)
    except Exception as exc:
        summary = ""
        st.info(f"The audit summary could not be formatted for this run ({exc}).")

    if summary:
        st.markdown(f'<div class="auditor">{_html_text(summary)}</div>', unsafe_allow_html=True)

    digest = _integrity_hash(log)
    if digest:
        st.caption(
            f"Integrity hash (SHA-256): {digest[:32]}…, computed over every "
            f"preceding entry. Any edit to the log invalidates it."
        )

    with st.expander(f"Raw audit log: {len(log)} entries, JSON"):
        payload = json.dumps(log, indent=2, default=str)
        st.code(payload, language="json")
        client_id = profile.get("id") or "client"
        st.download_button(
            "Download audit log",
            data=payload,
            file_name=f"audit_log_{client_id}.json",
            mime="application/json",
            key="explain_download_audit",
        )


def _integrity_hash(log: list) -> str:
    """The SHA-256 seal, if the auditor appended its integrity entry."""
    for entry in reversed(log):
        if isinstance(entry, dict) and entry.get("sha256_hash"):
            return str(entry["sha256_hash"])
    return ""


def render_trace(result: dict) -> None:
    """The step-by-step trace, rendered on the Overview tab.

    Kept as its own entry point so the first page can show how the answer was
    reached without the client having to go looking for it.
    """
    _reasoning_trace(result)


# ── 3. Reasoning trace ────────────────────────────────────────────────────────
_TRACE_PARTS = (("thought", "th", "Thought"), ("action", "ac", "Action"),
                ("observation", "ob", "Observation"))


def _reasoning_trace(result: dict) -> None:
    trace = result.get("reasoning_trace") or []
    with st.expander("How the agent reasoned, step by step"):
        if not trace:
            st.info(
                "No reasoning trace was recorded for this run. Each agent step "
                "appends to it as the plan is built."
            )
            return

        st.caption(
            "Each step follows the ReAct pattern: a thought, the action it led to, "
            "and what came back. Violet steps are the PCA-MSE extensions this "
            "dissertation adds: symbolic validation and dual-layer explanation."
        )
        for step in trace:
            if not isinstance(step, dict):
                continue
            name = str(step.get("name", "Step"))
            is_pca = "PCA" in name
            badge = f" {ui.pill('PCA-MSE', 'pca')}" if is_pca else ""
            body = "".join(
                f'<p><span class="{css}"><strong>{word}:</strong> '
                f"{_html_text(step[key])}</span></p>"
                for key, css, word in _TRACE_PARTS
                if step.get(key)
            )
            st.markdown(
                f'<div class="step{" pca" if is_pca else ""}">'
                f'<div class="hd">Step {ui._esc(step.get("step", "n/a"))} '
                f"· {ui._esc(name)}{badge}</div>"
                f"{body}</div>",
                unsafe_allow_html=True,
            )


# ── Helpers ───────────────────────────────────────────────────────────────────
def _html_text(value) -> str:
    """Escape agent/LLM text, then restore line breaks as markup."""
    return ui._esc(value).replace("\n", "<br>")


def _number(value) -> float | None:
    """Coerce to float, or None if the field is missing or not numeric."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

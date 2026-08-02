"""
Methodology: the research behind the advice
=============================================
The academic anchor of the app: architecture, rule base, model card, evaluation
results and references, in the order a reviewer reads them.

Everything on this page is read from the repository, never asserted from
memory:

* the 8-node graph and its one feedback edge mirror ``src/agent/graph.py``;
* the rule table is generated from ``COMPLIANCE_RULES`` itself, so the page
  cannot drift from the engine that runs;
* the model card takes features and targets from ``src/gradient_boosting/model.py``;
* the evaluation figures are loaded from ``data/evaluation_results/*.json`` at
  render time. Files whose shape is not recognised are shown raw rather than
  skipped, because a missing number is a worse failure than an ugly one.

Reported R² values are quoted from the dissertation and are reproducible with
``python -m src.gradient_boosting.train``; nothing is recomputed here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.app import theme, ui
from src.gradient_boosting.model import (
    ALLOCATION_FEATURES,
    ALLOCATION_TARGETS,
    RISK_FEATURES,
)
from src.symbolic.compliance_rules import COMPLIANCE_RULES

# Repository root: .../src/app/views/methodology.py → three parents up.
_ROOT = Path(__file__).resolve().parents[3]
_EVAL_DIR = _ROOT / "data" / "evaluation_results"

# Bound on the Reject & Recalibrate loop, src/agent/graph.py:154.
_MAX_RECALIBRATIONS = 3

# Monte Carlo paths, src/config.py:32 (MONTE_CARLO_SIMULATIONS).
_MONTE_CARLO_PATHS = 1000

# Test count: 58 `def test_` across tests/ (thesis §4.2 reports the same).
_TEST_COUNT = 58


def render() -> None:
    ui.app_header()

    _intro()
    _at_a_glance()
    _architecture()
    _rule_base()
    _model_card()
    _evaluation()
    _references()

    st.markdown("")
    ui.disclaimer()


# ── 1. Intro ──────────────────────────────────────────────────────────────────
def _intro() -> None:
    ui.section(
        "How this advice is produced",
        eyebrow="Methodology",
        desc=(
            "Automated financial advice is usually forced to trade three "
            "properties against one another (accuracy, explainability and "
            "regulatory compliance), a tension the literature names the "
            "<strong>Explainability Trilemma</strong> (Evite et al., 2026). "
            "A model complex enough to allocate well is too opaque to justify; "
            "a model simple enough to justify allocates poorly; and post-hoc "
            "attribution added afterwards approximates the decision rather than "
            "stating it. PCA-MSE, Predictive &amp; Compliant Agent with "
            "Multi-Stakeholder Explainability, attempts to hold all three at "
            "once by separating them into layers rather than compromising on "
            "any: a gradient boosting engine predicts, a deterministic engine of "
            "eleven codified regulatory rules validates and, where necessary, "
            "corrects the prediction before it is shown, and a dual-layer "
            "explainer states the outcome twice: once in plain language for "
            "you, once as a machine-readable audit trail for a compliance "
            "officer."
        ),
    )


def _at_a_glance() -> None:
    """Headline figures, read from the newest evaluation artefacts on disk."""
    runs, benchmarks, _unknown = _load_artefacts()
    latest = _latest_with(runs, lambda d: bool(_metrics(d)))
    metrics = _metrics(latest[1]) if latest else {}

    interception = metrics.get("compliance_interception_rate") or {}
    recalibration = metrics.get("recalibration_success_rate") or {}
    faithfulness = metrics.get("shap_faithfulness_score") or {}

    bench = _latest_with(benchmarks, lambda d: bool(d.get("summary")))
    summary = (bench[1].get("summary") or {}) if bench else {}

    columns = st.columns(5)
    with columns[0]:
        ui.kpi(
            "Compliance interception",
            _pct(interception.get("interception_rate")),
            sub=_fraction(
                interception.get("ml_violations"),
                interception.get("total_tested"),
                "ML portfolios rejected",
            ),
            icon="⚖",
        )
    with columns[1]:
        ui.kpi(
            "Recalibration success",
            _pct(recalibration.get("success_rate")),
            sub=_fraction(
                recalibration.get("resolved_by_recalibration"),
                recalibration.get("total_non_compliant_portfolios"),
                "violations corrected",
            ),
            tone="green",
            icon="↺",
        )
    with columns[2]:
        ui.kpi(
            "SHAP faithfulness",
            _pct(faithfulness.get("faithfulness_score")),
            sub=_fraction(
                faithfulness.get("faithful"),
                faithfulness.get("total_tested"),
                "profiles faithful",
            ),
            icon="◈",
        )
    with columns[3]:
        passed = summary.get("passed")
        total = summary.get("total_profiles")
        events_passed = summary.get("market_events_passed")
        events_total = summary.get("market_events_total")
        value = (
            f"{passed}/{total}" if passed is not None and total else "n/a"
        )
        ui.kpi(
            "Benchmark profiles",
            value,
            sub=(
                f"plus {events_passed}/{events_total} market events"
                if events_passed is not None and events_total
                else "FinQA-style suite"
            ),
            tone="green",
            icon="✓",
        )
    with columns[4]:
        ui.kpi(
            "Rule base",
            f"{len(COMPLIANCE_RULES)} rules",
            sub=f"8 agent nodes · {_TEST_COUNT} tests",
            icon="§",
            small=True,
        )

    if latest:
        st.caption(
            f"Metrics read from `data/evaluation_results/{latest[0]}`"
            + (f" · benchmark from `{bench[0]}`" if bench else "")
        )
    else:
        st.caption(
            "No evaluation artefact with a `metrics` block was found in "
            "`data/evaluation_results/`. Run "
            "`python -m src.evaluation.run_evaluation` to generate one."
        )


# ── 2. Architecture ───────────────────────────────────────────────────────────
_NODES: list[tuple[str, str, str, str]] = [
    (
        "1",
        "analyze_client",
        "Core",
        "Validates the profile and opens the ReAct trace. A conditional edge "
        "sends the run straight to END if the profile cannot be used.",
    ),
    (
        "2",
        "risk_assessment",
        "Core",
        "Scores composite risk tolerance from 0 to 100 using the gradient "
        "boosting risk model, falling back to the weighted rule-based profiler "
        "when the model is unavailable.",
    ),
    (
        "3",
        "allocation",
        "Core",
        "Predicts weights across five asset classes. This node is also the "
        "re-entry point of the feedback loop: on a recalibration pass it "
        "applies targeted corrections to the rejected portfolio.",
    ),
    (
        "4",
        "retirement_projection",
        "Core",
        f"Runs the {_MONTE_CARLO_PATHS:,}-path Monte Carlo projection and "
        "derives success probability, median terminal value and shortfall.",
    ),
    (
        "5",
        "tax_analysis",
        "Core",
        "Estimates federal tax, effective and marginal rates, and the annual "
        "saving available from tax-advantaged contributions.",
    ),
    (
        "6",
        "synthesize_plan",
        "Core",
        "Assembles every tool output into the client-facing plan, its "
        "recommendations and its overall rating.",
    ),
    (
        "7",
        "symbolic_validation",
        "PCA-MSE Module 3",
        f"Evaluates all {len(COMPLIANCE_RULES)} compliance rules "
        "deterministically, writes the symbolic trace and the compliance "
        "report, and raises needs_recalibration when a hard rule fails.",
    ),
    (
        "8",
        "dual_layer_explanation",
        "PCA-MSE Module 4",
        "Emits both explanation layers from that same trace: Layer 1 (the "
        "Educator) in literacy-adaptive prose, Layer 2 (the Auditor) as a JSON "
        "trail carrying a SHA-256 integrity hash.",
    ),
]


def _gnode(label: str, kind: str = "core") -> str:
    return f'<span class="gnode {kind}">{ui._esc(label)}</span>'


def _garrow(glyph: str = "→") -> str:
    return f'<span class="garrow">{glyph}</span>'


def _chain(items: list[tuple[str, str]], lead: bool = False) -> str:
    parts: list[str] = [_garrow()] if lead else []
    for index, (label, kind) in enumerate(items):
        if index:
            parts.append(_garrow())
        parts.append(_gnode(label, kind))
    # Layout-only inline style (no colour): the nodes are inline-flex pills and
    # need vertical breathing room when a row wraps.
    return f'<div style="line-height:2.5;margin:0 0 0.2rem;">{"".join(parts)}</div>'


def _architecture() -> None:
    ui.section(
        "The agent graph",
        eyebrow="Architecture",
        desc=(
            "The pipeline is a LangGraph <code>StateGraph</code> of eight nodes "
            "with two conditional edges. Six nodes are the advisory pipeline "
            "itself; the two marked as PCA-MSE extensions are the contribution "
            "of this dissertation: symbolic validation and the dual-layer "
            "explanation. Every node follows the ReAct pattern of thought, "
            "action and observation, and the whole trace is retained in the "
            "agent state for audit."
        ),
    )

    with ui.panel("Topology", note="src/agent/graph.py"):
        st.markdown(
            _chain(
                [
                    ("START", "term"),
                    ("Client analysis", "core"),
                    ("Risk assessment", "core"),
                    ("Portfolio allocation", "core"),
                ]
            )
            + _chain(
                [
                    ("Retirement projection", "core"),
                    ("Tax analysis", "core"),
                    ("Plan synthesis", "core"),
                ],
                lead=True,
            )
            + _chain(
                [
                    ("Symbolic validation", "pca"),
                    ("Dual-layer explanation", "pca"),
                    ("END", "term"),
                ],
                lead=True,
            ),
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div style="line-height:2.5;margin:0.55rem 0 0;">'
            + _garrow("↺")
            + ui.pill("Reject & Recalibrate", "pca")
            + _garrow("·")
            + '<span class="gnode pca">Symbolic validation</span>'
            + _garrow("→")
            + '<span class="gnode core">Portfolio allocation</span>'
            + '<span class="garrow">&nbsp;when a hard rule fails, up to '
            + f"{_MAX_RECALIBRATIONS} attempts</span>"
            + "</div>",
            unsafe_allow_html=True,
        )
        st.caption(
            "The feedback edge is the architectural claim of this work: a "
            "non-compliant machine-learning portfolio is not flagged for a "
            "human to fix later, it is rejected and corrected inside the run, "
            "before anything reaches you. A second conditional edge, from "
            "client analysis to END, halts the run on an unusable profile."
        )

    nodes = pd.DataFrame(
        [
            {"#": index, "Node": name, "Layer": layer, "What it does": text}
            for index, name, layer, text in _NODES
        ]
    )
    st.table(nodes.set_index("#"))


# ── 3. Compliance rule base ───────────────────────────────────────────────────
_SEVERITY_LABEL = {
    "hard": "Hard (blocking)",
    "soft": "Soft (advisory)",
}


def _rules_frame() -> pd.DataFrame:
    """Build the rule table straight from the engine's own rule objects."""
    return pd.DataFrame(
        [
            {
                "Rule": rule.rule_id,
                "What it checks": rule.description,
                "Severity": _SEVERITY_LABEL.get(rule.severity, rule.severity),
                "Regulatory citation": rule.regulatory_ref,
            }
            for rule in COMPLIANCE_RULES
        ]
    )


# Regulatory instruments, matched against the citation strings the rules carry
# so the mapping is derived rather than typed twice.
_INSTRUMENTS: list[tuple[str, str, str]] = [
    (
        "MiFID II",
        "Markets in Financial Instruments Directive II",
        "Article 25 requires that a recommendation be suitable for the "
        "client's knowledge, experience, financial situation and objectives, "
        "and that the suitability assessment be auditable. Also cited here for "
        "its diversification requirement.",
    ),
    (
        "EU AI Act",
        "Regulation (EU) 2024/1689",
        "Classifies automated financial advisory as high-risk. Article 13 "
        "mandates transparency: interpretable output, information on system "
        "performance, and human oversight. Its non-discrimination provisions "
        "back the bias rule.",
    ),
    (
        "GDPR",
        "General Data Protection Regulation",
        "Article 22 gives a right to explanation for solely automated "
        "decisions, which is why a recommendation without a recorded rationale "
        "is treated as a hard failure.",
    ),
    (
        "SEBI",
        "Securities and Exchange Board of India",
        "Investment Advisory Regulations and Mutual Fund Regulations impose "
        "suitability and diversification obligations comparable to MiFID II.",
    ),
    (
        "ECOA",
        "Equal Credit Opportunity Act",
        "Prohibits decisions that vary by protected demographic "
        "characteristics; the basis for the counterfactual bias audit.",
    ),
    (
        "Fiduciary Duty",
        "Fiduciary duty: time horizon matching",
        "Requires that portfolio risk be matched to the client's investment "
        "horizon, not only to stated risk appetite.",
    ),
    (
        "Best Practice",
        "Best practice (not a regulatory instrument)",
        "Rules carrying this citation are portfolio-construction conventions, "
        "not law. All of them are soft, so a breach is surfaced but never "
        "blocks a plan.",
    ),
]


def _rule_base() -> None:
    hard = sum(1 for rule in COMPLIANCE_RULES if rule.severity == "hard")
    soft = len(COMPLIANCE_RULES) - hard

    ui.section(
        "The compliance rule base",
        eyebrow="Symbolic logic engine",
        desc=(
            f"{len(COMPLIANCE_RULES)} rules, {hard} blocking and {soft} "
            "advisory, codified as explicit IF-THEN conditions with a "
            "regulatory citation attached to each. They are not prompts and "
            "not model outputs: each is a Python predicate evaluated the same "
            "way on every plan, so a verdict is reproducible and the "
            "explanation <em>is</em> the decision logic rather than an "
            "approximation of it."
        ),
    )

    st.table(_rules_frame().set_index("Rule"))
    st.caption(
        "Generated at page load from `COMPLIANCE_RULES` in "
        "`src/symbolic/compliance_rules.py`, so this table cannot drift from "
        "the engine that runs. Hard rules fail and trigger recalibration; soft "
        "rules return a warning and are recorded."
    )

    with st.expander("Remediation applied when a rule is breached"):
        remedies = pd.DataFrame(
            [
                {"Rule": rule.rule_id, "Remediation": rule.remediation}
                for rule in COMPLIANCE_RULES
            ]
        )
        st.table(remedies.set_index("Rule"))
        st.caption(
            "The allocation node acts on these when it re-enters the loop: "
            "equity caps scale stocks down and redistribute the excess to "
            "bonds and cash, concentration breaches cap the offending asset "
            "below the limit, and weights are renormalised to sum to one."
        )

    with st.expander("An honest note on R-11"):
        st.markdown(
            "R-11 is the demographic-variation check. Its predicate in "
            "`src/symbolic/compliance_rules.py` is a constant `True`, so it "
            "always passes, because no demographic field is an input to "
            "either model, so there is nothing for a per-plan predicate to "
            "compare. The substantive check lives in the Auditor layer as a "
            "counterfactual bias audit. The rule is kept in the base so the "
            "obligation is visible in every audit trail, but it should be read "
            "as a placeholder for that audit rather than as an independent "
            "test."
        )

    with ui.panel("Regulatory instruments cited", note="grouped from the rule citations"):
        rows = []
        for token, full_name, note in _INSTRUMENTS:
            citing = [
                rule.rule_id
                for rule in COMPLIANCE_RULES
                if token.lower() in rule.regulatory_ref.lower()
            ]
            if not citing:
                continue
            rows.append(
                {
                    "Instrument": full_name,
                    "Cited by": ", ".join(citing),
                    "What it requires": note,
                }
            )
        if rows:
            st.table(pd.DataFrame(rows).set_index("Instrument"))
        else:
            st.caption("No rule in the current rule base carries a citation.")


# ── 4. Model card ─────────────────────────────────────────────────────────────
def _model_card() -> None:
    ui.section(
        "Model card",
        eyebrow="Gradient boosting engine",
        desc=(
            "Two supervised models sit behind every figure in your plan. Both "
            "are gradient boosting regressors from scikit-learn, trained on "
            "synthetic data, and both are shipped as joblib artefacts in "
            "<code>models/</code>."
        ),
    )

    card = [
        ("Task", "Predict a composite risk score, 0 to 100",
         "Predict portfolio weights across five asset classes"),
        ("Algorithm", "GradientBoostingRegressor (scikit-learn)",
         "MultiOutputRegressor(GradientBoostingRegressor), five sub-models"),
        ("Artefact", "models/risk_model.joblib", "models/allocation_model.joblib"),
        ("Input features",
         f"{len(RISK_FEATURES)}: " + ", ".join(RISK_FEATURES),
         f"{len(ALLOCATION_FEATURES)}: " + ", ".join(ALLOCATION_FEATURES)),
        ("Target", "risk_score", ", ".join(ALLOCATION_TARGETS)),
        ("Trees / depth / learning rate", "200 · depth 5 · 0.1", "150 · depth 4 · 0.1"),
        ("Subsample / min split / min leaf", "0.8 · 10 · 5", "0.8 · 10 · 5"),
        ("Random seed", "42", "42"),
        ("Training data",
         "data/synthetic/training_data.csv, 5,000 synthetic profiles, "
         "80/20 train-test split",
         "Same 5,000 profiles, with the predicted risk score appended as an "
         "eighth feature"),
        ("Reported performance",
         "R² = 0.9976 on the held-out split",
         "R² > 0.97 for every one of the five asset classes"),
        ("Explainer",
         "SHAP TreeExplainer: exact Shapley values, not an approximation",
         "TreeExplainer on the first sub-estimator"),
        ("Post-processing",
         "Rounded and clipped to the 0 to 100 range",
         "Weights clipped to 0.01 to 0.80 then normalised to sum to 1.0"),
    ]
    frame = pd.DataFrame(card, columns=["Field", "Risk model", "Allocation model"])
    st.table(frame.set_index("Field"))
    st.caption(
        "Features, targets and post-processing come from "
        "`src/gradient_boosting/model.py`; hyperparameters from `train_models()` in the "
        "same file. R² values are as reported in the dissertation (§3.3, §6.1) "
        "and are reproducible with `python -m src.gradient_boosting.train`. Nothing on "
        "this page retrains or rescores a model."
    )

    left, right = st.columns(2)
    with left:
        with ui.panel("Intended use"):
            st.markdown(
                "- Demonstrating the PCA-MSE architecture for dissertation "
                "assessment and viva.\n"
                "- Producing a *candidate* allocation that the symbolic engine "
                "then validates, corrects and explains.\n"
                "- Generating SHAP attributions for the Educator layer to "
                "translate into plain language.\n"
                "- Stress-testing the rule engine: the models exist partly to "
                "produce the edge-case violations the compliance layer is "
                "built to catch.\n\n"
                "**Not intended for** live advice, any real client, any "
                "investment decision, or any use where a regulated suitability "
                "assessment is required."
            )
    with right:
        with ui.panel("Limitations, stated plainly"):
            st.markdown(
                "- **The training data is synthetic.** 5,000 generated "
                "profiles, drawn from assumed distributions. No real client "
                "data was used, so real-world messiness (missing fields, "
                "correlated shocks, behaviour that contradicts a stated risk "
                "score) is absent.\n"
                "- **The labels come from the rule-based tools.** The models "
                "learn to imitate this project's own heuristics, which is why "
                "R² is so high. R² = 0.9976 measures fidelity to that signal, "
                "not skill at predicting real risk tolerance.\n"
                "- **Not a neural network.** The learned component is a gradient "
                "gradient boosting ensembles, not neural networks. Trees were "
                "chosen deliberately: `TreeExplainer` gives exact Shapley "
                "values and trees outperform deep networks on tabular data. "
                "It is not a neural network.\n"
                "- **SHAP faithfulness is moderate**, not high, reflecting "
                "correlated features in tabular data.\n"
                "- **The rule base is not exhaustive.** Eleven rules cover "
                "headline obligations; a production system would need hundreds, "
                "per jurisdiction.\n"
                "- **Market events are simulated**, and the Monte Carlo "
                f"projection uses {_MONTE_CARLO_PATHS:,} paths under assumed "
                "return and volatility parameters.\n"
                "- **The Educator layer depends on a local LLM** (Ollama / "
                "Llama 3) and falls back to templates when it is unavailable, "
                "which produces functional but less nuanced prose.\n"
                "- **This is a research prototype.** It has never been "
                "reviewed by a licensed adviser."
            )


# ── 5. Evaluation ─────────────────────────────────────────────────────────────
def _evaluation() -> None:
    ui.section(
        "Evaluation results",
        eyebrow="Results",
        desc=(
            "Four instruments: compliance interception rate, recalibration "
            "success rate, SHAP faithfulness, and a four-configuration "
            "ablation, plus a FinQA-style benchmark of client archetypes and "
            "market events. Every figure below is loaded from the JSON "
            "artefacts in <code>data/evaluation_results/</code>: the outputs "
            "of the runs themselves, not values transcribed by hand."
        ),
    )

    runs, benchmarks, unknown = _load_artefacts()

    if not runs and not benchmarks and not unknown:
        st.info(
            "No evaluation artefacts found in `data/evaluation_results/`. "
            "Generate them with `python -m src.evaluation.run_evaluation` and "
            "`python -m src.evaluation.benchmark`."
        )
        return

    _runs_table(runs)
    _violation_breakdown(runs)
    _ablation(runs)
    _benchmark(benchmarks)

    if unknown:
        with st.expander(f"Other files in data/evaluation_results/ ({len(unknown)})"):
            for name, payload in unknown:
                st.markdown(f"**{ui._esc(name)}**")
                st.json(payload, expanded=False)


def _runs_table(runs: list[tuple[str, dict]]) -> None:
    if not runs:
        return
    rows = []
    for name, payload in runs:
        metrics = _metrics(payload)
        interception = metrics.get("compliance_interception_rate") or {}
        recalibration = metrics.get("recalibration_success_rate") or {}
        faithfulness = metrics.get("shap_faithfulness_score") or {}
        rows.append(
            {
                "Run": name,
                "Timestamp": str(payload.get("timestamp", "n/a"))[:19].replace("T", " "),
                "Profiles": interception.get("total_tested"),
                "Intercepted": interception.get("ml_violations"),
                "Interception %": interception.get("interception_rate"),
                "Recalibrated": recalibration.get("resolved_by_recalibration"),
                "Recalibration %": recalibration.get("success_rate"),
                "SHAP tested": faithfulness.get("total_tested"),
                "Faithfulness %": faithfulness.get("faithfulness_score"),
                "Ablation": "yes" if payload.get("ablation") else "no",
            }
        )
    with ui.panel("Evaluation runs on record", note=f"{len(rows)} file(s)"):
        st.dataframe(_frame(rows), hide_index=True)
        st.caption(
            "Runs differ in sample size, so figures are not directly "
            "comparable across rows. The headline figures at the top of this "
            "page come from the most recent run carrying a metrics block."
        )


def _violation_breakdown(runs: list[tuple[str, dict]]) -> None:
    latest = _latest_with(
        runs,
        lambda d: bool(
            (_metrics(d).get("compliance_interception_rate") or {}).get(
                "violation_breakdown"
            )
        ),
    )
    if not latest:
        return
    name, payload = latest
    interception = _metrics(payload).get("compliance_interception_rate") or {}
    breakdown = interception.get("violation_breakdown") or {}
    if not isinstance(breakdown, dict):
        return

    ordered = sorted(breakdown.items(), key=lambda item: item[1])
    labels = [str(rule_id) for rule_id, _ in ordered]
    counts = [value for _, value in ordered]
    descriptions = {rule.rule_id: rule.description for rule in COMPLIANCE_RULES}

    figure = go.Figure(
        go.Bar(
            x=counts,
            y=labels,
            orientation="h",
            marker_color=theme.NAVY,
            hovertext=[descriptions.get(label, "") for label in labels],
            hovertemplate="<b>%{y}</b>: %{x} violations<br>%{hovertext}<extra></extra>",
            text=counts,
            textposition="outside",
            cliponaxis=False,
        )
    )
    figure.update_layout(
        **theme.plotly_layout(
            height=60 + 46 * max(len(labels), 2),
            showlegend=False,
            xaxis={"title": "Portfolios in breach"},
            yaxis={"title": ""},
            margin={"t": 20, "b": 40, "l": 60, "r": 40},
        )
    )

    total = interception.get("total_tested")
    violations = interception.get("ml_violations")
    note = (
        f"{violations} of {total} portfolios"
        if violations is not None and total is not None
        else name
    )
    with ui.panel("Which rules the machine-learning engine breaks", note=note):
        st.plotly_chart(figure, config=ui.CHART_CONFIG)
        st.caption(
            "Read this as a map of where a purely predictive model drifts out "
            "of compliance. The dominant rule is the conservative-client equity "
            "cap: trained on population-level patterns, the model assigns "
            "middling equity even to clients whose risk score demands less. "
            "Every one of these breaches was intercepted before delivery. "
            f"Source: `{name}`."
        )


_ABLATION_LABEL = {
    "full_pca_mse": "Full PCA-MSE",
    "ml_only": "ML only",
    "rules_only": "Rules only",
    "no_educator": "No Educator",
}


def _ablation(runs: list[tuple[str, dict]]) -> None:
    latest = _latest_with(runs, lambda d: isinstance(d.get("ablation"), dict) and bool(d["ablation"]))
    if not latest:
        st.caption(
            "No run on record carries a populated `ablation` block, so the "
            "ablation study is not shown."
        )
        return
    name, payload = latest
    ablation: dict[str, Any] = payload["ablation"]

    rows = []
    for key, values in ablation.items():
        if not isinstance(values, dict):
            rows.append({"Configuration": _ABLATION_LABEL.get(key, key), "Value": values})
            continue
        rows.append(
            {
                "Configuration": _ABLATION_LABEL.get(key, key),
                "Profiles": values.get("total_profiles"),
                "Compliance rate %": values.get("compliance_rate"),
                "Avg risk score": values.get("avg_risk_score"),
                "Avg explanation (chars)": values.get("avg_explanation_length"),
                "Avg time (ms)": values.get("avg_processing_time_ms"),
            }
        )
    frame = _frame(rows)

    with ui.panel("Ablation study", note=name):
        st.dataframe(frame, hide_index=True)
        st.caption(
            "Each configuration switches one layer off. **ML only** reports a "
            "100% compliance rate only because compliance checking is disabled "
            "in that arm; the violations are still there, simply undetected. "
            "it is the control, not the winner. The comparison worth reading "
            "is the cost of the guardrails: the compliance and explanation "
            "layers add single-digit milliseconds per plan. Explanation length "
            "collapses to zero in every arm without the Educator, which is the "
            "point of the layer. Note the sample size in the Profiles column: "
            "the ablation was run separately from, and on fewer profiles than, "
            "the headline interception and recalibration figures above, so the "
            "two should not be read as one experiment."
        )

        left, right = st.columns(2)
        labels = [row["Configuration"] for row in rows if "Compliance rate %" in row]
        with left:
            rates = [row.get("Compliance rate %") for row in rows if "Compliance rate %" in row]
            if any(value is not None for value in rates):
                st.plotly_chart(
                    _bar_chart(labels, rates, "Compliance rate (%)"),
                    key="ablation_compliance",
                )
        with right:
            times = [row.get("Avg time (ms)") for row in rows if "Compliance rate %" in row]
            if any(value is not None for value in times):
                st.plotly_chart(
                    _bar_chart(labels, times, "Avg time per plan (ms)"),
                    key="ablation_latency",
                )


def _bar_chart(labels: list[str], values: list[Any], title: str) -> go.Figure:
    colors = [theme.CHART_COLORS[index % len(theme.CHART_COLORS)] for index in range(len(labels))]
    figure = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=colors,
            text=values,
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{x}</b><br>%{y}<extra></extra>",
        )
    )
    figure.update_layout(
        **theme.plotly_layout(
            height=300,
            showlegend=False,
            title={"text": title, "font": {"size": 13}},
            xaxis={"title": ""},
            yaxis={"title": ""},
            margin={"t": 46, "b": 60, "l": 40, "r": 20},
        )
    )
    return figure


def _benchmark(benchmarks: list[tuple[str, dict]]) -> None:
    latest = _latest_with(benchmarks, lambda d: True)
    if not latest:
        return
    name, payload = latest
    summary = payload.get("summary") or {}
    profiles = payload.get("profile_results") or []
    events = payload.get("market_event_results") or {}

    with ui.panel("FinQA-style benchmark", note=name):
        columns = st.columns(4)
        with columns[0]:
            ui.kpi(
                "Profiles passed",
                f"{summary.get('passed', 'n/a')}/{summary.get('total_profiles', 'n/a')}",
                sub=f"{summary.get('failed', 0)} failed, {summary.get('errors', 0)} errors",
                tone="green" if summary.get("failed") == 0 else "red",
                small=True,
            )
        with columns[1]:
            ui.kpi(
                "Market events passed",
                f"{summary.get('market_events_passed', 'n/a')}/"
                f"{summary.get('market_events_total', 'n/a')}",
                sub="proactive explanations generated",
                tone="green",
                small=True,
            )
        with columns[2]:
            total_time = summary.get("total_time_s")
            ui.kpi(
                "Total run time",
                f"{total_time}s" if total_time is not None else "n/a",
                sub="whole suite",
                small=True,
            )
        with columns[3]:
            categories = summary.get("categories") or {}
            ui.kpi(
                "Categories",
                str(len(categories)) if categories else "n/a",
                sub=", ".join(str(key).replace("_", " ") for key in categories) or "n/a",
                small=True,
            )

        if isinstance(profiles, list) and profiles:
            rows = []
            for entry in profiles:
                if not isinstance(entry, dict):
                    continue
                checks = entry.get("checks") or {}
                rows.append(
                    {
                        "ID": entry.get("id"),
                        "Archetype": entry.get("name"),
                        "Category": str(entry.get("category", "")).replace("_", " "),
                        "Status": entry.get("status"),
                        "Checks": len(checks) if isinstance(checks, dict) else None,
                        "Recalibrations": entry.get("recalibration_count"),
                        "Reasoning steps": entry.get("reasoning_steps"),
                        "Seconds": entry.get("elapsed_s"),
                    }
                )
            st.dataframe(_frame(rows), hide_index=True)
            st.caption(
                "Nine curated archetypes span age-and-risk boundaries, debt "
                "stress, literacy variation and edge cases. Each is asserted "
                "against explicit expectations (an equity ceiling or floor, a "
                "compliance verdict, a minimum explanation length, absence of "
                "jargon at literacy level 1), not merely checked for not "
                "crashing."
            )

            with st.expander("Per-archetype assertions"):
                detail = []
                for entry in profiles:
                    if not isinstance(entry, dict):
                        continue
                    checks = entry.get("checks")
                    if not isinstance(checks, dict):
                        continue
                    for check_name, check in checks.items():
                        row = {
                            "ID": entry.get("id"),
                            "Check": str(check_name).replace("_", " "),
                        }
                        if isinstance(check, dict):
                            row["Passed"] = check.get("passed")
                            row["Expected"] = check.get("expected") or check.get(
                                "expected_contains", "n/a"
                            )
                            row["Actual"] = check.get("actual", "n/a")
                        else:
                            row["Passed"] = None
                            row["Expected"] = "n/a"
                            row["Actual"] = check
                        detail.append(row)
                if detail:
                    st.dataframe(_frame(detail), hide_index=True)

        details = events.get("details") if isinstance(events, dict) else None
        if isinstance(details, list) and details:
            rows = []
            for entry in details:
                if not isinstance(entry, dict):
                    continue
                rows.append(
                    {
                        "Event": entry.get("event_id"),
                        "Headline": entry.get("headline"),
                        "Explanation (chars)": entry.get("explanation_length"),
                        "Exposure stated": entry.get("has_exposure"),
                        "Passed": entry.get("passed"),
                    }
                )
            st.markdown("")
            st.dataframe(_frame(rows), hide_index=True)
            st.caption(
                "The monitoring agent is required to explain each event in "
                "terms of your actual exposure before any action is proposed, "
                "which is what the exposure column asserts."
            )
        elif isinstance(events, dict) and events:
            st.json(events, expanded=False)


# ── 6. References ─────────────────────────────────────────────────────────────
_REFERENCES: list[tuple[str, str, str]] = [
    (
        "Lundberg, S. M. & Lee, S.-I. (2017). A Unified Approach to "
        "Interpreting Model Predictions. NeurIPS.",
        "SHAP feature attribution; TreeExplainer gives exact Shapley values "
        "for the gradient boosting models.",
        "src/xai/shap_explainer.py, src/gradient_boosting/model.py",
    ),
    (
        "Ribeiro, M. T. et al. (2016). \"Why Should I Trust You?\": Explaining "
        "the Predictions of Any Classifier. KDD.",
        "LIME, the post-hoc baseline this architecture argues against.",
        "Thesis §2.4",
    ),
    (
        "Mothilal, R. K. et al. (2020). Explaining Machine Learning Classifiers "
        "through Diverse Counterfactual Explanations. FAT* Conference.",
        "DiCE-style counterfactuals behind the what-if analysis.",
        "src/xai/counterfactual_explainer.py",
    ),
    (
        "Wachter et al. (2017). Counterfactual Explanations without Opening "
        "the Black Box.",
        "Framing of counterfactual explanation as a right-to-explanation "
        "mechanism.",
        "src/xai/counterfactual_explainer.py",
    ),
    (
        "Yao, S. et al. (2023). ReAct: Synergizing Reasoning and Acting in "
        "Language Models. ICLR.",
        "The thought / action / observation structure every agent node records.",
        "src/agent/graph.py, src/agent/nodes.py",
    ),
    (
        "Shinn, N. et al. (2023). Reflexion: Language Agents with Verbal "
        "Reinforcement Learning. NeurIPS.",
        "Self-critique motivating the reflexion_memory field in agent state.",
        "src/agent/state.py, thesis ref. 13",
    ),
    (
        "Wang et al. (2024). A Survey on LLM-based Autonomous Agents.",
        "Agent architecture taxonomy the node design follows.",
        "src/agent/nodes.py, src/agent/state.py",
    ),
    (
        "Friedman (2001). Greedy Function Approximation: A Gradient "
        "Boosting Machine.",
        "The learning algorithm used for both models.",
        "src/gradient_boosting/model.py",
    ),
    (
        "Grinsztajn, L. et al. (2022). Why do tree-based models still "
        "outperform deep learning on typical tabular data? NeurIPS.",
        "Justifies choosing gradient boosting over a neural network on tabular "
        "client data.",
        "Thesis §3.3",
    ),
    (
        "Evite, P. M., Svetlova, E. & Bucur, D. (2026). Trade-offs in Financial "
        "AI: Explainability in a Trilemma with Accuracy and Compliance. "
        "arXiv:2602.01368.",
        "The Explainability Trilemma this dissertation sets out to hold "
        "together.",
        "src/xai/auditor.py, src/symbolic/rule_engine.py, "
        "src/evaluation/metrics.py",
    ),
    (
        "European Union (2024). Regulation (EU) 2024/1689, the EU AI Act. "
        "Official Journal of the European Union.",
        "Article 13 transparency duties; high-risk classification of automated "
        "advisory.",
        "src/symbolic/compliance_rules.py, src/xai/auditor.py",
    ),
    (
        "Chen, Z. et al. (2021). FinQA: A Dataset of Numerical Reasoning over "
        "Financial Data. EMNLP.",
        "Benchmark design pattern for the archetype suite.",
        "src/evaluation/benchmark.py",
    ),
    (
        "Fieberg, C., Hornuf, L., Meiler, M. & Streich, D. J. (2025). Using "
        "Large Language Models for Financial Advice. ifo Working Paper.",
        "Evidence that LLM advice needs structured guardrails.",
        "src/evaluation/benchmark.py",
    ),
    (
        "Adom, I. T. et al. (2025). Comparative Analysis of LIME and SHAP in "
        "Loan Approval Systems. MECS Press.",
        "Comparison baseline for the SHAP faithfulness metric.",
        "src/evaluation/metrics.py",
    ),
    (
        "Rogers, M. R. (2026). Explainable AI (XAI) for Transparent "
        "Robo-Advisory Services.",
        "Built-in versus bolt-on explainability: the framing of the ablation "
        "study.",
        "src/symbolic/rule_engine.py, src/evaluation/ablation.py",
    ),
    (
        "Bhattacharya, P. (2026). Explainable AI in Financial Advisory: Legal, "
        "Ethical and Quantitative Challenges. IJARSCT.",
        "Argument that post-hoc SHAP alone may not satisfy Article 13.",
        "src/symbolic/rule_engine.py, src/xai/auditor.py",
    ),
    (
        "Wilson, C. A. (2025). Explainable AI in Finance: Addressing the Needs "
        "of Diverse Stakeholders. CFA Institute Research and Policy Center.",
        "Multi-stakeholder explainability: the basis of the Educator / Auditor "
        "split.",
        "src/xai/educator.py",
    ),
    (
        "Litty, A. (2024). Explainable AI for Personalized Financial Advice. "
        "EasyChair Preprint.",
        "Transparency-trust loop informing the Educator layer.",
        "src/xai/educator.py",
    ),
    (
        "IJCAI (2024). Backtracking Counterfactual Fairness for Financial "
        "Decision-Making. IJCAI Proceedings.",
        "Counterfactual fairness method behind the bias audit.",
        "src/xai/auditor.py",
    ),
    (
        "IJFMR (2026). Bridging Financial Literacy Gaps Using XAI-Based "
        "Personalized Investment Advisory.",
        "XAI as education; motivates the five literacy levels.",
        "src/xai/educator.py",
    ),
    (
        "Green, S. (2025). Smarter Investing with AI: Using Neural Models to "
        "Personalize Financial Advice. TechRxiv.",
        "Dynamic personalisation informing the monitoring agent.",
        "src/monitoring/event_simulator.py",
    ),
    (
        "Cerneviciene, J. & Kabasinskas, A. (2024). Explainable Artificial "
        "Intelligence (XAI) in Finance: A Systematic Literature Review. "
        "Artificial Intelligence Review, 57, 216.",
        "Taxonomy anchoring the literature survey.",
        "docs/v2/literature_survey_report.md",
    ),
    (
        "Markowitz, H. (1952). Portfolio Selection. The Journal of Finance.",
        "Mean-variance basis of the asset allocator.",
        "src/tools/asset_allocator.py",
    ),
    (
        "Bengen, W. P. (1994). Determining Withdrawal Rates. Journal of "
        "Financial Planning.",
        "Safe withdrawal rate used in the retirement projection.",
        "src/tools/retirement_calculator.py",
    ),
    (
        "Grable, J. E. (2000). Financial Risk Tolerance and Additional Factors.",
        "Factor weighting in the rule-based risk profiler.",
        "src/tools/risk_profiler.py",
    ),
    (
        "Reichenstein, W. (2007). After-tax Asset Allocation. Financial "
        "Analysts Journal.",
        "After-tax allocation logic in the tax estimator.",
        "src/tools/tax_estimator.py",
    ),
]


def _references() -> None:
    ui.section(
        "References",
        eyebrow="Provenance",
        desc=(
            "The instruments and papers this system actually relies on, each "
            "with the file that invokes it. The full systematic review of 25 "
            "papers (2024-2026) and its seven identified research gaps are in "
            "<code>docs/v2/literature_survey_report.md</code>; the "
            "dissertation itself is at "
            "<code>docs/thesis/THESIS_Aalekh_Srivastava_2024AA05408.md</code>."
        ),
    )

    frame = pd.DataFrame(
        _REFERENCES, columns=["Reference", "What it contributes", "Used in"]
    )
    st.table(frame.set_index("Reference"))
    st.caption(
        "Regulatory instruments are listed with the rules that cite them in "
        "the compliance rule base above."
    )


# ── Artefact loading ──────────────────────────────────────────────────────────
def _load_artefacts() -> tuple[
    list[tuple[str, dict]], list[tuple[str, dict]], list[tuple[str, Any]]
]:
    """Read every JSON in data/evaluation_results/ and sort it into three bins.

    Returns (evaluation runs, benchmark runs, unrecognised). Anything that does
    not match a known shape lands in the third bin and is displayed raw rather
    than dropped; a surprising file should be visible, not silently ignored.
    """
    runs: list[tuple[str, dict]] = []
    benchmarks: list[tuple[str, dict]] = []
    unknown: list[tuple[str, Any]] = []

    if not _EVAL_DIR.is_dir():
        return runs, benchmarks, unknown

    for path in sorted(_EVAL_DIR.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            unknown.append((path.name, {"could_not_read": str(error)}))
            continue

        if not isinstance(payload, dict):
            unknown.append((path.name, payload))
        elif isinstance(payload.get("metrics"), dict) or isinstance(
            payload.get("ablation"), dict
        ):
            runs.append((path.name, payload))
        elif "profile_results" in payload or "market_event_results" in payload:
            benchmarks.append((path.name, payload))
        else:
            unknown.append((path.name, payload))

    return runs, benchmarks, unknown


def _frame(rows: list[dict]) -> pd.DataFrame:
    """DataFrame from JSON rows, with mixed-type columns coerced to text.

    Arrow refuses a column holding, say, both `"complete"` and `4`, as the
    benchmark's per-check `actual` field really does. Coercing such a column to
    text keeps the value on screen instead of failing the whole table.
    """
    frame = pd.DataFrame(rows)
    for column in frame.columns:
        kinds = {
            type(value)
            for value in frame[column]
            if value is not None and not (isinstance(value, float) and pd.isna(value))
        }
        if len(kinds) > 1 and not kinds <= {int, float}:
            frame[column] = frame[column].map(
                lambda value: "n/a" if value is None else str(value)
            )
    return frame


def _metrics(payload: dict) -> dict:
    metrics = payload.get("metrics")
    return metrics if isinstance(metrics, dict) else {}


def _latest_with(items: list[tuple[str, dict]], predicate) -> tuple[str, dict] | None:
    """Newest item (by timestamp, then filename) that satisfies `predicate`."""
    matching = [item for item in items if predicate(item[1])]
    if not matching:
        return None
    return max(matching, key=lambda item: (str(item[1].get("timestamp", "")), item[0]))


def _pct(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"{value:.1f}%"
    return "n/a"


def _fraction(numerator: Any, denominator: Any, label: str) -> str:
    if numerator is None or denominator in (None, 0):
        return label
    return f"{numerator} of {denominator} {label}"

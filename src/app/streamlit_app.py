"""
PCA-MSE Streamlit Dashboard
==============================
Interactive web application for the PCA-MSE Financial Advisor.
Provides a professional dashboard with:
1. Client intake form with literacy level selector
2. Agent reasoning trace viewer (8 steps including PCA-MSE)
3. Financial plan summary
4. SHAP explainability visualizations
5. Portfolio allocation charts
6. 🆕 Dual-Layer Explainability Toggle (Investor vs. Auditor view)
7. 🆕 Symbolic Rule Engine compliance report
8. 🆕 Market Event Simulation (Module 5)
9. Counterfactual explanations

Usage:
    streamlit run src/app/streamlit_app.py
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import json
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.agent.graph import run_agent
from src.xai.shap_explainer import compute_risk_shap_values
from src.xai.counterfactual_explainer import generate_counterfactuals
from src.xai.auditor import format_auditor_summary
from src.monitoring.event_simulator import (
    simulate_market_event, generate_proactive_explanation, MARKET_EVENTS,
)
from src.config import SYNTHETIC_DATA_DIR, ASSET_PARAMS


# ─── Page Configuration ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="PCA-MSE Financial Advisor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    .main-header {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        color: white;
    }
    .main-header h1 {
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        background: linear-gradient(90deg, #00d2ff, #7b2ff7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .main-header p {
        color: #a0a0c0;
        margin-top: 0.5rem;
        font-size: 0.95rem;
    }
    .main-header .PCA-badge {
        display: inline-block;
        background: linear-gradient(90deg, #7b2ff7, #00d2ff);
        color: white;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        margin-top: 0.5rem;
    }

    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        padding: 1.25rem;
        border-radius: 12px;
        border: 1px solid #2a2a4a;
        text-align: center;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(123, 47, 247, 0.15);
    }
    .metric-card .label {
        color: #8888aa;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 0.25rem;
    }
    .metric-card .value {
        color: #e0e0ff;
        font-size: 1.6rem;
        font-weight: 700;
    }
    .metric-card .sub {
        color: #6666aa;
        font-size: 0.8rem;
        margin-top: 0.25rem;
    }

    .reasoning-step {
        background: #0d1117;
        border-left: 3px solid #7b2ff7;
        padding: 1rem 1.25rem;
        margin-bottom: 0.75rem;
        border-radius: 0 8px 8px 0;
        font-size: 0.9rem;
    }
    .reasoning-step.PCA-step {
        border-left-color: #00d2ff;
    }
    .reasoning-step .step-header {
        color: #7b2ff7;
        font-weight: 600;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .reasoning-step.PCA-step .step-header { color: #00d2ff; }
    .reasoning-step .thought { color: #58a6ff; }
    .reasoning-step .action { color: #f0883e; }
    .reasoning-step .observation { color: #3fb950; }

    .plan-rating-strong { color: #3fb950; font-size: 1.5rem; font-weight: 700; }
    .plan-rating-moderate { color: #f0883e; font-size: 1.5rem; font-weight: 700; }
    .plan-rating-risk { color: #f85149; font-size: 1.5rem; font-weight: 700; }

    .recommendation-item {
        background: #161b22;
        padding: 0.75rem 1rem;
        border-radius: 8px;
        margin-bottom: 0.5rem;
        border: 1px solid #21262d;
        font-size: 0.9rem;
    }

    .compliance-pass {
        background: linear-gradient(135deg, #0d1f1d 0%, #0d1117 100%);
        border: 1px solid #238636;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.5rem;
    }
    .compliance-fail {
        background: linear-gradient(135deg, #1f0d0d 0%, #0d1117 100%);
        border: 1px solid #f85149;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.5rem;
    }
    .compliance-warn {
        background: linear-gradient(135deg, #1f1a0d 0%, #0d1117 100%);
        border: 1px solid #f0883e;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.5rem;
    }

    .educator-box {
        background: linear-gradient(135deg, #0d1525 0%, #0d1117 100%);
        border: 2px solid #1565c0;
        border-radius: 16px;
        padding: 1.5rem 2rem;
        font-size: 0.95rem;
        line-height: 1.7;
        color: #c8d6e5;
    }
    .auditor-box {
        background: #0d1117;
        border: 2px solid #d84315;
        border-radius: 16px;
        padding: 1.5rem 2rem;
        font-family: 'Courier New', monospace;
        font-size: 0.82rem;
        line-height: 1.5;
        color: #c8d6e5;
    }

    .cf-card {
        background: linear-gradient(135deg, #0d1f1d 0%, #0d1117 100%);
        border: 1px solid #238636;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.75rem;
    }
    .cf-card.at-risk {
        border-color: #f85149;
        background: linear-gradient(135deg, #1f0d0d 0%, #0d1117 100%);
    }
    .cf-card .cf-label {
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        color: #3fb950;
        font-weight: 600;
    }
    .cf-card .cf-change {
        font-size: 1.1rem;
        color: #e0e0ff;
        font-weight: 600;
        margin: 0.3rem 0;
    }
    .cf-card .cf-impact {
        font-size: 0.85rem;
        color: #8888aa;
    }

    .event-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #0d1117 100%);
        border: 1px solid #2a2a4a;
        border-radius: 12px;
        padding: 1.25rem;
        margin-bottom: 0.75rem;
    }
    .event-card .event-headline {
        font-size: 1rem;
        font-weight: 600;
        color: #e0e0ff;
    }
    .event-card .event-severity {
        display: inline-block;
        padding: 0.15rem 0.6rem;
        border-radius: 10px;
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        margin-bottom: 0.5rem;
    }
    .event-card .sev-high { background: #f85149; color: white; }
    .event-card .sev-moderate { background: #f0883e; color: white; }
    .event-card .sev-low { background: #3fb950; color: white; }

    .graph-node {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        background: #1a1a3e;
        border: 2px solid #7b2ff7;
        border-radius: 10px;
        padding: 0.5rem 0.9rem;
        font-size: 0.8rem;
        font-weight: 600;
        color: #e0e0ff;
    }
    .graph-node.active { border-color: #3fb950; box-shadow: 0 0 12px rgba(63, 185, 80, 0.3); }
    .graph-node.PCA { border-color: #00d2ff; box-shadow: 0 0 12px rgba(0, 210, 255, 0.3); }
    .graph-arrow { color: #7b2ff7; font-size: 1.2rem; margin: 0 0.2rem; }

    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0c29 0%, #1a1a2e 100%);
    }
</style>
""", unsafe_allow_html=True)


# ─── Load Personas ────────────────────────────────────────────────────────────
@st.cache_data
def load_personas():
    path = SYNTHETIC_DATA_DIR / "client_personas.json"
    with open(path) as f:
        return json.load(f)


# ─── Sidebar: Client Input ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 👤 Client Profile")

    personas = load_personas()
    persona_names = ["Custom Input"] + [p["name"] for p in personas]
    selected = st.selectbox("Select a client persona:", persona_names)

    if selected != "Custom Input":
        client = next(p for p in personas if p["name"] == selected)
        st.info(f"📝 {client.get('description', '')}")
    else:
        client = {}

    st.markdown("---")
    st.markdown("### Basic Information")
    name = st.text_input("Name", value=client.get("name", ""))
    age = st.number_input("Age", 18, 85, value=client.get("age", 35))
    income = st.number_input(
        "Annual Income ($)", 0, 1000000,
        value=client.get("income", 100000), step=5000
    )
    monthly_expenses = st.number_input(
        "Monthly Expenses ($)", 0, 50000,
        value=client.get("monthly_expenses", 5000), step=500
    )

    st.markdown("### Savings & Investments")
    current_savings = st.number_input(
        "Current Savings ($)", 0, 10000000,
        value=client.get("current_savings", 100000), step=10000
    )
    monthly_contribution = st.number_input(
        "Monthly Contribution ($)", 0, 20000,
        value=client.get("monthly_contribution", 2000), step=250
    )

    st.markdown("### Retirement & Risk")
    retirement_age = st.number_input(
        "Target Retirement Age", 40, 80,
        value=client.get("retirement_age", 65)
    )
    risk_tolerance = st.slider(
        "Risk Tolerance Score", 0, 100,
        value=client.get("risk_tolerance_score", 50),
        help="0 = Very Conservative, 100 = Very Aggressive"
    )
    experience = st.number_input(
        "Investment Experience (years)", 0, 50,
        value=client.get("investment_experience_years", 5)
    )

    st.markdown("### Tax & Accounts")
    filing_status = st.selectbox(
        "Filing Status",
        ["single", "married"],
        index=0 if client.get("filing_status", "single") == "single" else 1,
    )
    has_401k = st.checkbox("Has 401(k)", value=client.get("has_401k", True))
    employer_match = st.number_input(
        "Employer Match (%)", 0.0, 10.0,
        value=float(client.get("employer_match_pct", 4.0)), step=0.5
    )
    has_ira = st.checkbox("Has IRA", value=client.get("has_ira", False))
    debt = st.number_input(
        "Total Debt ($)", 0, 1000000,
        value=client.get("debt_total", 0), step=5000
    )

    # ── PCA-MSE: Literacy Level ──────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🧠 PCA-MSE Settings")
    literacy_level = st.slider(
        "Financial Literacy Level",
        1, 5,
        value=client.get("literacy_level", 3),
        help="1 = Beginner (simple language) → 5 = Expert (technical detail)"
    )
    literacy_labels = {1: "Beginner", 2: "Basic", 3: "Intermediate", 4: "Advanced", 5: "Expert"}
    st.caption(f"Level {literacy_level}: {literacy_labels[literacy_level]}")

    st.markdown("---")
    run_button = st.button(
        "🚀 Generate Financial Plan",
        type="primary",
        use_container_width=True,
    )


# ─── Main Content Area ───────────────────────────────────────────────────────

# Header
st.markdown("""
<div class="main-header">
    <h1>🧠 PCA-MSE Financial Advisor</h1>
    <p>Predictive & Compliant Agent with Multi-Stakeholder Explainability</p>
    <p style="font-size: 0.8rem; color: #6666aa;">Aalekh Srivastava | BITS Pilani WILP | M.Tech AI & ML Dissertation</p>
    <span class="PCA-badge">PCA-MSE v2.0 — Dual-Layer XAI</span>
</div>
""", unsafe_allow_html=True)


if run_button:
    # Build client profile
    client_profile = {
        "id": "CUSTOM" if selected == "Custom Input" else client.get("id", ""),
        "name": name or "Client",
        "age": age,
        "income": income,
        "monthly_expenses": monthly_expenses,
        "current_savings": current_savings,
        "monthly_contribution": monthly_contribution,
        "retirement_age": retirement_age,
        "risk_tolerance_score": risk_tolerance,
        "investment_experience_years": experience,
        "filing_status": filing_status,
        "has_401k": has_401k,
        "employer_match_pct": employer_match,
        "has_ira": has_ira,
        "debt_total": debt,
        "dependents": client.get("dependents", 0),
        "goals": client.get("goals", ["Retirement planning"]),
        "literacy_level": literacy_level,
    }

    # Run agent with spinner
    with st.spinner("🧠 PCA-MSE agent is reasoning through your financial plan..."):
        result = run_agent(client_profile)

    plan = result.get("final_plan", {})

    if not plan:
        st.error("❌ Agent failed to generate a plan. Check the error log.")
        st.stop()

    # ── Success metrics row ───────────────────────────────────────────────
    st.markdown("## 📊 Plan Overview")

    col1, col2, col3, col4, col5, col6 = st.columns(6)

    rating_class = "strong" if "✅" in plan.get("plan_rating", "") else (
        "moderate" if "⚡" in plan.get("plan_rating", "") else "risk"
    )

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Plan Rating</div>
            <div class="plan-rating-{rating_class}">{plan.get('plan_rating', 'N/A')}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Risk Profile</div>
            <div class="value" style="font-size:1.2rem">{plan['risk_profile']['category']}</div>
            <div class="sub">Score: {plan['risk_profile']['score']}/100</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Success Probability</div>
            <div class="value">{plan['retirement']['success_probability']}%</div>
            <div class="sub">Monte Carlo (1000 sims)</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Expected Return</div>
            <div class="value">{plan['portfolio']['expected_return']}</div>
            <div class="sub">Sharpe: {plan['portfolio']['sharpe_ratio']}</div>
        </div>
        """, unsafe_allow_html=True)

    with col5:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Monthly Income</div>
            <div class="value">${plan['retirement']['monthly_retirement_income']:,.0f}</div>
            <div class="sub">Replacement: {plan['retirement']['income_replacement']}</div>
        </div>
        """, unsafe_allow_html=True)

    # Compliance status card
    compliance = result.get("compliance_report", {})
    verdict = compliance.get("overall_verdict", "N/A")
    verdict_color = "#3fb950" if verdict == "COMPLIANT" else "#f85149"
    with col6:
        st.markdown(f"""
        <div class="metric-card" style="border-color: {verdict_color};">
            <div class="label">Compliance</div>
            <div class="value" style="font-size:1.2rem; color: {verdict_color};">{'✅' if verdict == 'COMPLIANT' else '❌'} {verdict}</div>
            <div class="sub">{compliance.get('rules_passed', 0)}/{compliance.get('total_rules_evaluated', 0)} rules</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Main content: two columns ─────────────────────────────────────────
    left_col, right_col = st.columns([1.2, 1])

    with left_col:
        # Portfolio Allocation Chart
        st.markdown("### 💰 Portfolio Allocation")

        alloc = plan["portfolio"]["allocation"]
        labels = [ASSET_PARAMS[k]["label"] for k in alloc]
        values = [v * 100 for v in alloc.values()]
        colors = ["#7b2ff7", "#00d2ff", "#3fb950", "#f0883e", "#8b949e"]

        fig = go.Figure(data=[go.Pie(
            labels=labels,
            values=values,
            hole=0.5,
            marker=dict(colors=colors, line=dict(color='#0d1117', width=2)),
            textinfo='label+percent',
            textfont=dict(size=12, color='white'),
            hovertemplate="<b>%{label}</b><br>Weight: %{value:.1f}%<extra></extra>",
        )])
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white'),
            height=350,
            margin=dict(t=20, b=20, l=20, r=20),
            legend=dict(font=dict(size=11)),
            annotations=[dict(
                text=f"{plan['portfolio']['total_equity_pct']}%<br>Equity",
                x=0.5, y=0.5, font_size=16, font_color='#7b2ff7',
                showarrow=False,
            )],
        )
        st.plotly_chart(fig, use_container_width=True)

        # Allocation details
        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Total Equity", f"{plan['portfolio']['total_equity_pct']}%")
            st.metric("Volatility", plan['portfolio']['volatility'])
        with col_b:
            st.metric("Total Fixed Income", f"{plan['portfolio']['total_fixed_pct']}%")
            st.metric("Glide-Path", "Applied ✓" if plan['portfolio']['glide_path_applied'] else "Not needed")

    with right_col:
        # SHAP Explainability
        st.markdown("### 🔍 Risk Assessment (SHAP)")

        if result.get("risk_assessment"):
            shap = compute_risk_shap_values(result["risk_assessment"])

            features = [f["feature"] for f in shap["sorted_features"]]
            shap_vals = [f["shap_value"] for f in shap["sorted_features"]]
            colors_shap = ["#3fb950" if v > 0 else "#f85149" for v in shap_vals]

            fig_shap = go.Figure(go.Bar(
                x=shap_vals,
                y=features,
                orientation='h',
                marker_color=colors_shap,
                text=[f"{v:+.2f}" for v in shap_vals],
                textposition='outside',
                textfont=dict(color='white', size=11),
            ))
            fig_shap.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='white'),
                height=280,
                margin=dict(t=10, b=30, l=10, r=30),
                xaxis=dict(
                    title="SHAP Value (impact on risk score)",
                    gridcolor='#21262d',
                    zerolinecolor='#30363d',
                ),
                yaxis=dict(autorange='reversed'),
            )
            st.plotly_chart(fig_shap, use_container_width=True)
            st.caption("🟢 Positive = increases risk tolerance | 🔴 Negative = decreases risk tolerance")

    st.markdown("---")

    # ══════════════════════════════════════════════════════════════════════
    # ── PCA-MSE DUAL-LAYER EXPLAINABILITY (MODULE 4) ─────────────────────
    # ══════════════════════════════════════════════════════════════════════
    st.markdown("## 🎓 PCA-MSE Dual-Layer Explainability")
    st.caption("Toggle between **Investor View** (Layer 1: The Educator) and **Auditor View** (Layer 2: The Auditor)")

    layer_tab1, layer_tab2 = st.tabs([
        "🎓 Layer 1: The Educator (Investor View)",
        "📋 Layer 2: The Auditor (Compliance View)",
    ])

    with layer_tab1:
        st.markdown(f"""
        <div style="margin-bottom: 0.75rem;">
            <span style="color: #1565c0; font-weight: 600;">Literacy Level: {literacy_level}/5 ({literacy_labels[literacy_level]})</span>
            <span style="color: #6666aa; font-size: 0.85rem;"> — Explanation depth adapts to the client's financial knowledge.</span>
        </div>
        """, unsafe_allow_html=True)

        educator_text = result.get("educator_explanation", "No explanation generated.")
        # Format for HTML display
        educator_html = educator_text.replace("\n", "<br>")
        st.markdown(f"""
        <div class="educator-box">
            {educator_html}
        </div>
        """, unsafe_allow_html=True)

    with layer_tab2:
        st.markdown("""
        <div style="margin-bottom: 0.75rem;">
            <span style="color: #d84315; font-weight: 600;">Compliance Audit Trail</span>
            <span style="color: #6666aa; font-size: 0.85rem;"> — Deterministic, machine-readable log with regulatory mapping and integrity hash.</span>
        </div>
        """, unsafe_allow_html=True)

        auditor_log = result.get("auditor_log", [])
        if auditor_log:
            audit_summary = format_auditor_summary(auditor_log)
            audit_html = audit_summary.replace("\n", "<br>")
            st.markdown(f"""
            <div class="auditor-box">
                {audit_html}
            </div>
            """, unsafe_allow_html=True)

            # Also show raw JSON for download
            with st.expander("📦 Raw Audit Log (JSON — downloadable)"):
                audit_json = json.dumps(auditor_log, indent=2, default=str)
                st.code(audit_json, language="json")
                st.download_button(
                    "⬇️ Download Audit Log",
                    data=audit_json,
                    file_name=f"audit_log_{client_profile['id']}.json",
                    mime="application/json",
                )

    st.markdown("---")

    # ══════════════════════════════════════════════════════════════════════
    # ── SYMBOLIC RULE ENGINE COMPLIANCE (MODULE 3) ────────────────────────
    # ══════════════════════════════════════════════════════════════════════
    st.markdown("### ⚖️ Symbolic Rule Engine — Compliance Report")

    symbolic_trace = result.get("symbolic_trace", [])
    if symbolic_trace:
        # Compliance summary bar
        n_pass = sum(1 for r in symbolic_trace if r["verdict"] == "PASS")
        n_fail = sum(1 for r in symbolic_trace if r["verdict"] == "FAIL")
        n_warn = sum(1 for r in symbolic_trace if r["verdict"] == "WARNING")
        total = len(symbolic_trace)

        col_c1, col_c2, col_c3, col_c4 = st.columns(4)
        with col_c1:
            st.metric("Total Rules", total)
        with col_c2:
            st.metric("✅ Passed", n_pass)
        with col_c3:
            st.metric("❌ Failed", n_fail)
        with col_c4:
            st.metric("⚠️ Warnings", n_warn)

        # Rule-by-rule detail
        for entry in symbolic_trace:
            verdict = entry.get("verdict", "?")
            if verdict == "PASS":
                card_class = "compliance-pass"
                icon = "✅"
            elif verdict == "FAIL":
                card_class = "compliance-fail"
                icon = "❌"
            else:
                card_class = "compliance-warn"
                icon = "⚠️"

            remediation_html = ""
            if entry.get("remediation"):
                remediation_html = f"<br><span style='color: #f0883e; font-size: 0.8rem;'>Remedy: {entry['remediation']}</span>"

            st.markdown(f"""
            <div class="{card_class}">
                <span style="font-weight: 600;">{icon} [{entry['rule_id']}]</span>
                <span style="color: #c8d6e5;">{entry['description']}</span>
                <span style="color: #6666aa; font-size: 0.8rem;"> — {entry['regulatory_ref']}</span>
                {remediation_html}
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    # ══════════════════════════════════════════════════════════════════════
    # ── RECALIBRATION HISTORY (REJECT & RECALIBRATE LOOP) ─────────────────
    # ══════════════════════════════════════════════════════════════════════
    recal_count = result.get("recalibration_count", 0)
    recal_history = result.get("recalibration_history", [])

    if recal_count > 0 or recal_history:
        st.markdown("### 🔄 Reject & Recalibrate Loop History")
        st.caption("PCA-MSE feedback loop: the Symbolic Engine rejected non-compliant portfolios and triggered automatic corrections.")

        col_rc1, col_rc2, col_rc3 = st.columns(3)
        with col_rc1:
            st.metric("Recalibration Loops", recal_count)
        with col_rc2:
            st.metric("Final Verdict",
                       result.get("compliance_report", {}).get("overall_verdict", "UNKNOWN"))
        with col_rc3:
            max_recal = result.get("max_recalibrations", 3)
            st.metric("Safety Budget", f"{recal_count}/{max_recal} used")

        for entry in recal_history:
            attempt = entry.get("attempt", "?")
            violations = ", ".join(entry.get("violations", []))
            verdict = entry.get("verdict", "")
            snapshot = entry.get("portfolio_snapshot", {})

            if "REJECTED" in verdict:
                icon = "🔴"
                card_style = "border-left: 4px solid #f85149;"
            else:
                icon = "🟢"
                card_style = "border-left: 4px solid #3fb950;"

            snapshot_display = ""
            if snapshot:
                eq = snapshot.get("us_stocks", 0) + snapshot.get("intl_stocks", 0)
                snapshot_display = f"<br><span style='color:#6666aa;font-size:0.8rem;'>Portfolio: Equity {eq*100:.1f}%</span>"

            st.markdown(f"""
            <div style="background:#1a1a2e;padding:1rem;border-radius:8px;margin-bottom:0.5rem;{card_style}">
                <span style="font-weight:600;">{icon} Attempt #{attempt}</span>
                <span style="color:#c8d6e5;margin-left:0.5rem;">Violations: {violations}</span>
                <br><span style="color:#f0883e;font-size:0.85rem;">{verdict}</span>
                {snapshot_display}
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")

    # ══════════════════════════════════════════════════════════════════════
    # ── MARKET EVENT SIMULATION (MODULE 5) ────────────────────────────────
    # ══════════════════════════════════════════════════════════════════════
    st.markdown("### 🌍 Continuous Monitoring Agent — Market Event Simulation")
    st.caption("Module 5: Simulates market events and generates proactive explanations BEFORE portfolio actions.")

    event_names = {e["event_id"]: e["headline"] for e in MARKET_EVENTS}
    selected_event = st.selectbox(
        "Select a market event to simulate:",
        options=list(event_names.keys()),
        format_func=lambda x: f"{x}: {event_names[x]}",
    )

    if selected_event:
        event = simulate_market_event(selected_event)
        proactive = generate_proactive_explanation(
            event, client_profile, result.get("portfolio_allocation", {})
        )

        sev_class = f"sev-{event['severity']}"
        st.markdown(f"""
        <div class="event-card">
            <span class="event-severity {sev_class}">{event['severity']}</span>
            <span style="color: #6666aa; font-size: 0.75rem; margin-left: 0.5rem;">{event['category']}</span>
            <div class="event-headline" style="margin-top: 0.5rem;">📰 {event['headline']}</div>
            <p style="color: #8888aa; font-size: 0.85rem; margin-top: 0.5rem;">{event['description']}</p>
        </div>
        """, unsafe_allow_html=True)

        # Impact analysis
        col_e1, col_e2 = st.columns([1, 1])
        with col_e1:
            st.markdown("**Portfolio Exposure**")
            for asset, pct in proactive.get("portfolio_exposure", {}).items():
                direction = event.get("impact_direction", {}).get(asset, "neutral")
                emoji = "📈" if "positive" in direction else "📉" if "negative" in direction else "➡️"
                st.write(f"{emoji} **{asset}**: {pct}% of portfolio ({direction})")
            st.metric("Total Affected", f"{proactive.get('total_affected_pct', 0)}%")

        with col_e2:
            st.markdown("**Proactive Explanation**")
            st.info(proactive.get("explanation", ""))

    st.markdown("---")

    # ── Retirement Projection ─────────────────────────────────────────────
    st.markdown("### 🏖 Retirement Projection")

    ret = plan["retirement"]
    col_r1, col_r2, col_r3 = st.columns(3)

    with col_r1:
        st.metric("Median Portfolio at Retirement", f"${ret['median_portfolio']:,.0f}")
    with col_r2:
        st.metric("Target Portfolio (80% replacement)", f"${ret['target_portfolio']:,.0f}")
    with col_r3:
        shortfall = ret.get("shortfall", 0)
        st.metric(
            "Shortfall" if shortfall > 0 else "Surplus",
            f"${abs(shortfall):,.0f}",
            delta=f"-${shortfall:,.0f}" if shortfall > 0 else f"+${abs(shortfall):,.0f}",
            delta_color="inverse",
        )

    # Monte Carlo chart
    mc = result.get("retirement_projection", {}).get("monte_carlo", {})
    if mc:
        pcts = mc.get("terminal_values_percentiles", {})
        fig_mc = go.Figure()
        fig_mc.add_trace(go.Bar(
            x=["P10\n(Pessimistic)", "P25", "P50\n(Median)", "P75", "P90\n(Optimistic)"],
            y=[pcts.get("p10", 0), pcts.get("p25", 0), pcts.get("p50_median", 0),
               pcts.get("p75", 0), pcts.get("p90", 0)],
            marker=dict(
                color=["#f85149", "#f0883e", "#7b2ff7", "#3fb950", "#00d2ff"],
                line=dict(color='#0d1117', width=1),
            ),
            text=[f"${v:,.0f}" for v in [
                pcts.get("p10", 0), pcts.get("p25", 0), pcts.get("p50_median", 0),
                pcts.get("p75", 0), pcts.get("p90", 0)
            ]],
            textposition='outside',
            textfont=dict(color='white', size=10),
        ))
        fig_mc.add_hline(
            y=ret["target_portfolio"],
            line_dash="dash",
            line_color="#f0883e",
            annotation_text=f"Target: ${ret['target_portfolio']:,.0f}",
            annotation_font_color="#f0883e",
        )
        fig_mc.update_layout(
            title="Monte Carlo Simulation Results (1,000 scenarios)",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white'),
            height=350,
            margin=dict(t=40, b=30),
            yaxis=dict(title="Portfolio Value at Retirement ($)", gridcolor='#21262d'),
            xaxis=dict(title="Percentile"),
            showlegend=False,
        )
        st.plotly_chart(fig_mc, use_container_width=True)

    st.markdown("---")

    # ── Tax Summary & Recommendations ─────────────────────────────────────
    col_tax, col_rec = st.columns(2)

    with col_tax:
        st.markdown("### 🏛 Tax Summary")
        tax = plan["tax"]
        st.metric("Federal Tax", f"${tax['federal_tax']:,.0f}")
        st.metric("Effective Rate", tax['effective_rate'])
        st.metric("Marginal Rate", tax['marginal_rate'])
        st.metric("Annual Tax Savings", f"${tax['annual_tax_savings']:,.0f}")

    with col_rec:
        st.markdown("### 📝 Recommendations")
        for rec in plan.get("recommendations", []):
            st.markdown(f"""
            <div class="recommendation-item">{rec}</div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Counterfactual Explanations ────────────────────────────────────────
    st.markdown("### 🔄 Counterfactual Explanations (What-If Analysis)")
    st.caption("DiCE-style diverse counterfactuals (Mothilal et al., 2020)")

    with st.spinner("Generating counterfactual scenarios..."):
        cfs = generate_counterfactuals(
            client=client_profile,
            current_result=result,
            target_success_pct=75.0,
        )

    if cfs:
        cf_cols = st.columns(min(len(cfs), 3))
        for i, cf in enumerate(cfs):
            with cf_cols[i % 3]:
                feas = cf["feasibility"]
                if feas == "achieves_target":
                    card_class = "cf-card"
                    emoji = "✅"
                    tag = "ACHIEVES TARGET"
                elif feas == "partial_improvement":
                    card_class = "cf-card at-risk"
                    emoji = "📈"
                    tag = "PARTIAL IMPROVEMENT"
                else:
                    card_class = "cf-card"
                    emoji = "💡"
                    tag = "FURTHER IMPROVEMENT"
                st.markdown(f"""
                <div class="{card_class}">
                    <div class="cf-label">{emoji} {tag}</div>
                    <div class="cf-change">{cf['strategy']}</div>
                    <div class="cf-impact">
                        Change: <strong>{cf['change_display']}</strong><br>
                        Success: {cf['original_success']}% → <strong>{cf['new_success']}%</strong>
                        <span style="color: #3fb950;">(+{cf['improvement']}pp)</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
    else:
        st.info("✅ Plan already meets all targets — no counterfactual changes needed.")

    st.markdown("---")

    # ── LangGraph Architecture ────────────────────────────────────────────
    with st.expander("🏗 Agent Architecture (PCA-MSE LangGraph)", expanded=False):
        st.markdown("""
        <div style="text-align: center; padding: 1.5rem 0;">
            <p style="color: #8888aa; margin-bottom: 1rem;">PCA-MSE Stateful Directed Graph — 8 Nodes, Conditional Edges + Reject & Recalibrate Loop</p>
            <div style="display: flex; align-items: center; justify-content: center; flex-wrap: wrap; gap: 0.3rem;">
                <span class="graph-node" style="border-color: #00d2ff;">📥 START</span>
                <span class="graph-arrow">→</span>
                <span class="graph-node active">📋 Client Analysis</span>
                <span class="graph-arrow">→</span>
                <span class="graph-node active">📊 Risk Profiler</span>
                <span class="graph-arrow">→</span>
                <span class="graph-node active">💰 Asset Allocator</span>
                <span class="graph-arrow">→</span>
                <span class="graph-node active">🏖 Retirement Calc</span>
                <span class="graph-arrow">→</span>
                <span class="graph-node active">🏛 Tax Estimator</span>
                <span class="graph-arrow">→</span>
                <span class="graph-node active">📋 Plan Synthesis</span>
                <span class="graph-arrow">→</span>
                <span class="graph-node PCA">⚖️ Symbolic Validation</span>
                <span class="graph-arrow">→</span>
                <span class="graph-node PCA">🎓 Dual-Layer XAI</span>
                <span class="graph-arrow">→</span>
                <span class="graph-node" style="border-color: #f85149;">🏁 END</span>
            </div>
            <div style="margin-top: 1rem; padding: 0.75rem; background: rgba(248, 81, 73, 0.1); border: 1px dashed #f85149; border-radius: 8px; display: inline-block;">
                <span style="color: #f85149; font-weight: 600;">🔄 Reject & Recalibrate:</span>
                <span style="color: #c8d6e5;"> ⚖️ Symbolic Validation </span>
                <span style="color: #f85149;">→ violation? →</span>
                <span style="color: #c8d6e5;"> 💰 Asset Allocator (max 3 loops)</span>
            </div>
            <p style="color: #6666aa; font-size: 0.8rem; margin-top: 1rem;">
                Each node follows the <strong style="color: #7b2ff7;">ReAct</strong> pattern:
                💭 Thought → ⚡ Action → 👁 Observation
            </p>
            <p style="color: #00d2ff; font-size: 0.75rem;">
                🔵 Cyan nodes = PCA-MSE extensions (Modules 3 & 4) | 🔴 Red dashed = Feedback Loop
            </p>
        </div>
        """, unsafe_allow_html=True)

    # ── Agent Reasoning Trace ─────────────────────────────────────────────
    with st.expander("🧠 Agent Reasoning Trace (ReAct Steps — including PCA-MSE)", expanded=False):
        for step in result.get("reasoning_trace", []):
            is_PCA = "PCA" in step.get("name", "")
            step_class = "reasoning-step PCA-step" if is_PCA else "reasoning-step"
            PCA_badge = ' <span style="background:#00d2ff;color:#0d1117;padding:0.1rem 0.4rem;border-radius:4px;font-size:0.65rem;font-weight:700;">PCA-MSE</span>' if is_PCA else ""
            st.markdown(f"""
            <div class="{step_class}">
                <div class="step-header">Step {step['step']}: {step['name']}{PCA_badge}</div>
                <p class="thought">💭 <strong>Thought:</strong> {step['thought']}</p>
                <p class="action">⚡ <strong>Action:</strong> {step['action']}</p>
                <p class="observation">👁 <strong>Observation:</strong> {step['observation']}</p>
            </div>
            """, unsafe_allow_html=True)

    # ── Raw Data ──────────────────────────────────────────────────────────
    with st.expander("📦 Raw Agent Output (JSON)", expanded=False):
        display_result = {k: v for k, v in result.items() if k not in ["error"]}
        st.json(display_result)

else:
    # Landing state
    st.markdown("""
    <div style="text-align: center; padding: 4rem 2rem;">
        <h2 style="color: #7b2ff7;">Welcome to PCA-MSE</h2>
        <p style="color: #00d2ff; font-size: 1rem;">Predictive & Compliant Agent with Multi-Stakeholder Explainability</p>
        <p style="color: #8888aa; font-size: 1.1rem; max-width: 600px; margin: 1rem auto;">
            Select a client profile from the sidebar, adjust the
            <strong>Financial Literacy Level</strong>, then click
            <strong>"🚀 Generate Financial Plan"</strong> to see the
            PCA-MSE agent in action.
        </p>
        <div style="display: flex; justify-content: center; gap: 1.5rem; margin-top: 2rem; flex-wrap: wrap;">
            <div class="metric-card" style="width: 180px;">
                <div class="label">Architecture</div>
                <div class="value" style="font-size: 0.9rem;">ReAct + LangGraph</div>
            </div>
            <div class="metric-card" style="width: 180px; border-color: #00d2ff;">
                <div class="label">PCA-MSE</div>
                <div class="value" style="font-size: 0.9rem;">Dual-Layer XAI</div>
            </div>
            <div class="metric-card" style="width: 180px;">
                <div class="label">Explainability</div>
                <div class="value" style="font-size: 0.9rem;">SHAP + Symbolic + LLM</div>
            </div>
            <div class="metric-card" style="width: 180px;">
                <div class="label">Compliance</div>
                <div class="value" style="font-size: 0.9rem;">11 Codified Rules</div>
            </div>
            <div class="metric-card" style="width: 180px;">
                <div class="label">Modules</div>
                <div class="value" style="font-size: 0.9rem;">5 Integrated</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

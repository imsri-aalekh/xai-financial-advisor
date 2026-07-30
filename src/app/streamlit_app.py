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
from datetime import datetime
from pathlib import Path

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
from src.app.text_parser import validate_financial_input, extract_fields_from_text


# ── Pronoun Helper ────────────────────────────────────────────────────────────
def get_pronouns(gender: str) -> dict[str, str]:
    """Return pronoun set based on gender selection."""
    if gender == "Male":
        return {"subject": "He", "object": "him", "possessive": "his",
                "subject_lower": "he", "reflexive": "himself"}
    elif gender == "Female":
        return {"subject": "She", "object": "her", "possessive": "her",
                "subject_lower": "she", "reflexive": "herself"}
    else:
        return {"subject": "They", "object": "them", "possessive": "their",
                "subject_lower": "they", "reflexive": "themselves"}


def save_user_session(client_profile: dict, result: dict) -> None:
    """Save user session data for future training."""
    sessions_dir = Path(__file__).parent.parent.parent / "data" / "user_sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    session_file = sessions_dir / "sessions.jsonl"

    entry = {
        "timestamp": datetime.now().isoformat(),
        "client_profile": client_profile,
        "plan_rating": result.get("final_plan", {}).get("plan_rating", ""),
        "risk_category": result.get("risk_assessment", {}).get("risk_category", ""),
        "compliance_verdict": result.get("compliance_report", {}).get("overall_verdict", ""),
        "recalibration_count": result.get("recalibration_count", 0),
    }

    with open(session_file, "a") as f:
        f.write(json.dumps(entry, default=str) + "\n")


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
        background-color: #f8f9fa;
        color: #333333;
    }

    /* ── Light Sidebar ── */
    div[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e9ecef;
    }

    /* ── Header ── */
    .main-header {
        background: #ffffff;
        padding: 2rem 2.5rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        color: #333333;
        border: 1px solid #e9ecef;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
        text-align: center;
    }
    .main-header h1 {
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        color: #0f295b;
    }
    .main-header p {
        color: #6c757d;
        margin-top: 0.5rem;
        font-size: 1rem;
    }
    .main-header .version-tag {
        display: inline-block;
        color: #1cb78d;
        background: #e8f8f3;
        border: 1px solid #1cb78d;
        padding: 0.2rem 0.75rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        margin-top: 0.75rem;
    }

    /* ── Metric Cards ── */
    .metric-card {
        background: #ffffff;
        padding: 1.25rem;
        border-radius: 12px;
        border: 1px solid #e9ecef;
        text-align: center;
        transition: transform 0.2s, box-shadow 0.2s;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(0, 0, 0, 0.08);
    }
    .metric-card .label {
        color: #6c757d;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 0.25rem;
        font-weight: 600;
    }
    .metric-card .value {
        color: #0f295b;
        font-size: 1.6rem;
        font-weight: 700;
    }
    .metric-card .sub {
        color: #1cb78d;
        font-size: 0.8rem;
        font-weight: 500;
        margin-top: 0.25rem;
    }

    /* ── Reasoning Steps ── */
    .reasoning-step {
        background: #ffffff;
        border-left: 4px solid #0f295b;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
        border-radius: 0 8px 8px 0;
        font-size: 0.95rem;
        box-shadow: 0 2px 6px rgba(0,0,0,0.03);
        border: 1px solid #e9ecef;
        border-left: 4px solid #0f295b;
    }
    .reasoning-step.PCA-step {
        border-left-color: #1cb78d;
    }
    .reasoning-step .step-header {
        color: #0f295b;
        font-weight: 700;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .reasoning-step.PCA-step .step-header { color: #1cb78d; }
    .reasoning-step .thought { color: #495057; }
    .reasoning-step .action { color: #d97706; font-weight: 500; }
    .reasoning-step .observation { color: #059669; font-weight: 500; }

    .plan-rating-strong { color: #059669; font-size: 1.5rem; font-weight: 700; }
    .plan-rating-moderate { color: #d97706; font-size: 1.5rem; font-weight: 700; }
    .plan-rating-risk { color: #dc2626; font-size: 1.5rem; font-weight: 700; }

    .recommendation-item {
        background: #ffffff;
        padding: 1rem 1.25rem;
        border-radius: 8px;
        margin-bottom: 0.75rem;
        border: 1px solid #e9ecef;
        font-size: 0.95rem;
        box-shadow: 0 1px 4px rgba(0,0,0,0.02);
    }

    /* ── Compliance ── */
    .compliance-pass {
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-radius: 12px;
        padding: 1.25rem;
        margin-bottom: 0.75rem;
        color: #166534;
    }
    .compliance-fail {
        background: #fef2f2;
        border: 1px solid #fecaca;
        border-radius: 12px;
        padding: 1.25rem;
        margin-bottom: 0.75rem;
        color: #991b1b;
    }
    .compliance-warn {
        background: #fffbeb;
        border: 1px solid #fde68a;
        border-radius: 12px;
        padding: 1.25rem;
        margin-bottom: 0.75rem;
        color: #92400e;
    }

    /* ── XAI Layers ── */
    .educator-box {
        background: #f8fafc;
        border: 2px solid #94a3b8;
        border-radius: 12px;
        padding: 1.5rem 2rem;
        font-size: 1rem;
        line-height: 1.7;
        color: #334155;
    }
    .auditor-box {
        background: #fafaf9;
        border: 2px solid #d6d3d1;
        border-radius: 12px;
        padding: 1.5rem 2rem;
        font-family: 'Courier New', monospace;
        font-size: 0.85rem;
        line-height: 1.6;
        color: #57534e;
    }

    /* ── Counterfactuals ── */
    .cf-card {
        background: #ffffff;
        border: 1px solid #e9ecef;
        border-radius: 12px;
        padding: 1.25rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    }
    .cf-card.at-risk {
        border-color: #fecaca;
        background: #fef2f2;
    }
    .cf-card .cf-label {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        color: #059669;
        font-weight: 700;
    }
    .cf-card .cf-change {
        font-size: 1.2rem;
        color: #0f295b;
        font-weight: 700;
        margin: 0.4rem 0;
    }
    .cf-card .cf-impact {
        font-size: 0.9rem;
        color: #495057;
    }

    /* ── Market Events ── */
    .event-card {
        background: #ffffff;
        border: 1px solid #e9ecef;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 12px rgba(0,0,0,0.05);
    }
    .event-card .event-headline {
        font-size: 1.1rem;
        font-weight: 700;
        color: #0f295b;
    }
    .event-card .event-severity {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        margin-bottom: 0.75rem;
    }
    .event-card .sev-high { background: #fee2e2; color: #dc2626; border: 1px solid #fecaca; }
    .event-card .sev-moderate { background: #fef3c7; color: #d97706; border: 1px solid #fde68a; }
    .event-card .sev-low { background: #d1fae5; color: #059669; border: 1px solid #a7f3d0; }

    /* ── Graph Nodes ── */
    .graph-node {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        background: #ffffff;
        border: 2px solid #cbd5e1;
        border-radius: 12px;
        padding: 0.6rem 1rem;
        font-size: 0.85rem;
        font-weight: 600;
        color: #334155;
        box-shadow: 0 2px 4px rgba(0,0,0,0.02);
    }
    .graph-node.active { border-color: #059669; color: #059669; background: #ecfdf5; }
    .graph-node.PCA { border-color: #0f295b; color: #0f295b; background: #f1f5f9; }
    .graph-arrow { color: #94a3b8; font-size: 1.2rem; margin: 0 0.3rem; }

    /* ── Sidebar Utilities ── */
    .text-input-hint {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        font-size: 0.82rem;
        color: #475569;
        line-height: 1.6;
        margin-bottom: 0.75rem;
    }
    .text-input-hint strong {
        color: #334155;
        display: block;
        margin-bottom: 0.4rem;
    }
    .or-divider {
        display: flex;
        align-items: center;
        text-align: center;
        color: #94a3b8;
        margin: 1.75rem 0;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .or-divider::before, .or-divider::after {
        content: '';
        flex: 1;
        border-bottom: 1px solid #e2e8f0;
    }
    .or-divider::before { margin-right: 1em; }
    .or-divider::after { margin-left: 1em; }
</style>
""", unsafe_allow_html=True)


# ─── Load Personas ────────────────────────────────────────────────────────────
@st.cache_data
def load_personas():
    path = SYNTHETIC_DATA_DIR / "client_personas.json"
    with open(path) as f:
        return json.load(f)


# ─── Session State Defaults ───────────────────────────────────────────────────
_DEFAULTS = {
    "ss_name": "", "ss_age": 35, "ss_gender": "Prefer not to say",
    "ss_income": 100000, "ss_expenses": 5000, "ss_savings": 100000,
    "ss_contribution": 2000, "ss_ret_age": 65, "ss_risk": 50,
    "ss_experience": 5, "ss_filing": "single", "ss_401k": True,
    "ss_match": 4.0, "ss_ira": False, "ss_debt": 0,
    "ss_literacy": 3, "ss_dependents": 0, "ss_freetext": "",
    "last_result": None, "last_profile": None,
    "last_freetext": "",  # Tracks when text actually changes (flicker fix)
}
for key, default in _DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = default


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

    # ── Free-text input ───────────────────────────────────────────────────
    st.markdown("### 💬 Describe Your Situation")
    st.markdown("""
    <div class="text-input-hint">
        <strong>Describe your finances in plain English — we'll auto-extract the values:</strong>
        Basic Info: Age, Gender, Annual Income, Monthly Expenses<br/>
        Savings &amp; Investments: Current Savings, Monthly Contribution<br/>
        Retirement &amp; Risk: Target Retirement Age, Risk Tolerance<br/>
        Tax &amp; Accounts: Filing Status, 401(k), IRA, Debt, Dependents
    </div>
    """, unsafe_allow_html=True)
    freetext = st.text_area(
        "Your financial situation",
        value=st.session_state.ss_freetext,
        height=140,
        label_visibility="collapsed",
    )
    st.session_state.ss_freetext = freetext

    # Validate and extract — only when text actually changes
    text_extracted = {}
    freetext_changed = freetext.strip() and freetext != st.session_state.last_freetext
    if freetext.strip():
        is_valid, validation_msg = validate_financial_input(freetext)
        if is_valid:
            if validation_msg:
                st.caption(validation_msg)
            text_extracted = extract_fields_from_text(freetext)
            if text_extracted:
                st.caption(f"📋 Auto-detected: {', '.join(text_extracted.keys())}")
        else:
            st.warning(validation_msg)

    # Apply persona or text-extracted values to session state BEFORE widgets render.
    # This is the key to fixing the +/- flicker: we write to session_state first,
    # then widgets read via key= binding. We never pass value= to widgets.
    if selected != "Custom Input":
        _field_map = [
            ("name", "ss_name"), ("gender", "ss_gender"), ("age", "ss_age"),
            ("income", "ss_income"), ("monthly_expenses", "ss_expenses"),
            ("current_savings", "ss_savings"), ("monthly_contribution", "ss_contribution"),
            ("retirement_age", "ss_ret_age"), ("risk_tolerance_score", "ss_risk"),
            ("investment_experience_years", "ss_experience"),
            ("filing_status", "ss_filing"), ("has_401k", "ss_401k"),
            ("employer_match_pct", "ss_match"), ("has_ira", "ss_ira"),
            ("debt_total", "ss_debt"), ("dependents", "ss_dependents"),
            ("literacy_level", "ss_literacy"),
        ]
        for field, ss_key in _field_map:
            if field in client:
                val = client[field]
                if ss_key == "ss_match":
                    val = float(val)
                st.session_state[ss_key] = val

    elif freetext_changed and text_extracted:
        # Only override when user actually edited the text box
        st.session_state.last_freetext = freetext
        _field_map = [
            ("name", "ss_name"), ("gender", "ss_gender"), ("age", "ss_age"),
            ("income", "ss_income"), ("monthly_expenses", "ss_expenses"),
            ("current_savings", "ss_savings"), ("monthly_contribution", "ss_contribution"),
            ("retirement_age", "ss_ret_age"), ("risk_tolerance_score", "ss_risk"),
            ("investment_experience_years", "ss_experience"),
            ("filing_status", "ss_filing"), ("has_401k", "ss_401k"),
            ("employer_match_pct", "ss_match"), ("has_ira", "ss_ira"),
            ("debt_total", "ss_debt"), ("dependents", "ss_dependents"),
        ]
        for field, ss_key in _field_map:
            if field in text_extracted:
                st.session_state[ss_key] = text_extracted[field]

    # ── OR Divider ────────────────────────────────────────────────────────
    st.markdown('<div class="or-divider">OR Enter Manually</div>', unsafe_allow_html=True)

    # ── Manual Inputs (using key= binding — no value= override) ──────────
    st.markdown("### Basic Information")
    st.text_input("Name", key="ss_name")
    st.selectbox(
        "Gender",
        ["Male", "Female", "Non-binary", "Prefer not to say"],
        key="ss_gender",
    )
    st.number_input("Age", 18, 85, key="ss_age")
    st.number_input("Annual Income ($)", 0, 1000000, step=5000, key="ss_income")
    st.number_input("Monthly Expenses ($)", 0, 50000, step=500, key="ss_expenses")

    st.markdown("### Savings & Investments")
    st.number_input("Current Savings ($)", 0, 10000000, step=10000, key="ss_savings")
    st.number_input("Monthly Contribution ($)", 0, 20000, step=250, key="ss_contribution")

    st.markdown("### Retirement & Risk")
    st.number_input("Target Retirement Age", 40, 80, key="ss_ret_age")
    st.slider(
        "Risk Tolerance Score", 0, 100,
        help="0 = Very Conservative, 100 = Very Aggressive",
        key="ss_risk",
    )
    st.number_input("Investment Experience (years)", 0, 50, key="ss_experience")

    st.markdown("### Tax & Accounts")
    st.selectbox("Filing Status", ["single", "married"], key="ss_filing")
    st.checkbox("Has 401(k)", key="ss_401k")
    st.number_input("Employer Match (%)", 0.0, 10.0, step=0.5, key="ss_match")
    st.checkbox("Has IRA", key="ss_ira")
    st.number_input("Total Debt ($)", 0, 1000000, step=5000, key="ss_debt")
    st.number_input("Dependents", 0, 10, key="ss_dependents")

    # ── PCA-MSE: Literacy Level ──────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🧠 PCA-MSE Settings")
    st.slider(
        "Financial Literacy Level",
        1, 5,
        help="1 = Beginner (simple language) → 5 = Expert (technical detail)",
        key="ss_literacy",
    )
    literacy_labels = {1: "Beginner", 2: "Basic", 3: "Intermediate", 4: "Advanced", 5: "Expert"}
    st.caption(f"Level {st.session_state.ss_literacy}: {literacy_labels[st.session_state.ss_literacy]}")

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
    <h1>🧠 PCA-MSE Retirement Advisor</h1>
    <p>Predictive & Compliant Agent with Multi-Stakeholder Explainability</p>
    <p style="font-size: 0.85rem; color: #94a3b8;">Aalekh Srivastava · BITS Pilani WILP · M.Tech AI & ML Dissertation</p>
    <span class="version-tag">v2.0 · Dual-Layer XAI</span>
</div>
""", unsafe_allow_html=True)


if run_button:
    # Build client profile from session state
    pronouns = get_pronouns(st.session_state.ss_gender)
    client_profile = {
        "id": "CUSTOM" if selected == "Custom Input" else client.get("id", ""),
        "name": st.session_state.ss_name or "Client",
        "age": st.session_state.ss_age,
        "gender": st.session_state.ss_gender,
        "pronouns": pronouns,
        "income": st.session_state.ss_income,
        "monthly_expenses": st.session_state.ss_expenses,
        "current_savings": st.session_state.ss_savings,
        "monthly_contribution": st.session_state.ss_contribution,
        "retirement_age": st.session_state.ss_ret_age,
        "risk_tolerance_score": st.session_state.ss_risk,
        "investment_experience_years": st.session_state.ss_experience,
        "filing_status": st.session_state.ss_filing,
        "has_401k": st.session_state.ss_401k,
        "employer_match_pct": st.session_state.ss_match,
        "has_ira": st.session_state.ss_ira,
        "debt_total": st.session_state.ss_debt,
        "dependents": st.session_state.ss_dependents,
        "goals": client.get("goals", ["Retirement planning"]),
        "literacy_level": st.session_state.ss_literacy,
    }

    # Run agent with spinner
    with st.spinner("🧠 PCA-MSE agent is reasoning through your financial plan..."):
        result = run_agent(client_profile)

    # Persist result and profile in session state
    st.session_state.last_result = result
    st.session_state.last_profile = client_profile

    # Save session data for training
    try:
        save_user_session(client_profile, result)
    except Exception:
        pass  # Non-critical — don't break UI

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

elif st.session_state.last_result is not None:
    # Re-display last result from session state (survives Streamlit reruns)
    result = st.session_state.last_result
    client_profile = st.session_state.last_profile
    plan = result.get("final_plan", {})
    if plan:
        st.info("📌 Showing your last analysis. Click **Generate Financial Plan** to run again.")
        # Re-render the full results (Streamlit re-renders on every interaction)
        # The result display code above handles this automatically on the next rerun

else:
    # Landing state
    st.markdown("""
    <div style="text-align: center; padding: 4rem 2rem;">
        <h2 style="color: #0f295b; font-weight: 700; font-size: 2.5rem; margin-bottom: 0.5rem;">Plan for your <span style="color: #1cb78d;">Retirement</span></h2>
        <p style="color: #6c757d; font-size: 1.1rem; max-width: 600px; margin: 0 auto 2rem; line-height: 1.7;">
            Get personalized, academically rigorous financial advice powered by explainable AI.
            Select a profile or describe your situation in the sidebar, then click
            <strong style="color: #0f295b;">Generate Financial Plan</strong>.
        </p>
        <div style="display: flex; justify-content: center; gap: 1.25rem; margin-top: 2.5rem; flex-wrap: wrap;">
            <div class="metric-card" style="width: 170px;">
                <div class="label">Architecture</div>
                <div class="value" style="font-size: 0.95rem;">ReAct + LangGraph</div>
            </div>
            <div class="metric-card" style="width: 170px;">
                <div class="label">XAI Framework</div>
                <div class="value" style="font-size: 0.95rem;">Dual-Layer</div>
            </div>
            <div class="metric-card" style="width: 170px;">
                <div class="label">Explainability</div>
                <div class="value" style="font-size: 0.95rem;">SHAP + Symbolic</div>
            </div>
            <div class="metric-card" style="width: 170px;">
                <div class="label">Compliance</div>
                <div class="value" style="font-size: 0.95rem;">11 Rules</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


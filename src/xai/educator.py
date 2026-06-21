"""
Layer 1: The Educator — LLM-Powered Natural Language Explanations
==================================================================
NSARA-Dx Module 4a. Translates symbolic rule traces and portfolio
decisions into personalized, educational natural language advice.

This directly addresses:
    - Gap 1 (Expertise Mismatch): XAI outputs designed for engineers → plain language
    - Gap 7 (Absence of Educational XAI): Explanations that teach, not just justify

The Adaptive Literacy Module adjusts explanation depth based on the
client's financial literacy level (1=beginner to 5=expert).

References:
    - Litty (2024) — Transparency-trust loop (Paper 4)
    - IJFMR (2026) — XAI as educational tool (Paper 23)
    - Wilson (2025) — Multi-stakeholder explainability (Paper 5)
"""

from typing import Any
import os


# ── Adaptive Literacy Templates ──────────────────────────────────────────────

LITERACY_PROMPTS = {
    1: (  # Beginner — simple analogies, no jargon
        "You are a friendly financial advisor explaining investment decisions to someone "
        "who has never invested before. Use simple everyday analogies (like 'think of it "
        "like a savings jar'), avoid ALL financial jargon, and focus on how this helps "
        "their personal life goals. Keep it warm and encouraging. Use short sentences."
    ),
    2: (  # Basic — some terms, defined inline
        "You are a patient financial advisor explaining decisions to someone with basic "
        "financial knowledge. You can use terms like 'stocks', 'bonds', and 'portfolio' "
        "but briefly define any technical concepts in parentheses. Focus on the 'why' "
        "behind each decision and how it connects to their specific goals."
    ),
    3: (  # Intermediate — standard financial terms
        "You are a professional financial advisor providing a clear explanation. Use "
        "standard financial terms (equities, fixed income, allocation, diversification) "
        "without definitions. Explain the reasoning behind portfolio decisions, including "
        "risk-return trade-offs and market context. Be concise but thorough."
    ),
    4: (  # Advanced — quantitative detail
        "You are briefing a financially sophisticated client. Include specific numbers, "
        "percentages, risk metrics (Sharpe ratio, volatility), and reference the specific "
        "rules that drove decisions (e.g., 'Rule R-01 triggered due to age-risk ceiling'). "
        "Be precise and data-driven."
    ),
    5: (  # Expert — technical with rule references
        "You are providing a technical briefing to a finance professional. Include exact "
        "rule IDs, constraint boundaries, SHAP feature attributions, and regulatory "
        "references (EU AI Act Article 13, MiFID II). Use quantitative language and "
        "reference the symbolic trace directly. Format key metrics in a structured way."
    ),
}


def _build_educator_prompt(
    client: dict[str, Any],
    portfolio: dict[str, Any],
    risk_assessment: dict[str, Any],
    symbolic_trace: list[dict[str, Any]],
    compliance_report: dict[str, Any],
    shap_result: dict[str, Any] | None = None,
) -> str:
    """
    Build the full LLM prompt for generating Layer 1 explanation.

    Combines the literacy-level system prompt with structured context
    from the symbolic trace, portfolio data, and SHAP values.
    """
    literacy_level = client.get("literacy_level", 3)
    system_prompt = LITERACY_PROMPTS.get(literacy_level, LITERACY_PROMPTS[3])

    # Build context from symbolic trace
    rules_triggered = [
        r for r in symbolic_trace
        if r["verdict"] in ("FAIL", "WARNING")
    ]
    rules_passed = [r for r in symbolic_trace if r["verdict"] == "PASS"]

    context = f"""
CLIENT PROFILE:
- Name: {client.get('name', 'Client')}
- Age: {client.get('age')}
- Retirement Age: {client.get('retirement_age')} ({client.get('retirement_age', 65) - client.get('age', 0)} years away)
- Annual Income: ${client.get('income', 0):,.0f}
- Current Savings: ${client.get('current_savings', 0):,.0f}
- Monthly Contribution: ${client.get('monthly_contribution', 0):,.0f}
- Risk Tolerance: {risk_assessment.get('risk_category', 'Moderate')} (score: {risk_assessment.get('composite_score', 50)}/100)
- Goals: {', '.join(client.get('goals', ['General planning']))}

PORTFOLIO DECISION:
- Equity Allocation: {portfolio.get('total_equity_pct', 0)}%
- Fixed Income: {portfolio.get('total_fixed_pct', 0)}%
- Asset Breakdown: {portfolio.get('allocation', {})}
- Expected Annual Return: {portfolio.get('metrics', {}).get('expected_annual_return_pct', 'N/A')}
- Portfolio Volatility: {portfolio.get('metrics', {}).get('portfolio_volatility_pct', 'N/A')}
- Sharpe Ratio: {portfolio.get('metrics', {}).get('sharpe_ratio', 'N/A')}

COMPLIANCE STATUS: {compliance_report.get('overall_verdict', 'UNKNOWN')}
- Rules Passed: {compliance_report.get('rules_passed', 0)}/{compliance_report.get('total_rules_evaluated', 0)}
- Rules Failed: {compliance_report.get('rules_failed', 0)}
- Warnings: {compliance_report.get('rules_warned', 0)}
"""

    if rules_triggered:
        context += "\nRULES TRIGGERED:\n"
        for r in rules_triggered:
            context += f"- [{r['rule_id']}] {r['description']} → {r['verdict']}\n"

    if shap_result:
        context += "\nKEY FACTORS (SHAP Attribution):\n"
        for feat in shap_result.get("sorted_features", [])[:4]:
            context += (
                f"- {feat['feature']}: {feat['shap_value']:+.2f} "
                f"({feat['direction']})\n"
            )

    return system_prompt, context


def generate_educator_explanation(
    client: dict[str, Any],
    portfolio: dict[str, Any],
    risk_assessment: dict[str, Any],
    symbolic_trace: list[dict[str, Any]],
    compliance_report: dict[str, Any],
    shap_result: dict[str, Any] | None = None,
    retirement_projection: dict[str, Any] | None = None,
) -> str:
    """
    Generate Layer 1 (The Educator) explanation.

    LLM Priority: Ollama (local) → OpenAI (API) → Template (no LLM).

    Args:
        client: Client profile data.
        portfolio: Portfolio allocation result.
        risk_assessment: Risk profiler output.
        symbolic_trace: Symbolic rule evaluation trace.
        compliance_report: Overall compliance verdict.
        shap_result: Optional SHAP feature attributions.
        retirement_projection: Optional retirement simulation result.

    Returns:
        Human-readable, personalized explanation string.
    """
    system_prompt, context = _build_educator_prompt(
        client, portfolio, risk_assessment,
        symbolic_trace, compliance_report, shap_result,
    )

    # Determine LLM provider
    from src.config import EDUCATOR_LLM_PROVIDER

    # Priority 1: Ollama (local, free)
    if EDUCATOR_LLM_PROVIDER in ("ollama", "auto"):
        try:
            return _generate_with_ollama(system_prompt, context, retirement_projection)
        except Exception:
            pass  # Fall through

    # Priority 2: OpenAI (cloud, paid)
    if EDUCATOR_LLM_PROVIDER in ("openai", "auto"):
        api_key = os.getenv("OPENAI_API_KEY", "")
        if api_key and len(api_key) > 10:
            try:
                return _generate_with_openai(system_prompt, context, retirement_projection)
            except Exception:
                pass  # Fall through

    # Priority 3: Template (always works, no LLM)
    return _generate_with_template(
        client, portfolio, risk_assessment,
        symbolic_trace, compliance_report, shap_result,
        retirement_projection,
    )


def _generate_with_ollama(
    system_prompt: str,
    context: str,
    retirement_projection: dict[str, Any] | None = None,
) -> str:
    """Generate explanation using Ollama (local Llama 3)."""
    from langchain_ollama import ChatOllama
    from langchain_core.messages import SystemMessage, HumanMessage
    from src.config import OLLAMA_MODEL, OLLAMA_BASE_URL

    llm = ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.7,
        num_predict=800,
    )

    retirement_context = ""
    if retirement_projection:
        retirement_context = (
            f"\n\nRETIREMENT OUTLOOK:\n"
            f"- Success Probability: {retirement_projection.get('success_probability', 'N/A')}%\n"
            f"- Income Replacement: {retirement_projection.get('income_replacement_pct', 'N/A')}\n"
        )

    user_msg = (
        f"Based on the following data, generate a personalized explanation "
        f"of the portfolio decisions for this client. Address them by name. "
        f"Explain WHAT was decided, WHY it was decided (linking to their "
        f"specific goals and life situation), and HOW it helps them.\n\n"
        f"{context}{retirement_context}"
    )

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_msg),
    ])
    return f"[Generated by Llama 3 via Ollama]\n\n{response.content}"


def _generate_with_openai(
    system_prompt: str,
    context: str,
    retirement_projection: dict[str, Any] | None = None,
) -> str:
    """Generate explanation using OpenAI GPT-4o."""
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import SystemMessage, HumanMessage

    llm = ChatOpenAI(model="gpt-4o", temperature=0.7, max_tokens=800)

    retirement_context = ""
    if retirement_projection:
        retirement_context = (
            f"\n\nRETIREMENT OUTLOOK:\n"
            f"- Success Probability: {retirement_projection.get('success_probability', 'N/A')}%\n"
            f"- Income Replacement: {retirement_projection.get('income_replacement_pct', 'N/A')}\n"
        )

    user_msg = (
        f"Based on the following data, generate a personalized explanation "
        f"of the portfolio decisions for this client. Address them by name. "
        f"Explain WHAT was decided, WHY it was decided (linking to their "
        f"specific goals and life situation), and HOW it helps them.\n\n"
        f"{context}{retirement_context}"
    )

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_msg),
    ])
    return f"[Generated by GPT-4o]\n\n{response.content}"


def _generate_with_template(
    client: dict[str, Any],
    portfolio: dict[str, Any],
    risk_assessment: dict[str, Any],
    symbolic_trace: list[dict[str, Any]],
    compliance_report: dict[str, Any],
    shap_result: dict[str, Any] | None = None,
    retirement_projection: dict[str, Any] | None = None,
) -> str:
    """
    Template-based explanation generator (no LLM required).
    Adapts depth based on literacy_level.
    """
    name = client.get("name", "Client")
    age = client.get("age", 0)
    ret_age = client.get("retirement_age", 65)
    years = ret_age - age
    literacy = client.get("literacy_level", 3)
    risk_cat = risk_assessment.get("risk_category", "Moderate")
    equity_pct = portfolio.get("total_equity_pct", 0)
    fixed_pct = portfolio.get("total_fixed_pct", 0)
    goals = client.get("goals", ["financial security"])

    lines = []
    lines.append(f"📋 Financial Plan Explanation for {name}")
    lines.append("=" * 50)

    # ── Opening ──────────────────────────────────────────────────────────
    if literacy <= 2:
        lines.append(
            f"\nHi {name.split()[0]}! 👋 Here's a simple breakdown of your "
            f"investment plan. Think of your portfolio like a balanced meal — "
            f"you need different types of 'food groups' (investments) to stay "
            f"healthy financially.\n"
        )
    else:
        lines.append(
            f"\nDear {name}, below is a detailed explanation of your "
            f"portfolio allocation and the rationale behind each decision.\n"
        )

    # ── Risk Profile ─────────────────────────────────────────────────────
    if literacy <= 2:
        risk_analogy = {
            "Conservative": "careful and steady — like a savings account that grows slowly but safely",
            "Moderately Conservative": "mostly careful with a little bit of growth potential",
            "Moderate": "balanced — a mix of safe and growth investments",
            "Moderately Aggressive": "growth-focused — willing to accept some ups and downs",
            "Aggressive": "bold and growth-focused — comfortable with big swings for bigger potential gains",
        }
        lines.append(f"🎯 Your Investment Style: {risk_cat}")
        lines.append(f"   This means you're {risk_analogy.get(risk_cat, 'balanced')}.\n")
    elif literacy >= 4:
        lines.append(f"🎯 Risk Profile: {risk_cat} (composite score: {risk_assessment.get('composite_score', 'N/A')}/100)")
        if shap_result:
            lines.append("   Key contributing factors (SHAP attribution):")
            for feat in shap_result.get("sorted_features", [])[:3]:
                lines.append(f"     • {feat['feature']}: {feat['shap_value']:+.2f} ({feat['direction']})")
        lines.append("")
    else:
        lines.append(f"🎯 Risk Profile: {risk_cat}")
        lines.append(f"   With {years} years until retirement, this profile balances growth with safety.\n")

    # ── Portfolio Allocation ──────────────────────────────────────────────
    if literacy <= 2:
        lines.append(f"💰 How We're Investing Your Money:")
        lines.append(f"   • {equity_pct}% in growth investments (stocks) — these can grow faster but bounce around more")
        lines.append(f"   • {fixed_pct}% in stable investments (bonds & cash) — these grow slower but are much steadier")
        lines.append(f"\n   Because you have {years} years until retirement at age {ret_age},")
        if years > 15:
            lines.append(f"   we have more room for growth investments since you have time to ride out any bumps.\n")
        else:
            lines.append(f"   we're keeping things more stable to protect what you've built.\n")
    elif literacy >= 4:
        lines.append(f"💰 Portfolio Allocation: {equity_pct}% Equity / {fixed_pct}% Fixed Income")
        alloc = portfolio.get("allocation", {})
        for asset, weight in alloc.items():
            bar = "█" * int(weight * 40)
            lines.append(f"   {asset:<15} {weight * 100:5.1f}%  {bar}")
        metrics = portfolio.get("metrics", {})
        lines.append(f"\n   Expected Return: {metrics.get('expected_annual_return_pct', 'N/A')}")
        lines.append(f"   Volatility: {metrics.get('portfolio_volatility_pct', 'N/A')}")
        lines.append(f"   Sharpe Ratio: {metrics.get('sharpe_ratio', 'N/A')}\n")
    else:
        lines.append(f"💰 Portfolio: {equity_pct}% stocks / {fixed_pct}% bonds & cash")
        lines.append(f"   This mix is designed for your {risk_cat.lower()} risk profile with {years} years to retirement.\n")

    # ── Compliance ────────────────────────────────────────────────────────
    verdict = compliance_report.get("overall_verdict", "UNKNOWN")
    if verdict == "COMPLIANT":
        lines.append(f"✅ Compliance: All {compliance_report.get('total_rules_evaluated', 0)} regulatory rules satisfied.")
        if literacy >= 4:
            lines.append(f"   EU AI Act Article 13: SATISFIED")
    else:
        lines.append(f"⚠️  Compliance: {compliance_report.get('rules_failed', 0)} rule(s) require attention.")
        for v in compliance_report.get("violations", []):
            if literacy <= 2:
                lines.append(f"   • We need to adjust: {v.get('remediation', '')}")
            else:
                lines.append(f"   • [{v['rule_id']}] {v['description']}")
    lines.append("")

    # ── Retirement Outlook ────────────────────────────────────────────────
    if retirement_projection:
        success = retirement_projection.get("success_probability", 0)
        if literacy <= 2:
            if success >= 75:
                lines.append(f"🏖️  Retirement Outlook: Looking great! You're on track. 🎉")
                lines.append(f"   Out of 1,000 possible futures we simulated, {success}% show you meeting your goals.")
            elif success >= 50:
                lines.append(f"⚡ Retirement Outlook: Good progress, but there's room to improve.")
                lines.append(f"   You have about a {success}% chance of meeting your retirement goals.")
            else:
                lines.append(f"⚠️  Retirement Outlook: We should talk about ways to improve your plan.")
                lines.append(f"   Currently, there's a {success}% chance of meeting your goals — let's boost that!")
        else:
            lines.append(f"🏖️  Retirement Probability: {success}%")
            if retirement_projection.get("income_replacement_pct"):
                lines.append(f"   Income Replacement: {retirement_projection['income_replacement_pct']}")
        lines.append("")

    # ── Goals Connection ──────────────────────────────────────────────────
    lines.append(f"🎯 Your Goals: {', '.join(goals)}")
    if literacy <= 2:
        lines.append(f"   Every decision above was made to help you achieve these goals.\n")
    else:
        lines.append(f"   All allocation decisions are optimized for these objectives.\n")

    return "\n".join(lines)

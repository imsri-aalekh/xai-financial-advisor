"""
Agent Nodes
===========
Defines the individual processing nodes for the LangGraph financial advisor.
Each node implements one step of the ReAct-style reasoning loop:
    Thought → Action (tool call) → Observation (tool output)

The nodes are designed to be modular and independently testable,
following the architecture taxonomy from Wang et al. (2024).

References:
    - Yao et al. (2023). ReAct: Synergizing Reasoning and Acting in LLMs.
    - Wang et al. (2024). A Survey on LLM-based Autonomous Agents.
"""

from typing import Any
from src.tools.risk_profiler import assess_risk_profile
from src.tools.asset_allocator import allocate_portfolio
from src.tools.retirement_calculator import project_retirement
from src.tools.tax_estimator import estimate_taxes


def _add_reasoning_step(
    state: dict[str, Any],
    step_name: str,
    thought: str,
    action: str,
    observation: str,
) -> list[dict[str, str]]:
    """Append a ReAct-style reasoning step to the trace."""
    trace = state.get("reasoning_trace", [])
    step_num = len(trace) + 1
    trace.append({
        "step": step_num,
        "name": step_name,
        "thought": thought,
        "action": action,
        "observation": observation,
    })
    return trace


# ─── Node 1: Analyze Client ──────────────────────────────────────────────────

def analyze_client_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    Entry node: Validates client data and initiates the planning process.
    ReAct Thought: "I need to understand the client's profile before making
    any recommendations."
    """
    client = state["client"]

    thought = (
        f"I have received a client profile for {client.get('name', 'Unknown')}. "
        f"They are {client['age']} years old with an annual income of "
        f"${client['income']:,.0f} and want to retire at age {client['retirement_age']}. "
        f"I need to first assess their risk tolerance to determine the right "
        f"investment strategy."
    )

    action = "Validating client data and preparing for risk assessment."

    # Validate key fields
    required = ["age", "income", "retirement_age", "current_savings", "monthly_contribution"]
    missing = [f for f in required if f not in client]
    if missing:
        return {
            "error": f"Missing required fields: {missing}",
            "plan_status": "needs_revision",
        }

    observation = (
        f"Client profile validated. {client.get('name', 'Client')} is "
        f"{client['retirement_age'] - client['age']} years from retirement "
        f"with ${client['current_savings']:,.0f} in current savings. "
        f"Goals: {', '.join(client.get('goals', ['General retirement planning']))}. "
        f"Proceeding to risk assessment."
    )

    return {
        "reasoning_trace": _add_reasoning_step(
            state, "Client Analysis", thought, action, observation
        ),
        "current_step": 1,
        "plan_status": "in_progress",
    }


# ─── Node 2: Risk Assessment ─────────────────────────────────────────────────

def risk_assessment_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    Calls the Risk Profiler tool and records the assessment.
    ReAct Action: Call risk_profiler with client data.
    """
    client = state["client"]

    thought = (
        f"To recommend an appropriate portfolio, I need to assess "
        f"{client.get('name', 'the client')}'s risk tolerance. I'll evaluate "
        f"multiple factors: age ({client['age']}), income (${client['income']:,.0f}), "
        f"investment experience ({client.get('investment_experience_years', 0)} years), "
        f"self-reported risk score ({client.get('risk_tolerance_score', 50)}/100), "
        f"and time horizon ({client['retirement_age'] - client['age']} years)."
    )

    action = "Calling Risk Profiler tool with client profile data."

    # ── Execute Tool ──────────────────────────────────────────────────────
    risk_result = assess_risk_profile(client)

    observation = (
        f"Risk assessment complete. {risk_result['reasoning']}\n"
        f"  Composite score: {risk_result['composite_score']}/100\n"
        f"  Category: {risk_result['risk_category']}\n"
        f"  Top factors: {', '.join(f[0] for f in risk_result['top_factors'])}"
    )

    return {
        "risk_assessment": risk_result,
        "reasoning_trace": _add_reasoning_step(
            state, "Risk Assessment", thought, action, observation
        ),
        "current_step": 2,
    }


# ─── Node 3: Portfolio Allocation ─────────────────────────────────────────────

def allocation_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    Calls the Asset Allocator tool based on risk assessment results.
    ReAct Action: Call asset_allocator with risk category and time horizon.
    """
    client = state["client"]
    risk = state["risk_assessment"]

    thought = (
        f"The risk assessment classified {client.get('name', 'the client')} as "
        f"'{risk['risk_category']}' (score: {risk['composite_score']}/100). "
        f"With {risk['years_to_retirement']} years to retirement, I now need to "
        f"determine the optimal asset allocation. I'll use a glide-path model "
        f"that adjusts equity exposure based on time horizon."
    )

    action = (
        f"Calling Asset Allocator with risk_category='{risk['risk_category']}', "
        f"years_to_retirement={risk['years_to_retirement']}."
    )

    # ── Execute Tool ──────────────────────────────────────────────────────
    allocation_result = allocate_portfolio(
        risk_category=risk["risk_category"],
        years_to_retirement=risk["years_to_retirement"],
        current_savings=client["current_savings"],
    )

    observation = (
        f"Portfolio allocated. {allocation_result['reasoning']}\n"
        f"  Equity: {allocation_result['total_equity_pct']}% | "
        f"Fixed Income: {allocation_result['total_fixed_pct']}%\n"
        f"  Expected Return: {allocation_result['metrics']['expected_annual_return_pct']} | "
        f"Sharpe: {allocation_result['metrics']['sharpe_ratio']}"
    )

    return {
        "portfolio_allocation": allocation_result,
        "reasoning_trace": _add_reasoning_step(
            state, "Portfolio Allocation", thought, action, observation
        ),
        "current_step": 3,
    }


# ─── Node 4: Retirement Projection ───────────────────────────────────────────

def retirement_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    Calls the Retirement Calculator with portfolio metrics.
    ReAct Action: Run Monte Carlo simulation for retirement projection.
    """
    client = state["client"]
    allocation = state["portfolio_allocation"]

    thought = (
        f"With the portfolio allocation set "
        f"({allocation['total_equity_pct']}% equity / "
        f"{allocation['total_fixed_pct']}% fixed income), "
        f"I now need to project whether this plan will meet "
        f"{client.get('name', 'the client')}'s retirement goals. "
        f"I'll run a Monte Carlo simulation with 1,000 scenarios to "
        f"estimate the probability of success."
    )

    action = "Running Monte Carlo retirement simulation with portfolio metrics."

    # ── Execute Tool ──────────────────────────────────────────────────────
    retirement_result = project_retirement(
        client=client,
        portfolio_metrics=allocation["metrics"],
    )

    observation = (
        f"Retirement projection complete. {retirement_result['reasoning']}\n"
        f"  Success probability: {retirement_result['success_probability']}%\n"
        f"  Median portfolio at retirement: "
        f"${retirement_result['monte_carlo']['terminal_values_percentiles']['p50_median']:,.0f}\n"
        f"  Income replacement: {retirement_result['income_replacement_pct']}"
    )

    return {
        "retirement_projection": retirement_result,
        "reasoning_trace": _add_reasoning_step(
            state, "Retirement Projection", thought, action, observation
        ),
        "current_step": 4,
    }


# ─── Node 5: Tax Analysis ────────────────────────────────────────────────────

def tax_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    Calls the Tax Estimator for tax-efficient strategy recommendations.
    ReAct Action: Analyze tax implications of the investment plan.
    """
    client = state["client"]
    allocation = state["portfolio_allocation"]

    thought = (
        f"Before finalizing the plan, I should analyze the tax implications. "
        f"{client.get('name', 'The client')} earns ${client['income']:,.0f}/year "
        f"(filing: {client.get('filing_status', 'single')}). I need to determine "
        f"how tax-advantaged accounts can optimize their after-tax returns."
    )

    action = "Calling Tax Estimator with income and account details."

    # ── Execute Tool ──────────────────────────────────────────────────────
    tax_result = estimate_taxes(
        client=client,
        portfolio_metrics=allocation["metrics"],
    )

    observation = (
        f"Tax analysis complete. {tax_result['reasoning']}\n"
        f"  Federal tax: ${tax_result['federal_tax']['federal_tax']:,.0f}\n"
        f"  Effective rate: {tax_result['federal_tax']['effective_rate_pct']}\n"
        f"  Annual tax savings from deferral: "
        f"${tax_result['tax_advantage']['annual_tax_savings']:,.0f}"
    )

    return {
        "tax_analysis": tax_result,
        "reasoning_trace": _add_reasoning_step(
            state, "Tax Analysis", thought, action, observation
        ),
        "current_step": 5,
    }


# ─── Node 6: Synthesize Final Plan ───────────────────────────────────────────

def synthesize_plan_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    Synthesizes all tool outputs into a comprehensive financial plan.
    This is the final node that produces the advisor-facing summary.
    """
    client = state["client"]
    risk = state["risk_assessment"]
    allocation = state["portfolio_allocation"]
    retirement = state["retirement_projection"]
    tax = state["tax_analysis"]

    thought = (
        f"I have completed all analyses for {client.get('name', 'the client')}. "
        f"Let me synthesize the findings into a comprehensive financial plan.\n"
        f"  • Risk Profile: {risk['risk_category']} (score: {risk['composite_score']})\n"
        f"  • Portfolio: {allocation['total_equity_pct']}% equity / "
        f"{allocation['total_fixed_pct']}% fixed income\n"
        f"  • Retirement Success: {retirement['success_probability']}%\n"
        f"  • Effective Tax Rate: {tax['federal_tax']['effective_rate_pct']}"
    )

    action = "Generating comprehensive financial plan summary."

    # ── Build Final Plan ──────────────────────────────────────────────────
    plan_summary = {
        "client_name": client.get("name", "Client"),
        "client_age": client["age"],
        "retirement_age": client["retirement_age"],
        "years_to_retirement": client["retirement_age"] - client["age"],

        "risk_profile": {
            "category": risk["risk_category"],
            "score": risk["composite_score"],
            "top_factors": risk["top_factors"],
        },

        "portfolio": {
            "allocation": allocation["allocation"],
            "total_equity_pct": allocation["total_equity_pct"],
            "total_fixed_pct": allocation["total_fixed_pct"],
            "expected_return": allocation["metrics"]["expected_annual_return_pct"],
            "volatility": allocation["metrics"]["portfolio_volatility_pct"],
            "sharpe_ratio": allocation["metrics"]["sharpe_ratio"],
            "glide_path_applied": allocation["glide_path_applied"],
        },

        "retirement": {
            "success_probability": retirement["success_probability"],
            "median_portfolio": retirement["monte_carlo"]["terminal_values_percentiles"]["p50_median"],
            "target_portfolio": retirement["target"]["target_portfolio"],
            "income_replacement": retirement["income_replacement_pct"],
            "monthly_retirement_income": retirement["income_estimate"]["total_monthly_income"],
            "shortfall": retirement["median_shortfall"],
        },

        "tax": {
            "federal_tax": tax["federal_tax"]["federal_tax"],
            "effective_rate": tax["federal_tax"]["effective_rate_pct"],
            "marginal_rate": tax["federal_tax"]["marginal_rate_pct"],
            "annual_tax_savings": tax["tax_advantage"]["annual_tax_savings"],
        },

        "recommendations": (
            retirement["recommendations"]
            + tax["recommendations"]
        ),
    }

    # ── Plan Rating ───────────────────────────────────────────────────────
    if retirement["success_probability"] >= 75:
        plan_rating = "STRONG ✅"
    elif retirement["success_probability"] >= 50:
        plan_rating = "MODERATE ⚡"
    else:
        plan_rating = "AT RISK ⚠"

    plan_summary["plan_rating"] = plan_rating

    observation = (
        f"Financial plan synthesized successfully.\n"
        f"  Plan Rating: {plan_rating}\n"
        f"  Key Metric — Retirement Success Probability: "
        f"{retirement['success_probability']}%\n"
        f"  {len(plan_summary['recommendations'])} recommendations generated."
    )

    return {
        "final_plan": plan_summary,
        "plan_status": "complete",
        "reasoning_trace": _add_reasoning_step(
            state, "Plan Synthesis", thought, action, observation
        ),
        "current_step": 6,
    }

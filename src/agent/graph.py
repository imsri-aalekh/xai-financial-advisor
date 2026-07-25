"""
LangGraph Agent Graph
=====================
Constructs the stateful directed graph for the financial advisor agent.
The graph implements a ReAct-style sequential pipeline with conditional
edges for error handling and plan revision.

Architecture:
    [analyze_client] → [risk_assessment] → [allocation]
          → [retirement_projection] → [tax_analysis] → [synthesize_plan]

References:
    - Yao et al. (2023). ReAct: Synergizing Reasoning and Acting.
    - LangGraph documentation (LangChain, 2024).
"""

from typing import Any
from langgraph.graph import StateGraph, START, END

from src.agent.state import AgentState
from src.agent.nodes import (
    analyze_client_node,
    risk_assessment_node,
    allocation_node,
    retirement_node,
    tax_node,
    synthesize_plan_node,
    symbolic_validation_node,
    explanation_node,
)


def _should_continue_after_analysis(state: dict[str, Any]) -> str:
    """
    Conditional edge after client analysis.
    Routes to risk assessment if valid, or to END if there's an error.
    """
    if state.get("error"):
        return "end"
    return "risk_assessment"


def _should_recalibrate(state: dict[str, Any]) -> str:
    """
    Conditional edge after symbolic validation (PCA-MSE Module 3).

    Implements the Reject & Recalibrate loop:
    - If needs_recalibration is True → route back to allocation for correction
    - If needs_recalibration is False → proceed to dual-layer explanation
    """
    if state.get("needs_recalibration", False):
        return "recalibrate"
    return "explain"


def build_graph() -> StateGraph:
    """
    Build and compile the financial advisor agent graph.

    Graph topology (with Reject & Recalibrate loop):
        [analyze_client] → [risk_assessment] → [allocation]
            → [retirement_projection] → [tax_analysis] → [synthesize_plan]
            → [symbolic_validation] ─┬→ [dual_layer_explanation] → END
                                     └→ [allocation] (recalibrate loop)

    Returns:
        Compiled LangGraph StateGraph ready for invocation.
    """
    # ── Initialize Graph ──────────────────────────────────────────────────
    workflow = StateGraph(AgentState)

    # ── Add Nodes ─────────────────────────────────────────────────────────
    workflow.add_node("analyze_client", analyze_client_node)
    workflow.add_node("risk_assessment", risk_assessment_node)
    workflow.add_node("allocation", allocation_node)
    workflow.add_node("retirement_projection", retirement_node)
    workflow.add_node("tax_analysis", tax_node)
    workflow.add_node("synthesize_plan", synthesize_plan_node)
    # PCA-MSE Nodes (Module 3 & 4)
    workflow.add_node("symbolic_validation", symbolic_validation_node)
    workflow.add_node("dual_layer_explanation", explanation_node)

    # ── Add Edges ─────────────────────────────────────────────────────────
    # Entry point
    workflow.add_edge(START, "analyze_client")

    # Conditional: proceed or halt on error
    workflow.add_conditional_edges(
        "analyze_client",
        _should_continue_after_analysis,
        {
            "risk_assessment": "risk_assessment",
            "end": END,
        },
    )

    # Sequential pipeline (original + PCA-MSE extension)
    workflow.add_edge("risk_assessment", "allocation")
    workflow.add_edge("allocation", "retirement_projection")
    workflow.add_edge("retirement_projection", "tax_analysis")
    workflow.add_edge("tax_analysis", "synthesize_plan")

    # PCA-MSE: Symbolic validation with Reject & Recalibrate loop
    workflow.add_edge("synthesize_plan", "symbolic_validation")

    # Conditional: recalibrate or proceed to explanation
    workflow.add_conditional_edges(
        "symbolic_validation",
        _should_recalibrate,
        {
            "recalibrate": "allocation",   # Loop back for correction
            "explain": "dual_layer_explanation",  # Proceed to XAI
        },
    )

    workflow.add_edge("dual_layer_explanation", END)

    # ── Compile ───────────────────────────────────────────────────────────
    graph = workflow.compile()
    return graph


def run_agent(client_profile: dict[str, Any]) -> dict[str, Any]:
    """
    Run the financial advisor agent for a given client profile.

    Args:
        client_profile: Client data dictionary (matching ClientProfile schema).

    Returns:
        Final agent state with complete plan, reasoning trace, and all
        intermediate tool outputs.
    """
    graph = build_graph()

    # Initialize state (extended with PCA-MSE fields)
    initial_state: AgentState = {
        "client": client_profile,
        "reasoning_trace": [],
        "current_step": 0,
        "plan_status": "in_progress",
        "reflexion_memory": [],
        "evaluation_score": 0.0,
        "error": None,
        # PCA-MSE fields
        "symbolic_trace": [],
        "compliance_report": {},
        "educator_explanation": "",
        "auditor_log": [],
        "market_events": [],
        "proactive_alerts": [],
        # PCA-MSE: Reject & Recalibrate loop
        "recalibration_count": 0,
        "max_recalibrations": 3,
        "needs_recalibration": False,
        "recalibration_history": [],
    }

    # Execute graph
    result = graph.invoke(initial_state)
    return result


def print_reasoning_trace(state: dict[str, Any]) -> None:
    """Pretty-print the agent's reasoning trace."""
    trace = state.get("reasoning_trace", [])

    print("\n" + "=" * 80)
    print("  🧠 AGENT REASONING TRACE (ReAct-Style)")
    print("=" * 80)

    for step in trace:
        print(f"\n{'─' * 70}")
        print(f"  Step {step['step']}: {step['name']}")
        print(f"{'─' * 70}")
        print(f"  💭 THOUGHT: {step['thought']}")
        print(f"\n  ⚡ ACTION:  {step['action']}")
        print(f"\n  👁  OBSERVATION: {step['observation']}")

    print(f"\n{'=' * 80}\n")


def print_plan_summary(state: dict[str, Any]) -> None:
    """Pretty-print the final financial plan."""
    plan = state.get("final_plan", {})
    if not plan:
        print("❌ No plan generated.")
        return

    print("\n" + "=" * 80)
    print(f"  📋 FINANCIAL PLAN: {plan['client_name']}")
    print(f"  Rating: {plan['plan_rating']}")
    print("=" * 80)

    print(f"\n  👤 Client: {plan['client_name']}, Age {plan['client_age']}")
    print(f"  🎯 Retirement Age: {plan['retirement_age']} "
          f"({plan['years_to_retirement']} years away)")

    print(f"\n  📊 RISK PROFILE")
    print(f"     Category: {plan['risk_profile']['category']}")
    print(f"     Score: {plan['risk_profile']['score']}/100")

    print(f"\n  💰 PORTFOLIO ALLOCATION")
    for asset, weight in plan['portfolio']['allocation'].items():
        bar = "█" * int(weight * 40)
        print(f"     {asset:<15} {weight * 100:5.1f}%  {bar}")
    print(f"     Expected Return: {plan['portfolio']['expected_return']}")
    print(f"     Volatility: {plan['portfolio']['volatility']}")
    print(f"     Sharpe Ratio: {plan['portfolio']['sharpe_ratio']}")

    print(f"\n  🏖  RETIREMENT OUTLOOK")
    print(f"     Success Probability: {plan['retirement']['success_probability']}%")
    print(f"     Median Portfolio: ${plan['retirement']['median_portfolio']:,.0f}")
    print(f"     Target Portfolio: ${plan['retirement']['target_portfolio']:,.0f}")
    print(f"     Monthly Income: ${plan['retirement']['monthly_retirement_income']:,.0f}")
    print(f"     Income Replacement: {plan['retirement']['income_replacement']}")
    if plan['retirement']['shortfall'] > 0:
        print(f"     ⚠ Shortfall: ${plan['retirement']['shortfall']:,.0f}")

    print(f"\n  🏛  TAX SUMMARY")
    print(f"     Federal Tax: ${plan['tax']['federal_tax']:,.0f}")
    print(f"     Effective Rate: {plan['tax']['effective_rate']}")
    print(f"     Marginal Rate: {plan['tax']['marginal_rate']}")
    print(f"     Tax Savings from Deferral: ${plan['tax']['annual_tax_savings']:,.0f}/yr")

    print(f"\n  📝 RECOMMENDATIONS")
    for i, rec in enumerate(plan.get("recommendations", []), 1):
        print(f"     {i}. {rec}")

    print(f"\n{'=' * 80}\n")

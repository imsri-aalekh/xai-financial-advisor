"""
Agent State Schema
==================
Defines the shared state for the LangGraph financial advisor agent.
All nodes read from and write to this state, maintaining a complete
record of the agent's reasoning and tool outputs.

This follows the LangGraph StateGraph pattern where state is a TypedDict
that flows through the graph (Wang et al., 2024 — agent architecture).
"""

from typing import TypedDict, Any, Literal


class ClientProfile(TypedDict, total=False):
    """Client data extracted from intake form."""
    id: str
    name: str
    age: int
    income: float
    monthly_expenses: float
    current_savings: float
    monthly_contribution: float
    retirement_age: int
    risk_tolerance_score: int
    investment_experience_years: int
    filing_status: str
    has_401k: bool
    employer_match_pct: float
    has_ira: bool
    debt_total: float
    dependents: int
    goals: list[str]
    description: str


class AgentState(TypedDict, total=False):
    """
    Shared state for the financial advisor agent graph.

    This state is passed between all nodes and accumulates the
    complete analysis as the agent processes a client case.
    """
    # ── Input ─────────────────────────────────────────────────────────────
    client: ClientProfile

    # ── Tool Outputs ──────────────────────────────────────────────────────
    risk_assessment: dict[str, Any]
    portfolio_allocation: dict[str, Any]
    retirement_projection: dict[str, Any]
    tax_analysis: dict[str, Any]

    # ── Agent Reasoning ───────────────────────────────────────────────────
    reasoning_trace: list[dict[str, str]]  # List of {step, thought, action, observation}
    current_step: int

    # ── Final Output ──────────────────────────────────────────────────────
    final_plan: dict[str, Any]
    plan_status: Literal["in_progress", "complete", "needs_revision"]

    # ── Reflexion (Objective 2 — for future extension) ────────────────────
    reflexion_memory: list[str]
    evaluation_score: float

    # ── Metadata ──────────────────────────────────────────────────────────
    error: str | None

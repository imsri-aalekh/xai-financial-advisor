"""
Agent State Schema (PCA-MSE)
==============================
Defines the shared state for the LangGraph financial advisor agent,
extended with PCA-MSE (Predictive & Compliant Agent with
Dual-Layer Explainability) fields.

All nodes read from and write to this state, maintaining a complete
record of the agent's reasoning, symbolic rule traces, and dual-layer
explainability outputs.

References:
    - Wang et al. (2024). A Survey on LLM-based Autonomous Agents.
    - PCA-MSE Architecture (Srivastava, 2026).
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
    # ── PCA-MSE Extension ────────────────────────────────────────────────
    literacy_level: int  # 1=beginner, 2=basic, 3=intermediate, 4=advanced, 5=expert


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

    # ── PCA-MSE: Symbolic Rule Engine (Module 3) ─────────────────────────
    symbolic_trace: list[dict[str, Any]]      # Immutable log of every rule evaluation
    compliance_report: dict[str, Any]          # Overall compliance verdict

    # ── PCA-MSE: Dual-Layer Explainability (Module 4) ────────────────────
    educator_explanation: str                   # Layer 1: Plain-language advice for investor
    auditor_log: list[dict[str, Any]]          # Layer 2: Structured JSON audit trail

    # ── PCA-MSE: Reject & Recalibrate Loop ──────────────────────────────
    recalibration_count: int                    # Number of recalibration cycles executed
    max_recalibrations: int                     # Safety valve — max allowed loops (default 3)
    needs_recalibration: bool                   # Flag set by symbolic engine when violations found
    recalibration_history: list[dict[str, Any]] # Log of each recalibration attempt

    # ── PCA-MSE: Monitoring Agent (Module 5) ─────────────────────────────
    market_events: list[dict[str, Any]]        # Simulated market events
    proactive_alerts: list[str]                # Proactive explanations triggered by events

    # ── Metadata ──────────────────────────────────────────────────────────
    error: str | None

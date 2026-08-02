"""
Agent execution
================
Wraps `run_agent` so every page invokes it the same way and the result is
always stored in session state. Storing the result is what lets the dashboard
survive an unrelated rerun. The old app recomputed inside `if run_button:` and
rendered nothing on any other interaction, so the whole report vanished the
moment you touched a slider.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

from src.agent.graph import run_agent
from src.app import session


def generate() -> dict[str, Any]:
    """Run the agent against the current inputs and persist the result."""
    profile = session.build_profile()
    with st.spinner("Reasoning through your plan: risk, allocation, projection, tax, compliance…"):
        result = run_agent(profile)

    st.session_state.last_result = result
    st.session_state.last_profile = profile
    session.save()
    session.save_client(profile, result)
    _log(profile, result)
    return result


def record_feedback(verdict: str, note: str = "") -> None:
    """Record whether the client accepted the plan.

    This is the missing outcome signal. The logged runs so far capture inputs
    and what the model predicted, but nothing about whether the advice was any
    good, so they cannot supervise training. A judgement from the person the
    plan is for turns each row into a labelled example, and gives the
    evaluation a human reference point rather than only self-consistency.
    """
    profile = st.session_state.get("last_profile") or {}
    result = st.session_state.get("last_result") or {}
    plan = result.get("final_plan", {}) or {}
    try:
        path = _sessions_dir() / "feedback.jsonl"
        entry = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "verdict": verdict,                     # accepted | rejected
            "note": note.strip()[:500],
            "client_profile": profile,
            "plan_rating": plan.get("plan_rating", ""),
            "success_probability": plan.get("retirement", {}).get("success_probability"),
            "risk_score": plan.get("risk_profile", {}).get("score"),
            "allocation": plan.get("portfolio", {}).get("allocation", {}),
            "compliance_verdict": result.get("compliance_report", {}).get("overall_verdict", ""),
            "recalibration_count": result.get("recalibration_count", 0),
        }
        with open(path, "a") as handle:
            handle.write(json.dumps(entry, default=str) + "\n")
        st.session_state.feedback_given = verdict
    except Exception:
        st.session_state.feedback_given = verdict  # never block on logging


def _sessions_dir() -> Path:
    path = Path(__file__).resolve().parents[2] / "data" / "user_sessions"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _log(profile: dict, result: dict) -> None:
    """Append a run summary for later analysis. Never breaks the UI."""
    try:
        sessions_dir = _sessions_dir()
        entry = {
            "timestamp": datetime.now().isoformat(),
            "client_profile": profile,
            "plan_rating": result.get("final_plan", {}).get("plan_rating", ""),
            "risk_category": result.get("risk_assessment", {}).get("risk_category", ""),
            "compliance_verdict": result.get("compliance_report", {}).get("overall_verdict", ""),
            "recalibration_count": result.get("recalibration_count", 0),
        }
        with open(sessions_dir / "sessions.jsonl", "a") as handle:
            handle.write(json.dumps(entry, default=str) + "\n")
    except Exception:
        pass  # analytics logging is never worth an error message to the client

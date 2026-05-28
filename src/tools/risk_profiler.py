"""
Risk Profiler Tool
==================
Assesses a client's risk profile based on multiple factors including age,
income, investment experience, self-reported risk tolerance, and time horizon.

Uses a weighted scoring model inspired by industry-standard risk questionnaires
(e.g., Vanguard Investor Questionnaire, Riskalyze).

References:
    - Grable, J. E. (2000). Financial Risk Tolerance and Additional Factors.
    - SCF 2022 risk attitude variables (Federal Reserve).
"""

from typing import Any


def _score_age(age: int) -> float:
    """Younger investors can tolerate more risk (longer recovery horizon)."""
    if age < 30:
        return 90
    elif age < 40:
        return 75
    elif age < 50:
        return 55
    elif age < 60:
        return 35
    else:
        return 15


def _score_income(income: float) -> float:
    """Higher income provides a larger safety net for risk-taking."""
    if income >= 200000:
        return 85
    elif income >= 150000:
        return 70
    elif income >= 100000:
        return 55
    elif income >= 60000:
        return 40
    else:
        return 25


def _score_experience(years: int) -> float:
    """More experienced investors tend to handle volatility better."""
    if years >= 15:
        return 85
    elif years >= 10:
        return 70
    elif years >= 5:
        return 55
    elif years >= 2:
        return 35
    else:
        return 20


def _score_time_horizon(current_age: int, retirement_age: int) -> float:
    """Longer time horizon allows for more aggressive allocation."""
    years_to_retirement = retirement_age - current_age
    if years_to_retirement >= 30:
        return 95
    elif years_to_retirement >= 20:
        return 80
    elif years_to_retirement >= 10:
        return 55
    elif years_to_retirement >= 5:
        return 30
    else:
        return 10


def _score_debt_ratio(debt: float, income: float) -> float:
    """Lower debt-to-income ratio allows for more risk-taking."""
    if income <= 0:
        return 20
    ratio = debt / income
    if ratio < 0.1:
        return 85
    elif ratio < 0.3:
        return 65
    elif ratio < 0.5:
        return 40
    else:
        return 20


def assess_risk_profile(client: dict[str, Any]) -> dict[str, Any]:
    """
    Assess a client's risk profile using a multi-factor weighted scoring model.

    Args:
        client: Dictionary with client data containing:
            - age (int): Client's current age
            - income (float): Annual income
            - investment_experience_years (int): Years of investing experience
            - risk_tolerance_score (int): Self-reported score 0-100
            - retirement_age (int): Target retirement age
            - debt_total (float): Total outstanding debt

    Returns:
        Dictionary with risk assessment results including composite score,
        risk category, individual factor scores, and reasoning.
    """
    # ── Factor Weights (must sum to 1.0) ──────────────────────────────────
    WEIGHTS = {
        "self_reported":  0.30,  # Client's own risk perception is most important
        "time_horizon":   0.25,  # Time to retirement is a key driver
        "age":            0.15,  # Age-based capacity
        "income":         0.10,  # Financial cushion
        "experience":     0.10,  # Investment sophistication
        "debt_ratio":     0.10,  # Financial obligations
    }

    # ── Compute Individual Factor Scores ──────────────────────────────────
    scores = {
        "self_reported": float(client.get("risk_tolerance_score", 50)),
        "time_horizon": _score_time_horizon(client["age"], client["retirement_age"]),
        "age": _score_age(client["age"]),
        "income": _score_income(client["income"]),
        "experience": _score_experience(client.get("investment_experience_years", 0)),
        "debt_ratio": _score_debt_ratio(
            client.get("debt_total", 0), client["income"]
        ),
    }

    # ── Composite Weighted Score ──────────────────────────────────────────
    composite_score = sum(
        scores[factor] * weight for factor, weight in WEIGHTS.items()
    )
    composite_score = round(composite_score, 2)

    # ── Map to Risk Category ─────────────────────────────────────────────
    if composite_score < 20:
        risk_category = "Conservative"
    elif composite_score < 40:
        risk_category = "Moderately Conservative"
    elif composite_score < 60:
        risk_category = "Moderate"
    elif composite_score < 80:
        risk_category = "Moderately Aggressive"
    else:
        risk_category = "Aggressive"

    # ── Generate Reasoning Trace ─────────────────────────────────────────
    top_factors = sorted(
        [(factor, scores[factor] * WEIGHTS[factor]) for factor in scores],
        key=lambda x: x[1],
        reverse=True,
    )

    reasoning_parts = [
        f"Risk Assessment for {client.get('name', 'Client')}:",
        f"  • Composite Risk Score: {composite_score}/100 → {risk_category}",
        f"  • Top contributing factor: {top_factors[0][0]} "
        f"(weighted contribution: {top_factors[0][1]:.1f})",
        f"  • Time horizon: {client['retirement_age'] - client['age']} years to retirement",
    ]

    if composite_score >= 70:
        reasoning_parts.append(
            "  • HIGH risk capacity — client can absorb significant volatility"
        )
    elif composite_score <= 30:
        reasoning_parts.append(
            "  • LOW risk capacity — capital preservation is the priority"
        )

    return {
        "composite_score": composite_score,
        "risk_category": risk_category,
        "factor_scores": scores,
        "factor_weights": WEIGHTS,
        "weighted_contributions": {
            factor: round(scores[factor] * WEIGHTS[factor], 2)
            for factor in scores
        },
        "top_factors": [(f, round(s, 2)) for f, s in top_factors[:3]],
        "years_to_retirement": client["retirement_age"] - client["age"],
        "reasoning": "\n".join(reasoning_parts),
    }

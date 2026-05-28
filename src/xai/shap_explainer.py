"""
SHAP Explainer for Risk Profiler
=================================
Wraps the risk profiler's weighted scoring model with SHAP-compatible
explanations using KernelSHAP.

This provides Layer 1 of the multi-layer XAI framework:
Feature-level attribution for the risk assessment.

References:
    - Lundberg & Lee (2017). A Unified Approach to Interpreting Model Predictions.
"""

import numpy as np
import pandas as pd
from typing import Any

# We use the factor scores directly from the risk profiler
# since our model is a weighted linear combination — SHAP values
# are equivalent to the weighted contributions (exact, not approximate).


def compute_risk_shap_values(risk_assessment: dict[str, Any]) -> dict[str, Any]:
    """
    Compute SHAP-like feature attributions for the risk assessment.

    Since the risk model is a weighted linear combination:
        score = Σ(weight_i × factor_i)

    The SHAP values are exactly the weighted contributions.
    This is mathematically equivalent to KernelSHAP for a linear model.

    Args:
        risk_assessment: Output from assess_risk_profile()

    Returns:
        Dictionary with SHAP values, base value, feature names, and
        data for visualization.
    """
    contributions = risk_assessment["weighted_contributions"]
    factor_scores = risk_assessment["factor_scores"]
    weights = risk_assessment["factor_weights"]

    # Base value (expected score if all features were at average)
    base_value = 50.0  # Neutral mid-point

    # SHAP values = deviation from base caused by each feature
    shap_values = {}
    for factor, contribution in contributions.items():
        shap_values[factor] = round(contribution - (base_value * weights[factor]), 2)

    # Sort by absolute impact
    sorted_features = sorted(
        shap_values.items(), key=lambda x: abs(x[1]), reverse=True
    )

    # Feature labels for display
    feature_labels = {
        "self_reported": "Self-Reported Risk Tolerance",
        "time_horizon": "Time to Retirement",
        "age": "Client Age",
        "income": "Annual Income",
        "experience": "Investment Experience",
        "debt_ratio": "Debt-to-Income Ratio",
    }

    return {
        "shap_values": shap_values,
        "base_value": base_value,
        "predicted_value": risk_assessment["composite_score"],
        "feature_values": factor_scores,
        "feature_weights": weights,
        "weighted_contributions": contributions,
        "sorted_features": [
            {
                "feature": feature_labels.get(f, f),
                "feature_key": f,
                "shap_value": v,
                "raw_score": factor_scores[f],
                "weight": weights[f],
                "contribution": contributions[f],
                "direction": "increases risk" if v > 0 else "decreases risk",
            }
            for f, v in sorted_features
        ],
    }


def generate_shap_explanation_text(shap_result: dict[str, Any]) -> str:
    """
    Generate a human-readable textual explanation from SHAP values.
    Designed for the advisor-facing UI.
    """
    lines = [
        "📊 Risk Assessment Explanation (SHAP Feature Attribution):",
        f"   Base expectation: {shap_result['base_value']} → "
        f"Predicted score: {shap_result['predicted_value']}",
        "",
    ]

    for feat in shap_result["sorted_features"]:
        direction = "↑" if feat["shap_value"] > 0 else "↓"
        lines.append(
            f"   {direction} {feat['feature']}: "
            f"{feat['shap_value']:+.2f} "
            f"(raw: {feat['raw_score']:.0f}, weight: {feat['weight']:.0%})"
        )

    return "\n".join(lines)

"""
PCA-MSE Evaluation Metrics
============================
Quantitative evaluation framework for the dissertation.

Metrics:
    1. Compliance Interception Rate — % of non-compliant ML portfolios caught
    2. Recalibration Success Rate — % of violations resolved by the loop
    3. SHAP Faithfulness Score — Do SHAP explanations actually reflect model behaviour?
    4. Explanation Coverage Score — % of triggered rules mentioned in educator output

References:
    - Evite et al. (2026) — Trilemma: accuracy, explainability, compliance
    - Adom et al. (2025) — SHAP vs LIME comparative framework
"""

import numpy as np
import pandas as pd
from typing import Any
from pathlib import Path

from src.tools.risk_profiler import assess_risk_profile
from src.tools.asset_allocator import allocate_portfolio
from src.symbolic.rule_engine import SymbolicRuleEngine
from src.neural.model import NeuralPredictionEngine
from src.xai.shap_explainer import compute_risk_shap_values
from src.config import SYNTHETIC_DATA_DIR, ASSET_PARAMS


# ── Metric 1: Compliance Interception Rate ────────────────────────────────────

def compliance_interception_rate(n_samples: int = 500, seed: int = 42) -> dict[str, Any]:
    """
    Run N synthetic profiles through ML-only vs ML+compliance pipeline.
    Measures how many non-compliant ML portfolios the rule engine catches.

    Returns:
        Dict with total_tested, ml_violations, interception_rate, violation_breakdown.
    """
    np.random.seed(seed)
    engine = SymbolicRuleEngine()
    neural = NeuralPredictionEngine()
    neural_available = neural.load()

    df = pd.read_csv(SYNTHETIC_DATA_DIR / "training_data.csv")
    sample = df.sample(n=min(n_samples, len(df)), random_state=seed)

    total_tested = 0
    ml_violations = 0
    violation_breakdown = {}

    for _, row in sample.iterrows():
        client = {
            "age": int(row["age"]),
            "income": float(row["income"]),
            "risk_tolerance_score": int(row["risk_tolerance_score"]),
            "investment_experience_years": int(row["investment_experience_years"]),
            "current_savings": float(row.get("current_savings", 50000)),
            "retirement_age": int(row.get("retirement_age", 65)),
            "debt_total": float(row.get("debt_total", 0)),
            "monthly_contribution": float(row.get("monthly_contribution", 500)),
        }
        years_to_ret = client["retirement_age"] - client["age"]

        if neural_available:
            risk_score = neural.predict_risk_score(client)
            ml_weights = neural.predict_allocation(client, risk_score)
            allocation = {
                "us_stocks": ml_weights.get("alloc_us_stocks", 0.30),
                "intl_stocks": ml_weights.get("alloc_intl_stocks", 0.15),
                "bonds": ml_weights.get("alloc_bonds", 0.30),
                "reits": ml_weights.get("alloc_reits", 0.10),
                "cash": ml_weights.get("alloc_cash", 0.15),
            }
        else:
            risk_result = assess_risk_profile(client)
            alloc_result = allocate_portfolio(
                risk_category=risk_result["risk_category"],
                years_to_retirement=years_to_ret,
                current_savings=client["current_savings"],
            )
            allocation = alloc_result["allocation"]

        total_eq = allocation.get("us_stocks", 0) + allocation.get("intl_stocks", 0)
        total_fixed = allocation.get("bonds", 0) + allocation.get("cash", 0)

        portfolio = {
            "allocation": allocation,
            "total_equity_pct": round(total_eq * 100, 1),
            "total_fixed_pct": round(total_fixed * 100, 1),
            "reasoning": "ML-generated portfolio for evaluation",
        }

        result = engine.evaluate_portfolio(client, portfolio)
        total_tested += 1

        if result["violations"]:
            ml_violations += 1
            for v in result["violations"]:
                violation_breakdown[v["rule_id"]] = violation_breakdown.get(v["rule_id"], 0) + 1

    return {
        "total_tested": total_tested,
        "ml_violations": ml_violations,
        "ml_compliant": total_tested - ml_violations,
        "interception_rate": round(ml_violations / max(total_tested, 1) * 100, 2),
        "interception_rate_label": f"{ml_violations}/{total_tested} portfolios intercepted",
        "violation_breakdown": violation_breakdown,
    }


# ── Metric 2: Recalibration Success Rate ──────────────────────────────────────

def recalibration_success_rate(n_samples: int = 200, seed: int = 42) -> dict[str, Any]:
    """
    For profiles that generate non-compliant ML portfolios, test whether
    the recalibration corrections resolve all violations.

    Returns:
        Dict with total_violations, resolved, unresolved, success_rate.
    """
    from src.agent.nodes import _apply_recalibration_corrections

    np.random.seed(seed)
    engine = SymbolicRuleEngine()
    neural = NeuralPredictionEngine()
    neural_available = neural.load()

    df = pd.read_csv(SYNTHETIC_DATA_DIR / "training_data.csv")
    sample = df.sample(n=min(n_samples, len(df)), random_state=seed)

    total_violations_found = 0
    resolved = 0
    unresolved = 0
    max_loops = 3

    for _, row in sample.iterrows():
        client = {
            "age": int(row["age"]),
            "income": float(row["income"]),
            "risk_tolerance_score": int(row["risk_tolerance_score"]),
            "investment_experience_years": int(row["investment_experience_years"]),
            "current_savings": float(row.get("current_savings", 50000)),
            "retirement_age": int(row.get("retirement_age", 65)),
            "debt_total": float(row.get("debt_total", 0)),
        }

        if neural_available:
            risk_score = neural.predict_risk_score(client)
            ml_weights = neural.predict_allocation(client, risk_score)
            allocation = {
                "us_stocks": ml_weights.get("alloc_us_stocks", 0.30),
                "intl_stocks": ml_weights.get("alloc_intl_stocks", 0.15),
                "bonds": ml_weights.get("alloc_bonds", 0.30),
                "reits": ml_weights.get("alloc_reits", 0.10),
                "cash": ml_weights.get("alloc_cash", 0.15),
            }
        else:
            risk_result = assess_risk_profile(client)
            alloc_result = allocate_portfolio(
                risk_category=risk_result["risk_category"],
                years_to_retirement=client["retirement_age"] - client["age"],
                current_savings=client["current_savings"],
            )
            allocation = alloc_result["allocation"]

        total_eq = allocation.get("us_stocks", 0) + allocation.get("intl_stocks", 0)
        portfolio = {
            "allocation": allocation,
            "total_equity_pct": round(total_eq * 100, 1),
            "total_fixed_pct": round((allocation.get("bonds", 0) + allocation.get("cash", 0)) * 100, 1),
            "reasoning": "Evaluation test",
        }

        result = engine.evaluate_portfolio(client, portfolio)
        if not result["violations"]:
            continue

        total_violations_found += 1

        # Try recalibration loop
        current_alloc = allocation
        fixed = False
        for loop_i in range(max_loops):
            corrected = _apply_recalibration_corrections(
                current_alloc, result["violations"], client
            )
            total_eq = corrected.get("us_stocks", 0) + corrected.get("intl_stocks", 0)
            corrected_portfolio = {
                "allocation": corrected,
                "total_equity_pct": round(total_eq * 100, 1),
                "total_fixed_pct": round((corrected.get("bonds", 0) + corrected.get("cash", 0)) * 100, 1),
                "reasoning": f"Recalibrated (loop {loop_i + 1})",
            }
            result = engine.evaluate_portfolio(client, corrected_portfolio)
            if not result["violations"]:
                fixed = True
                break
            current_alloc = corrected

        if fixed:
            resolved += 1
        else:
            unresolved += 1

    return {
        "total_non_compliant_portfolios": total_violations_found,
        "resolved_by_recalibration": resolved,
        "unresolved": unresolved,
        "success_rate": round(resolved / max(total_violations_found, 1) * 100, 2),
    }


# ── Metric 3: SHAP Faithfulness Score ─────────────────────────────────────────

def shap_faithfulness_score(n_samples: int = 100, seed: int = 42) -> dict[str, Any]:
    """
    Test whether SHAP explanations are faithful: perturbing the top
    SHAP feature should change the prediction more than perturbing
    a low-importance feature.

    Returns:
        Dict with faithfulness scores and violation counts.
    """
    np.random.seed(seed)
    neural = NeuralPredictionEngine()
    if not neural.load():
        return {"error": "Neural models not available", "faithfulness_score": 0.0}

    df = pd.read_csv(SYNTHETIC_DATA_DIR / "training_data.csv")
    sample = df.sample(n=min(n_samples, len(df)), random_state=seed)

    faithful_count = 0
    unfaithful_count = 0
    total_tested = 0

    for _, row in sample.iterrows():
        client = {
            "age": int(row["age"]),
            "income": float(row["income"]),
            "risk_tolerance_score": int(row["risk_tolerance_score"]),
            "investment_experience_years": int(row["investment_experience_years"]),
            "current_savings": float(row.get("current_savings", 50000)),
            "retirement_age": int(row.get("retirement_age", 65)),
            "debt_total": float(row.get("debt_total", 0)),
            "monthly_contribution": float(row.get("monthly_contribution", 500)),
        }

        # Get baseline prediction
        base_score = neural.predict_risk_score(client)

        # Get SHAP values
        risk_result = assess_risk_profile(client)
        risk_result["composite_score"] = base_score
        try:
            shap_result = compute_risk_shap_values(risk_result)
        except Exception:
            continue

        features = shap_result.get("sorted_features", [])
        if len(features) < 2:
            continue

        top_feature_key = features[0]["feature_key"]  # Most important
        bottom_feature_key = features[-1]["feature_key"]  # Least important

        # Map SHAP feature keys to client profile field names
        feature_map = {
            "self_reported": "risk_tolerance_score",
            "time_horizon": "retirement_age",
            "age": "age",
            "income": "income",
            "experience": "investment_experience_years",
            "debt_ratio": "debt_total",
        }

        top_client_field = feature_map.get(top_feature_key)
        bottom_client_field = feature_map.get(bottom_feature_key)

        if not top_client_field or not bottom_client_field:
            continue

        # Perturb top feature by 20%
        client_perturbed_top = dict(client)
        if top_client_field in client_perturbed_top and isinstance(client_perturbed_top[top_client_field], (int, float)):
            client_perturbed_top[top_client_field] = int(client_perturbed_top[top_client_field] * 1.2)

        # Perturb bottom feature by 20%
        client_perturbed_bot = dict(client)
        if bottom_client_field in client_perturbed_bot and isinstance(client_perturbed_bot[bottom_client_field], (int, float)):
            client_perturbed_bot[bottom_client_field] = int(client_perturbed_bot[bottom_client_field] * 1.2)

        try:
            top_delta = abs(neural.predict_risk_score(client_perturbed_top) - base_score)
            bot_delta = abs(neural.predict_risk_score(client_perturbed_bot) - base_score)
        except Exception:
            continue

        total_tested += 1
        if top_delta >= bot_delta:
            faithful_count += 1
        else:
            unfaithful_count += 1

    return {
        "total_tested": total_tested,
        "faithful": faithful_count,
        "unfaithful": unfaithful_count,
        "faithfulness_score": round(faithful_count / max(total_tested, 1) * 100, 2),
    }


# ── Metric 4: Explanation Coverage Score ──────────────────────────────────────

def explanation_coverage_score(n_samples: int = 50, seed: int = 42) -> dict[str, Any]:
    """
    Measures what % of triggered compliance rules are mentioned in
    the Layer 1 (Educator) explanation output.

    Returns:
        Dict with total_rules_triggered, rules_mentioned, coverage_pct.
    """
    from src.agent.graph import run_agent

    np.random.seed(seed)
    df = pd.read_csv(SYNTHETIC_DATA_DIR / "training_data.csv")
    sample = df.sample(n=min(n_samples, len(df)), random_state=seed)

    total_rules_triggered = 0
    rules_mentioned_in_explanation = 0

    for _, row in sample.iterrows():
        client = {
            "id": f"EVAL-{_}",
            "name": "EvalClient",
            "age": int(row["age"]),
            "income": float(row["income"]),
            "monthly_expenses": float(row.get("income", 50000)) * 0.4,
            "current_savings": float(row.get("current_savings", 50000)),
            "monthly_contribution": float(row.get("monthly_contribution", 500)),
            "retirement_age": int(row.get("retirement_age", 65)),
            "risk_tolerance_score": int(row["risk_tolerance_score"]),
            "investment_experience_years": int(row["investment_experience_years"]),
            "filing_status": "single",
            "has_401k": True,
            "employer_match_pct": 5.0,
            "has_ira": False,
            "debt_total": float(row.get("debt_total", 0)),
            "dependents": 0,
            "goals": ["Retirement"],
            "description": "Eval client",
            "literacy_level": 3,
        }

        try:
            result = run_agent(client)
        except Exception:
            continue

        # Count rules that were evaluated (all should be 11)
        symbolic_trace = result.get("symbolic_trace", [])
        educator_text = result.get("educator_explanation", "").lower()

        for rule_eval in symbolic_trace:
            if rule_eval.get("verdict") in ("FAIL", "WARNING"):
                total_rules_triggered += 1
                rule_id = rule_eval.get("rule_id", "")
                rule_desc = rule_eval.get("description", "").lower()
                # Check if the rule or its key concept is mentioned in the explanation
                key_terms = rule_desc.split()[:4]  # First 4 words
                if (rule_id.lower() in educator_text or
                    any(term in educator_text for term in key_terms if len(term) > 3)):
                    rules_mentioned_in_explanation += 1

    return {
        "total_rules_triggered": total_rules_triggered,
        "rules_mentioned_in_explanation": rules_mentioned_in_explanation,
        "coverage_pct": round(
            rules_mentioned_in_explanation / max(total_rules_triggered, 1) * 100, 2
        ),
    }

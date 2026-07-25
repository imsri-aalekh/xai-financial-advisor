"""
PCA-MSE Ablation Study
========================
Compares 4 system configurations to demonstrate the contribution
of each PCA-MSE component:

    Config 1: Full PCA-MSE (ML + Compliance + Dual-Layer XAI)
    Config 2: ML Only (no compliance engine)
    Config 3: Rules Only (rule-based tools, no ML)
    Config 4: No Educator (SHAP numbers only, no LLM layer)

Collects: compliance rate, avg risk score, explanation length,
processing time, violation counts.

References:
    - Evite et al. (2026) — Trilemma (accuracy vs explainability vs compliance)
    - Rogers (2026) — Built-in vs. bolt-on XAI
"""

import time
import numpy as np
import pandas as pd
from typing import Any
from pathlib import Path

from src.tools.risk_profiler import assess_risk_profile
from src.tools.asset_allocator import allocate_portfolio
from src.symbolic.rule_engine import SymbolicRuleEngine
from src.neural.model import NeuralPredictionEngine
from src.xai.educator import generate_educator_explanation
from src.xai.shap_explainer import compute_risk_shap_values
from src.config import SYNTHETIC_DATA_DIR, ASSET_PARAMS


def _build_portfolio_from_ml(neural: NeuralPredictionEngine, client: dict) -> dict:
    """Build a portfolio dict from ML predictions."""
    risk_score = neural.predict_risk_score(client)
    ml_weights = neural.predict_allocation(client, risk_score)
    allocation = {
        "us_stocks": ml_weights.get("alloc_us_stocks", 0.30),
        "intl_stocks": ml_weights.get("alloc_intl_stocks", 0.15),
        "bonds": ml_weights.get("alloc_bonds", 0.30),
        "reits": ml_weights.get("alloc_reits", 0.10),
        "cash": ml_weights.get("alloc_cash", 0.15),
    }
    total_eq = allocation["us_stocks"] + allocation["intl_stocks"]
    total_fixed = allocation["bonds"] + allocation["cash"]
    return {
        "allocation": allocation,
        "total_equity_pct": round(total_eq * 100, 1),
        "total_fixed_pct": round(total_fixed * 100, 1),
        "reasoning": "ML-generated portfolio",
        "risk_score": risk_score,
    }


def _build_portfolio_from_rules(client: dict) -> dict:
    """Build a portfolio dict from rule-based tools."""
    risk_result = assess_risk_profile(client)
    years_to_ret = client.get("retirement_age", 65) - client.get("age", 40)
    alloc_result = allocate_portfolio(
        risk_category=risk_result["risk_category"],
        years_to_retirement=years_to_ret,
        current_savings=client.get("current_savings", 50000),
    )
    alloc_result["risk_score"] = risk_result["composite_score"]
    return alloc_result


def run_ablation_study(n_samples: int = 200, seed: int = 42) -> dict[str, Any]:
    """
    Run the full ablation study across 4 configurations.

    Returns:
        Dict with per-configuration metrics and comparison tables.
    """
    np.random.seed(seed)
    engine = SymbolicRuleEngine()
    neural = NeuralPredictionEngine()
    neural_available = neural.load()

    df = pd.read_csv(SYNTHETIC_DATA_DIR / "training_data.csv")
    sample = df.sample(n=min(n_samples, len(df)), random_state=seed)

    configs = {
        "full_pca_mse": {"ml": True, "compliance": True, "educator": True},
        "ml_only": {"ml": True, "compliance": False, "educator": False},
        "rules_only": {"ml": False, "compliance": True, "educator": False},
        "no_educator": {"ml": True, "compliance": True, "educator": False},
    }

    results = {}

    for config_name, config in configs.items():
        violations_count = 0
        compliant_count = 0
        risk_scores = []
        explanation_lengths = []
        processing_times = []

        use_ml = config["ml"] and neural_available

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
                "literacy_level": 3,
            }

            t0 = time.time()

            # Step 1: Generate portfolio
            if use_ml:
                portfolio = _build_portfolio_from_ml(neural, client)
            else:
                portfolio = _build_portfolio_from_rules(client)

            risk_scores.append(portfolio.get("risk_score", 0))

            # Step 2: Compliance check (if enabled)
            if config["compliance"]:
                result = engine.evaluate_portfolio(client, portfolio)
                if result["violations"]:
                    violations_count += 1
                else:
                    compliant_count += 1
            else:
                compliant_count += 1  # Assume compliant when not checking

            # Step 3: Educator (if enabled)
            if config["educator"]:
                risk_result = assess_risk_profile(client)
                risk_result["composite_score"] = portfolio.get("risk_score", 50)
                try:
                    explanation = generate_educator_explanation(
                        client=client,
                        portfolio=portfolio,
                        risk_assessment=risk_result,
                        symbolic_trace=[],
                        compliance_report={"overall_verdict": "COMPLIANT"},
                    )
                    explanation_lengths.append(len(explanation))
                except Exception:
                    explanation_lengths.append(0)
            else:
                explanation_lengths.append(0)

            processing_times.append(time.time() - t0)

        total = len(sample)
        results[config_name] = {
            "total_profiles": total,
            "compliant": compliant_count,
            "non_compliant": violations_count,
            "compliance_rate": round(compliant_count / max(total, 1) * 100, 2),
            "avg_risk_score": round(float(np.mean(risk_scores)), 2),
            "avg_explanation_length": round(float(np.mean(explanation_lengths)), 0),
            "avg_processing_time_ms": round(float(np.mean(processing_times)) * 1000, 2),
            "total_processing_time_s": round(float(np.sum(processing_times)), 2),
        }

    return results


def format_ablation_table(results: dict[str, Any]) -> str:
    """Format ablation results as a markdown table."""
    lines = [
        "| Configuration | Compliance Rate | Avg Risk Score | Avg Explanation (chars) | Avg Time (ms) |",
        "|---|---|---|---|---|",
    ]
    labels = {
        "full_pca_mse": "Full PCA-MSE",
        "ml_only": "ML Only",
        "rules_only": "Rules Only",
        "no_educator": "No Educator",
    }
    for config_name, data in results.items():
        label = labels.get(config_name, config_name)
        lines.append(
            f"| {label} | {data['compliance_rate']}% | {data['avg_risk_score']} | "
            f"{int(data['avg_explanation_length'])} | {data['avg_processing_time_ms']} |"
        )
    return "\n".join(lines)

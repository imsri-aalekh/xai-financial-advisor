"""
DiCE-Style Counterfactual Explainer
=====================================
Generates diverse "what-if" scenarios for financial plans using
a simplified counterfactual generation approach.

This provides Layer 2 of the multi-layer XAI framework:
Actionable counterfactual explanations that show advisors
what a client could change to achieve a better outcome.

Since we don't need a trained ML classifier for counterfactuals
on our rule-based system, we directly perturb input features and
re-run the financial tools to find minimal changes that flip
the retirement plan from "AT RISK" to "STRONG."

References:
    - Mothilal et al. (2020). DiCE: Diverse Counterfactual Explanations.
    - Wachter et al. (2017). Counterfactual Explanations without Opening the Black Box.
"""

from typing import Any
import copy
from src.tools.risk_profiler import assess_risk_profile
from src.tools.asset_allocator import allocate_portfolio
from src.tools.retirement_calculator import project_retirement


# ── Counterfactual Actions (perturbation strategies) ─────────────────────────

PERTURBATION_STRATEGIES = [
    {
        "id": "increase_savings",
        "label": "Increase monthly savings",
        "field": "monthly_contribution",
        "deltas": [500, 1000, 1500, 2000, 3000, 5000],
        "unit": "$/month",
    },
    {
        "id": "delay_retirement",
        "label": "Delay retirement",
        "field": "retirement_age",
        "deltas": [1, 2, 3, 5, 7],
        "unit": "years",
    },
    {
        "id": "increase_risk",
        "label": "Accept higher risk tolerance",
        "field": "risk_tolerance_score",
        "deltas": [10, 20, 30],
        "unit": "points",
    },
    {
        "id": "lump_sum",
        "label": "Add lump-sum investment",
        "field": "current_savings",
        "deltas": [25000, 50000, 100000, 200000],
        "unit": "$",
    },
    {
        "id": "reduce_debt",
        "label": "Pay off debt (redirect to savings)",
        "field": "debt_total",
        "deltas": [-10000, -25000, -50000],
        "unit": "$ reduction",
    },
]


def _run_projection_for_client(client: dict) -> dict[str, Any]:
    """Run the full pipeline for a modified client and return key metrics."""
    risk = assess_risk_profile(client)
    alloc = allocate_portfolio(
        risk_category=risk["risk_category"],
        years_to_retirement=risk["years_to_retirement"],
        current_savings=client["current_savings"],
    )
    retirement = project_retirement(
        client=client,
        portfolio_metrics=alloc["metrics"],
    )
    return {
        "risk_category": risk["risk_category"],
        "risk_score": risk["composite_score"],
        "success_probability": retirement["success_probability"],
        "median_portfolio": retirement["monte_carlo"]["terminal_values_percentiles"]["p50_median"],
        "income_replacement": retirement["income_replacement_pct"],
        "monthly_income": retirement["income_estimate"]["total_monthly_income"],
    }


def generate_counterfactuals(
    client: dict[str, Any],
    current_result: dict[str, Any],
    target_success_pct: float = 75.0,
    max_counterfactuals: int = 5,
) -> list[dict[str, Any]]:
    """
    Generate diverse counterfactual explanations.

    For each perturbation strategy, find the minimum change needed
    to achieve the target success probability. If no single change
    achieves the target, shows the best improvement found.

    Args:
        client: Original client profile.
        current_result: Current agent output (with retirement projection).
        target_success_pct: Target success probability threshold.
        max_counterfactuals: Maximum number of counterfactuals to return.

    Returns:
        List of counterfactual explanations, sorted by improvement.
    """
    current_success = current_result.get("retirement_projection", {}).get(
        "success_probability", 0
    )

    # If already meeting target, generate "further improvement" counterfactuals
    already_meeting_target = current_success >= target_success_pct

    counterfactuals = []

    for strategy in PERTURBATION_STRATEGIES:
        field = strategy["field"]
        if field not in client:
            continue

        original_value = client[field]
        best_for_strategy = None

        for delta in strategy["deltas"]:
            modified_client = copy.deepcopy(client)
            new_value = original_value + delta

            # Validate bounds
            if field == "retirement_age" and new_value > 75:
                continue
            if field == "risk_tolerance_score" and new_value > 100:
                continue
            if field == "monthly_contribution" and new_value < 0:
                continue
            if field == "current_savings" and new_value < 0:
                continue
            if field == "debt_total" and new_value < 0:
                new_value = 0

            modified_client[field] = new_value

            try:
                new_result = _run_projection_for_client(modified_client)
            except Exception:
                continue

            new_success = new_result["success_probability"]
            improvement = round(new_success - current_success, 1)

            entry = {
                "strategy": strategy["label"],
                "strategy_id": strategy["id"],
                "field": field,
                "original_value": original_value,
                "new_value": new_value,
                "change": delta,
                "change_display": f"{'+' if delta > 0 else ''}{delta:,.0f} {strategy['unit']}",
                "original_success": current_success,
                "new_success": new_success,
                "improvement": improvement,
                "new_metrics": new_result,
            }

            if not already_meeting_target:
                if new_success >= target_success_pct:
                    entry["feasibility"] = "achieves_target"
                    counterfactuals.append(entry)
                    best_for_strategy = None
                    break
                else:
                    if best_for_strategy is None or new_success > best_for_strategy["new_success"]:
                        best_for_strategy = entry
            else:
                if new_success > current_success + 1:
                    entry["feasibility"] = "further_improvement"
                    counterfactuals.append(entry)
                    best_for_strategy = None
                    break

        # If no delta achieved target, add the best improvement found
        if best_for_strategy is not None and best_for_strategy["improvement"] > 0:
            best_for_strategy["feasibility"] = "partial_improvement"
            counterfactuals.append(best_for_strategy)

    # Try combinations for at-risk plans
    if not already_meeting_target:
        combos = [
            {
                "label": "Increase savings + Delay retirement",
                "changes": {"monthly_contribution": 1000, "retirement_age": 3},
                "display": "+$1,000/mo savings AND +3 years retirement",
            },
            {
                "label": "Lump sum + Delay retirement",
                "changes": {"current_savings": 100000, "retirement_age": 2},
                "display": "+$100,000 lump sum AND +2 years retirement",
            },
            {
                "label": "Savings + Higher risk + Delay",
                "changes": {"monthly_contribution": 500, "risk_tolerance_score": 20, "retirement_age": 3},
                "display": "+$500/mo + more risk + 3yr delay",
            },
        ]

        for combo in combos:
            modified = copy.deepcopy(client)
            for cf_field, delta in combo["changes"].items():
                modified[cf_field] = modified.get(cf_field, 0) + delta
                if cf_field == "retirement_age" and modified[cf_field] > 75:
                    modified[cf_field] = 75
                if cf_field == "risk_tolerance_score" and modified[cf_field] > 100:
                    modified[cf_field] = 100

            try:
                combo_result = _run_projection_for_client(modified)
                combo_improvement = round(combo_result["success_probability"] - current_success, 1)
                if combo_improvement > 0:
                    feasibility = (
                        "achieves_target"
                        if combo_result["success_probability"] >= target_success_pct
                        else "partial_improvement"
                    )
                    counterfactuals.append({
                        "strategy": combo["label"],
                        "strategy_id": "combo",
                        "field": "combined",
                        "original_value": "N/A",
                        "new_value": "N/A",
                        "change": "Combined",
                        "change_display": combo["display"],
                        "original_success": current_success,
                        "new_success": combo_result["success_probability"],
                        "improvement": combo_improvement,
                        "new_metrics": combo_result,
                        "feasibility": feasibility,
                    })
            except Exception:
                pass

    # Sort by improvement (descending) and limit
    counterfactuals.sort(key=lambda x: x["improvement"], reverse=True)
    return counterfactuals[:max_counterfactuals]


def format_counterfactuals_text(
    counterfactuals: list[dict[str, Any]],
    client_name: str = "the client",
) -> str:
    """Generate a human-readable counterfactual explanation."""
    if not counterfactuals:
        return "No actionable counterfactuals found for this scenario."

    lines = [
        f"🔄 Counterfactual Explanations for {client_name}:",
        f"   'What changes could improve the retirement plan?'\n",
    ]

    for i, cf in enumerate(counterfactuals, 1):
        if cf["feasibility"] == "achieves_target":
            emoji = "✅"
        elif cf["feasibility"] == "partial_improvement":
            emoji = "📈"
        else:
            emoji = "💡"
        lines.append(
            f"   {emoji} Option {i}: {cf['strategy']}"
        )
        lines.append(
            f"      Change: {cf['change_display']}"
        )
        lines.append(
            f"      Success: {cf['original_success']}% → {cf['new_success']}% "
            f"(+{cf['improvement']}pp)"
        )
        lines.append("")

    return "\n".join(lines)

"""
Asset Allocator Tool
====================
Recommends portfolio allocation based on risk profile and time horizon,
using a glide-path model inspired by target-date fund methodology.

The allocator adjusts equity exposure based on:
1. Risk category (from Risk Profiler)
2. Years to retirement (glide-path adjustment)
3. Current market regime (placeholder for future enhancement)

References:
    - Markowitz, H. (1952). Portfolio Selection. The Journal of Finance.
    - Bodie, Kane & Marcus. Investments (glide-path strategies).
"""

from typing import Any
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.config import ASSET_PARAMS


# ─── Base Allocations by Risk Category ────────────────────────────────────────
# These represent the "neutral" allocations before glide-path adjustment
BASE_ALLOCATIONS = {
    "Conservative": {
        "us_stocks": 0.15,
        "intl_stocks": 0.05,
        "bonds": 0.55,
        "reits": 0.05,
        "cash": 0.20,
    },
    "Moderately Conservative": {
        "us_stocks": 0.25,
        "intl_stocks": 0.10,
        "bonds": 0.45,
        "reits": 0.05,
        "cash": 0.15,
    },
    "Moderate": {
        "us_stocks": 0.35,
        "intl_stocks": 0.15,
        "bonds": 0.30,
        "reits": 0.10,
        "cash": 0.10,
    },
    "Moderately Aggressive": {
        "us_stocks": 0.40,
        "intl_stocks": 0.20,
        "bonds": 0.20,
        "reits": 0.15,
        "cash": 0.05,
    },
    "Aggressive": {
        "us_stocks": 0.45,
        "intl_stocks": 0.25,
        "bonds": 0.10,
        "reits": 0.17,
        "cash": 0.03,
    },
}


def _apply_glide_path(
    base_alloc: dict[str, float], years_to_retirement: int
) -> dict[str, float]:
    """
    Apply a glide-path adjustment: as retirement approaches, shift from
    equities to bonds and cash for capital preservation.

    The glide-path reduces equity exposure by ~1.5% per year when within
    15 years of retirement.
    """
    if years_to_retirement >= 15:
        return base_alloc.copy()

    # Shift factor: 0 (at retirement) to 1 (15+ years out)
    shift_pct = max(0, (15 - years_to_retirement)) * 0.015

    adjusted = base_alloc.copy()
    equity_reduction = shift_pct

    # Reduce equities
    us_stock_reduction = equity_reduction * 0.6
    intl_stock_reduction = equity_reduction * 0.3
    reit_reduction = equity_reduction * 0.1

    adjusted["us_stocks"] = max(0.05, adjusted["us_stocks"] - us_stock_reduction)
    adjusted["intl_stocks"] = max(0.03, adjusted["intl_stocks"] - intl_stock_reduction)
    adjusted["reits"] = max(0.02, adjusted["reits"] - reit_reduction)

    # Increase bonds and cash
    total_reduction = (
        (base_alloc["us_stocks"] - adjusted["us_stocks"])
        + (base_alloc["intl_stocks"] - adjusted["intl_stocks"])
        + (base_alloc["reits"] - adjusted["reits"])
    )
    adjusted["bonds"] += total_reduction * 0.7
    adjusted["cash"] += total_reduction * 0.3

    # Normalize to sum to 1.0
    total = sum(adjusted.values())
    adjusted = {k: round(v / total, 4) for k, v in adjusted.items()}

    return adjusted


def _compute_portfolio_metrics(allocation: dict[str, float]) -> dict[str, float]:
    """
    Compute expected portfolio return and volatility based on asset class
    weights and historical parameters. Uses simple weighted average (no
    covariance matrix for simplicity in v1).
    """
    expected_return = sum(
        allocation[asset] * ASSET_PARAMS[asset]["expected_return"]
        for asset in allocation
    )

    # Simplified volatility (weighted average of individual volatilities)
    # Note: This overestimates risk since it ignores diversification benefit
    # A full implementation would use a covariance matrix
    portfolio_volatility = sum(
        allocation[asset] * ASSET_PARAMS[asset]["std_dev"]
        for asset in allocation
    )

    # Diversification discount (approximate)
    num_assets_with_weight = sum(1 for w in allocation.values() if w >= 0.05)
    diversification_factor = max(0.65, 1 - (num_assets_with_weight * 0.07))
    portfolio_volatility *= diversification_factor

    sharpe_ratio = (expected_return - 0.045) / portfolio_volatility if portfolio_volatility > 0 else 0

    return {
        "expected_annual_return": round(expected_return, 4),
        "expected_annual_return_pct": f"{expected_return * 100:.2f}%",
        "portfolio_volatility": round(portfolio_volatility, 4),
        "portfolio_volatility_pct": f"{portfolio_volatility * 100:.2f}%",
        "sharpe_ratio": round(sharpe_ratio, 3),
    }


def allocate_portfolio(
    risk_category: str,
    years_to_retirement: int,
    current_savings: float = 0,
) -> dict[str, Any]:
    """
    Recommend a portfolio allocation based on risk profile and time horizon.

    Args:
        risk_category: One of 'Conservative', 'Moderately Conservative',
                      'Moderate', 'Moderately Aggressive', 'Aggressive'.
        years_to_retirement: Number of years until planned retirement.
        current_savings: Current total investment savings (for dollar amounts).

    Returns:
        Dictionary with allocation percentages, dollar amounts, portfolio
        metrics, and reasoning trace.
    """
    if risk_category not in BASE_ALLOCATIONS:
        raise ValueError(
            f"Unknown risk category: {risk_category}. "
            f"Must be one of {list(BASE_ALLOCATIONS.keys())}"
        )

    # Get base allocation and apply glide-path
    base = BASE_ALLOCATIONS[risk_category]
    adjusted = _apply_glide_path(base, years_to_retirement)

    # Compute portfolio metrics
    metrics = _compute_portfolio_metrics(adjusted)

    # Build human-readable allocation table
    allocation_table = []
    for asset_key, weight in adjusted.items():
        asset_info = ASSET_PARAMS[asset_key]
        allocation_table.append({
            "asset_class": asset_info["label"],
            "weight": round(weight, 4),
            "weight_pct": f"{weight * 100:.1f}%",
            "dollar_amount": round(current_savings * weight, 2) if current_savings else 0,
            "expected_return": f"{asset_info['expected_return'] * 100:.1f}%",
            "risk_std_dev": f"{asset_info['std_dev'] * 100:.1f}%",
        })

    # Generate reasoning
    glide_path_applied = years_to_retirement < 15
    total_equity = adjusted["us_stocks"] + adjusted["intl_stocks"]
    total_fixed = adjusted["bonds"] + adjusted["cash"]

    reasoning_parts = [
        f"Portfolio Allocation ({risk_category} profile):",
        f"  • Total Equity Exposure: {total_equity * 100:.1f}%",
        f"  • Total Fixed Income + Cash: {total_fixed * 100:.1f}%",
        f"  • REITs (Alternatives): {adjusted['reits'] * 100:.1f}%",
        f"  • Expected Annual Return: {metrics['expected_annual_return_pct']}",
        f"  • Portfolio Volatility: {metrics['portfolio_volatility_pct']}",
        f"  • Sharpe Ratio: {metrics['sharpe_ratio']}",
    ]

    if glide_path_applied:
        reasoning_parts.append(
            f"  • ⚠ Glide-path adjustment applied: {years_to_retirement} years "
            f"to retirement, so equity was reduced and bonds/cash increased"
        )
    else:
        reasoning_parts.append(
            f"  • No glide-path adjustment needed: {years_to_retirement} years "
            f"to retirement (>15 years)"
        )

    return {
        "risk_category": risk_category,
        "allocation": adjusted,
        "allocation_table": allocation_table,
        "metrics": metrics,
        "glide_path_applied": glide_path_applied,
        "total_equity_pct": round(total_equity * 100, 1),
        "total_fixed_pct": round(total_fixed * 100, 1),
        "reasoning": "\n".join(reasoning_parts),
    }

"""
Retirement Calculator Tool
===========================
Projects retirement outcomes using Monte Carlo simulation to estimate
portfolio growth, success probability, and income replacement ratio.

The calculator models:
1. Accumulation phase: current savings + contributions → retirement
2. Distribution phase: retirement portfolio → income withdrawals
3. Stochastic returns via Monte Carlo simulation

References:
    - Bengen, W. P. (1994). Determining Withdrawal Rates. Journal of Financial Planning.
    - SCF 2022 retirement asset distributions (Federal Reserve).
"""

import numpy as np
from typing import Any
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.config import INFLATION_RATE, MONTE_CARLO_SIMULATIONS, SOCIAL_SECURITY_MAX


def _run_monte_carlo_accumulation(
    current_savings: float,
    monthly_contribution: float,
    expected_return: float,
    volatility: float,
    years: int,
    n_simulations: int = MONTE_CARLO_SIMULATIONS,
    employer_match_pct: float = 0.0,
) -> np.ndarray:
    """
    Run Monte Carlo simulation for the accumulation phase.
    Returns array of terminal portfolio values.
    """
    np.random.seed(42)  # Reproducibility for demo
    monthly_return = expected_return / 12
    monthly_vol = volatility / np.sqrt(12)
    total_months = years * 12

    # Base monthly contribution including employer match
    base_monthly = monthly_contribution * (1 + employer_match_pct / 100)

    terminal_values = np.zeros(n_simulations)

    for sim in range(n_simulations):
        portfolio = current_savings
        contrib = base_monthly  # Reset per simulation

        for month in range(total_months):
            # Log-normal return simulation (prevents negative returns)
            log_r = np.random.normal(
                monthly_return - 0.5 * monthly_vol ** 2,
                monthly_vol,
            )
            r = np.exp(log_r) - 1
            portfolio = portfolio * (1 + r) + contrib

            # Increase contributions annually by 2% (salary growth)
            if month > 0 and month % 12 == 0:
                contrib *= 1.02

        terminal_values[sim] = max(0, portfolio)

    return terminal_values


def _estimate_retirement_income(
    portfolio_value: float,
    withdrawal_rate: float = 0.04,
    social_security_monthly: float = 0.0,
) -> dict[str, float]:
    """Estimate annual and monthly retirement income."""
    annual_withdrawal = portfolio_value * withdrawal_rate
    monthly_withdrawal = annual_withdrawal / 12
    monthly_ss = social_security_monthly
    total_monthly = monthly_withdrawal + monthly_ss

    return {
        "annual_portfolio_income": round(annual_withdrawal, 2),
        "monthly_portfolio_income": round(monthly_withdrawal, 2),
        "monthly_social_security": round(monthly_ss, 2),
        "total_monthly_income": round(total_monthly, 2),
        "total_annual_income": round(total_monthly * 12, 2),
    }


def project_retirement(
    client: dict[str, Any],
    portfolio_metrics: dict[str, float],
) -> dict[str, Any]:
    """
    Project retirement outcomes using Monte Carlo simulation.

    Args:
        client: Client profile dictionary.
        portfolio_metrics: Dict with 'expected_annual_return' and
                          'portfolio_volatility' from asset allocator.

    Returns:
        Comprehensive retirement projection with Monte Carlo results,
        income estimates, success probability, and actionable insights.
    """
    years_to_retirement = client["retirement_age"] - client["age"]
    expected_return = portfolio_metrics["expected_annual_return"]
    volatility = portfolio_metrics["portfolio_volatility"]

    # ── Monte Carlo Simulation ────────────────────────────────────────────
    terminal_values = _run_monte_carlo_accumulation(
        current_savings=client["current_savings"],
        monthly_contribution=client["monthly_contribution"],
        expected_return=expected_return,
        volatility=volatility,
        years=years_to_retirement,
        employer_match_pct=client.get("employer_match_pct", 0),
    )

    # ── Statistical Summary ───────────────────────────────────────────────
    percentiles = {
        "p10": round(np.percentile(terminal_values, 10), 2),
        "p25": round(np.percentile(terminal_values, 25), 2),
        "p50_median": round(np.percentile(terminal_values, 50), 2),
        "p75": round(np.percentile(terminal_values, 75), 2),
        "p90": round(np.percentile(terminal_values, 90), 2),
    }
    mean_value = round(np.mean(terminal_values), 2)

    # ── Income Replacement Analysis ───────────────────────────────────────
    # Estimate Social Security (simplified)
    ss_monthly = min(
        client["income"] * 0.35 / 12,  # ~35% replacement for average earner
        SOCIAL_SECURITY_MAX,
    )

    # Use median portfolio value for income estimation
    income_estimate = _estimate_retirement_income(
        portfolio_value=percentiles["p50_median"],
        withdrawal_rate=0.04,  # 4% safe withdrawal rate (Bengen, 1994)
        social_security_monthly=ss_monthly if client["retirement_age"] >= 62 else 0,
    )

    # Income replacement ratio
    current_monthly_income = client["income"] / 12
    income_replacement_ratio = round(
        income_estimate["total_monthly_income"] / current_monthly_income, 4
    ) if current_monthly_income > 0 else 0

    # ── Retirement Readiness Assessment ───────────────────────────────────
    # Target: 80% income replacement (industry standard)
    target_replacement = 0.80
    target_monthly_income = current_monthly_income * target_replacement
    target_annual_income = target_monthly_income * 12
    target_portfolio_at_retirement = target_annual_income / 0.04  # 4% rule

    # Success probability: % of simulations meeting the target
    success_count = np.sum(terminal_values >= target_portfolio_at_retirement)
    success_probability = round(success_count / len(terminal_values) * 100, 1)

    # Shortfall analysis
    median_shortfall = max(0, target_portfolio_at_retirement - percentiles["p50_median"])
    monthly_shortfall = max(0, target_monthly_income - income_estimate["total_monthly_income"])

    # ── Actionable Recommendations ────────────────────────────────────────
    recommendations = []
    if success_probability < 50:
        recommendations.append(
            f"⚠ CRITICAL: Only {success_probability}% chance of meeting retirement goal. "
            "Consider significantly increasing savings or delaying retirement."
        )
    elif success_probability < 75:
        recommendations.append(
            f"⚡ CAUTION: {success_probability}% success probability. "
            "Consider increasing monthly contributions or adjusting retirement age."
        )
    else:
        recommendations.append(
            f"✅ STRONG: {success_probability}% success probability. "
            "Current plan is on track for retirement goal."
        )

    if monthly_shortfall > 0:
        additional_monthly = round(monthly_shortfall / (years_to_retirement * 12) * 25, 2)
        recommendations.append(
            f"  → To close the gap: increase monthly savings by ~${additional_monthly:,.0f}"
        )

    if income_replacement_ratio < 0.6:
        delay_years = min(5, max(1, int((0.8 - income_replacement_ratio) * 10)))
        recommendations.append(
            f"  → Alternative: delay retirement by {delay_years} year(s) to improve outcome"
        )

    # ── Generate Reasoning Trace ──────────────────────────────────────────
    reasoning_parts = [
        f"Retirement Projection ({years_to_retirement} years to retirement):",
        f"  • Current savings: ${client['current_savings']:,.0f}",
        f"  • Monthly contribution: ${client['monthly_contribution']:,.0f} "
        f"(+ {client.get('employer_match_pct', 0)}% employer match)",
        f"  • Expected return: {expected_return * 100:.1f}% | Volatility: {volatility * 100:.1f}%",
        f"  • Median projected portfolio at retirement: ${percentiles['p50_median']:,.0f}",
        f"  • Target portfolio needed (80% replacement): ${target_portfolio_at_retirement:,.0f}",
        f"  • Success probability: {success_probability}%",
        f"  • Income replacement ratio: {income_replacement_ratio * 100:.1f}%",
        f"  • Monte Carlo simulations: {MONTE_CARLO_SIMULATIONS}",
    ]

    return {
        "years_to_retirement": years_to_retirement,
        "monte_carlo": {
            "n_simulations": MONTE_CARLO_SIMULATIONS,
            "terminal_values_percentiles": percentiles,
            "mean_terminal_value": mean_value,
        },
        "income_estimate": income_estimate,
        "income_replacement_ratio": income_replacement_ratio,
        "income_replacement_pct": f"{income_replacement_ratio * 100:.1f}%",
        "target": {
            "replacement_ratio": target_replacement,
            "target_monthly_income": round(target_monthly_income, 2),
            "target_portfolio": round(target_portfolio_at_retirement, 2),
        },
        "success_probability": success_probability,
        "median_shortfall": round(median_shortfall, 2),
        "monthly_shortfall": round(monthly_shortfall, 2),
        "recommendations": recommendations,
        "reasoning": "\n".join(reasoning_parts),
    }

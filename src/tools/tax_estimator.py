"""
Tax Estimator Tool
==================
Estimates federal income tax liability and the impact of tax-advantaged
investment accounts (401k, IRA, Roth) on after-tax returns.

Implements 2024 U.S. federal tax brackets for single and married filing
jointly. Provides insights on tax-efficient investment strategies.

References:
    - IRS Revenue Procedure 2023-34 (2024 tax brackets).
    - Reichenstein, W. (2007). After-tax Asset Allocation. Financial Analysts Journal.
"""

from typing import Any
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.config import FEDERAL_TAX_BRACKETS_SINGLE, FEDERAL_TAX_BRACKETS_MARRIED


def _compute_federal_tax(taxable_income: float, filing_status: str) -> dict[str, Any]:
    """
    Compute federal income tax using progressive bracket system.
    Returns tax amount, effective rate, and marginal rate.
    """
    brackets = (
        FEDERAL_TAX_BRACKETS_MARRIED
        if filing_status == "married"
        else FEDERAL_TAX_BRACKETS_SINGLE
    )

    # Standard deduction
    standard_deduction = 29200 if filing_status == "married" else 14600
    taxable = max(0, taxable_income - standard_deduction)

    total_tax = 0.0
    prev_limit = 0
    marginal_rate = 0.10
    bracket_breakdown = []

    for limit, rate in brackets:
        if taxable <= 0:
            break
        bracket_amount = min(taxable, limit - prev_limit)
        bracket_tax = bracket_amount * rate
        total_tax += bracket_tax
        taxable -= bracket_amount
        marginal_rate = rate

        if bracket_amount > 0:
            bracket_breakdown.append({
                "bracket": f"${prev_limit:,.0f} - ${limit:,.0f}" if limit < float('inf') else f"${prev_limit:,.0f}+",
                "rate": f"{rate * 100:.0f}%",
                "taxable_in_bracket": round(bracket_amount, 2),
                "tax_in_bracket": round(bracket_tax, 2),
            })

        prev_limit = limit

    effective_rate = total_tax / taxable_income if taxable_income > 0 else 0

    return {
        "federal_tax": round(total_tax, 2),
        "effective_rate": round(effective_rate, 4),
        "effective_rate_pct": f"{effective_rate * 100:.2f}%",
        "marginal_rate": marginal_rate,
        "marginal_rate_pct": f"{marginal_rate * 100:.0f}%",
        "standard_deduction": standard_deduction,
        "bracket_breakdown": bracket_breakdown,
    }


def _analyze_tax_advantage(
    income: float,
    monthly_contribution: float,
    has_401k: bool,
    has_ira: bool,
    employer_match_pct: float,
    filing_status: str,
    expected_return: float,
    years: int,
) -> dict[str, Any]:
    """
    Analyze the tax benefit of using tax-advantaged accounts vs. taxable.
    """
    annual_contribution = monthly_contribution * 12

    # 401(k) limits (2024)
    max_401k = 23000
    max_ira = 7000

    # Tax-deferred contributions
    tax_deferred_amount = 0
    if has_401k:
        tax_deferred_amount += min(annual_contribution * 0.7, max_401k)
    if has_ira:
        tax_deferred_amount += min(annual_contribution * 0.3, max_ira)

    # Tax savings from deferral
    marginal_rate = _compute_federal_tax(income, filing_status)["marginal_rate"]
    annual_tax_savings = tax_deferred_amount * marginal_rate

    # Employer match value
    employer_match_annual = min(
        income * employer_match_pct / 100,
        max_401k * 0.5,  # Cap at reasonable match
    ) if has_401k else 0

    # Tax-deferred growth advantage over 'years'
    taxable_return = expected_return * (1 - marginal_rate * 0.5)  # Simplified
    deferred_growth = tax_deferred_amount * ((1 + expected_return) ** years)
    taxable_growth = tax_deferred_amount * ((1 + taxable_return) ** years)
    tax_advantage_total = deferred_growth - taxable_growth

    return {
        "annual_tax_deferred": round(tax_deferred_amount, 2),
        "annual_tax_savings": round(annual_tax_savings, 2),
        "employer_match_annual": round(employer_match_annual, 2),
        "tax_advantage_over_period": round(tax_advantage_total, 2),
        "effective_contribution_boost": f"{((annual_tax_savings + employer_match_annual) / (annual_contribution + 0.01)) * 100:.1f}%",
    }


def estimate_taxes(
    client: dict[str, Any],
    portfolio_metrics: dict[str, float] | None = None,
) -> dict[str, Any]:
    """
    Estimate tax liability and analyze tax-efficient investment strategies.

    Args:
        client: Client profile dictionary.
        portfolio_metrics: Optional portfolio metrics with expected return.

    Returns:
        Comprehensive tax analysis including federal liability, tax bracket
        breakdown, tax-advantage analysis, and reasoning trace.
    """
    income = client["income"]
    filing_status = client.get("filing_status", "single")

    # ── Federal Tax Computation ───────────────────────────────────────────
    federal = _compute_federal_tax(income, filing_status)

    # ── Tax-Advantaged Account Analysis ───────────────────────────────────
    expected_return = (
        portfolio_metrics.get("expected_annual_return", 0.08)
        if portfolio_metrics
        else 0.08
    )
    years_to_retirement = client["retirement_age"] - client["age"]

    tax_advantage = _analyze_tax_advantage(
        income=income,
        monthly_contribution=client["monthly_contribution"],
        has_401k=client.get("has_401k", False),
        has_ira=client.get("has_ira", False),
        employer_match_pct=client.get("employer_match_pct", 0),
        filing_status=filing_status,
        expected_return=expected_return,
        years=years_to_retirement,
    )

    # ── Tax-Efficient Recommendations ─────────────────────────────────────
    recommendations = []

    if not client.get("has_401k", False):
        recommendations.append(
            "📌 Consider enrolling in employer 401(k) — you're missing "
            "potential tax savings and employer matching."
        )

    if client.get("has_401k") and client.get("employer_match_pct", 0) > 0:
        recommendations.append(
            f"✅ Maximize employer match ({client['employer_match_pct']}%) — "
            f"this is ${tax_advantage['employer_match_annual']:,.0f}/year in free money."
        )

    if not client.get("has_ira", False) and income < 160000:
        recommendations.append(
            "📌 Consider opening a Roth IRA for tax-free growth "
            "(income eligible for full contribution)."
        )

    if federal["marginal_rate"] >= 0.32:
        recommendations.append(
            f"⚡ High marginal rate ({federal['marginal_rate_pct']}). "
            "Maximize pre-tax 401(k) contributions to reduce taxable income."
        )

    # ── Reasoning Trace ───────────────────────────────────────────────────
    reasoning_parts = [
        f"Tax Analysis (Filing: {filing_status}, Income: ${income:,.0f}):",
        f"  • Federal Tax: ${federal['federal_tax']:,.0f}",
        f"  • Effective Rate: {federal['effective_rate_pct']}",
        f"  • Marginal Rate: {federal['marginal_rate_pct']}",
        f"  • Annual tax savings from deferral: ${tax_advantage['annual_tax_savings']:,.0f}",
        f"  • Employer match value: ${tax_advantage['employer_match_annual']:,.0f}/year",
        f"  • Tax advantage over {years_to_retirement} years: "
        f"${tax_advantage['tax_advantage_over_period']:,.0f}",
    ]

    return {
        "federal_tax": federal,
        "tax_advantage": tax_advantage,
        "recommendations": recommendations,
        "after_tax_income": round(income - federal["federal_tax"], 2),
        "monthly_after_tax": round((income - federal["federal_tax"]) / 12, 2),
        "reasoning": "\n".join(reasoning_parts),
    }

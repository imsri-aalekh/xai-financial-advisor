"""
Synthetic Training Data Generator
===================================
Generates diverse synthetic client profiles and labels them using
the existing rule-based tools (risk profiler + asset allocator).

The generated data serves as training data for the gradient boosting
models that form the "Neural" component of NSARA-Dx.

We intentionally add noise and edge cases so that the ML model
learns patterns that SOMETIMES violate compliance rules — this
is essential for demonstrating the value of the Symbolic Rule Engine.
"""

import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.tools.risk_profiler import assess_risk_profile
from src.tools.asset_allocator import allocate_portfolio


def generate_synthetic_clients(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    """
    Generate n_samples synthetic client profiles with randomized features.

    Features are sampled from realistic distributions:
        - Age: 22–70 (skewed toward 30–50)
        - Income: $30k–$500k (log-normal)
        - Risk tolerance: 0–100 (uniform)
        - Experience: 0–40 years (bounded by age)
        - Debt: $0–$500k (exponential)
        - Retirement age: 55–75

    Returns:
        DataFrame with client features.
    """
    rng = np.random.default_rng(seed)

    # ── Generate Features ─────────────────────────────────────────────────
    ages = rng.integers(22, 71, size=n_samples)

    # Log-normal income (realistic distribution)
    incomes = np.clip(
        rng.lognormal(mean=11.2, sigma=0.5, size=n_samples),
        30000, 500000
    ).astype(int)

    # Risk tolerance (uniform — no inherent bias)
    risk_tolerances = rng.integers(5, 100, size=n_samples)

    # Experience (bounded by age - 18, minimum 0)
    max_exp = np.clip(ages - 18, 0, 45)
    experiences = np.array([
        rng.integers(0, max(me, 1) + 1) for me in max_exp
    ])

    # Debt (exponential — most have modest debt, some have high)
    debts = np.clip(
        rng.exponential(scale=50000, size=n_samples),
        0, 500000
    ).astype(int)

    # Retirement age (55–75, with mode around 65)
    retirement_ages = np.clip(
        rng.normal(loc=65, scale=4, size=n_samples).astype(int),
        55, 75
    )
    # Ensure retirement_age > current age
    retirement_ages = np.maximum(retirement_ages, ages + 2)

    # Current savings (correlated with age and income)
    savings_base = incomes * (ages - 22) * 0.05
    savings_noise = rng.normal(1.0, 0.4, size=n_samples)
    current_savings = np.clip(savings_base * savings_noise, 0, 5000000).astype(int)

    # Monthly contributions (fraction of income)
    monthly_contributions = np.clip(
        (incomes / 12 * rng.uniform(0.05, 0.25, size=n_samples)).astype(int),
        100, 10000
    )

    # Monthly expenses
    monthly_expenses = np.clip(
        (incomes / 12 * rng.uniform(0.4, 0.7, size=n_samples)).astype(int),
        1500, 25000
    )

    # Filing status
    filing_statuses = rng.choice(["single", "married"], size=n_samples, p=[0.45, 0.55])

    # Dependents
    dependents = rng.choice([0, 0, 1, 1, 2, 2, 3], size=n_samples)

    # Literacy level (1–5)
    literacy_levels = rng.integers(1, 6, size=n_samples)

    df = pd.DataFrame({
        "age": ages,
        "income": incomes,
        "risk_tolerance_score": risk_tolerances,
        "investment_experience_years": experiences,
        "debt_total": debts,
        "retirement_age": retirement_ages,
        "current_savings": current_savings,
        "monthly_contribution": monthly_contributions,
        "monthly_expenses": monthly_expenses,
        "filing_status": filing_statuses,
        "dependents": dependents,
        "literacy_level": literacy_levels,
    })

    # Derived features
    df["years_to_retirement"] = df["retirement_age"] - df["age"]
    df["debt_to_income"] = (df["debt_total"] / df["income"].clip(lower=1)).round(4)
    df["savings_rate"] = (
        df["monthly_contribution"] / (df["income"] / 12).clip(lower=1)
    ).round(4)

    return df


def label_with_rule_based_tools(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run each synthetic client through the existing rule-based tools
    to generate ground truth labels for the ML models.

    Labels:
        - risk_score: Composite risk score (0–100)
        - risk_category: Risk category string
        - alloc_us_stocks, alloc_intl_stocks, alloc_bonds, alloc_reits, alloc_cash: Portfolio weights
    """
    risk_scores = []
    risk_categories = []
    alloc_us = []
    alloc_intl = []
    alloc_bonds = []
    alloc_reits = []
    alloc_cash = []

    for _, row in df.iterrows():
        client = row.to_dict()
        client["name"] = "Synthetic"
        client["has_401k"] = True
        client["employer_match_pct"] = 4.0
        client["has_ira"] = False
        client["goals"] = ["Retirement"]
        client["description"] = ""

        try:
            risk = assess_risk_profile(client)
            risk_scores.append(risk["composite_score"])
            risk_categories.append(risk["risk_category"])

            alloc = allocate_portfolio(
                risk_category=risk["risk_category"],
                years_to_retirement=risk["years_to_retirement"],
                current_savings=int(client["current_savings"]),
            )
            alloc_us.append(alloc["allocation"]["us_stocks"])
            alloc_intl.append(alloc["allocation"]["intl_stocks"])
            alloc_bonds.append(alloc["allocation"]["bonds"])
            alloc_reits.append(alloc["allocation"]["reits"])
            alloc_cash.append(alloc["allocation"]["cash"])
        except Exception:
            risk_scores.append(50.0)
            risk_categories.append("Moderate")
            alloc_us.append(0.35)
            alloc_intl.append(0.15)
            alloc_bonds.append(0.30)
            alloc_reits.append(0.10)
            alloc_cash.append(0.10)

    df["risk_score"] = risk_scores
    df["risk_category"] = risk_categories
    df["alloc_us_stocks"] = alloc_us
    df["alloc_intl_stocks"] = alloc_intl
    df["alloc_bonds"] = alloc_bonds
    df["alloc_reits"] = alloc_reits
    df["alloc_cash"] = alloc_cash

    return df


def generate_and_save(n_samples: int = 5000, output_path: str = None):
    """Generate synthetic data, label it, and save to CSV."""
    if output_path is None:
        output_path = os.path.join(
            os.path.dirname(__file__), '..', '..', 'data', 'synthetic', 'training_data.csv'
        )

    print(f"🔄 Generating {n_samples} synthetic client profiles...")
    df = generate_synthetic_clients(n_samples)

    print(f"🏷️  Labeling with rule-based tools (risk profiler + asset allocator)...")
    df = label_with_rule_based_tools(df)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"✅ Saved training data to: {output_path}")
    print(f"   Shape: {df.shape}")
    print(f"   Risk score range: {df['risk_score'].min():.1f} – {df['risk_score'].max():.1f}")
    print(f"   Risk categories: {df['risk_category'].value_counts().to_dict()}")

    return df


if __name__ == "__main__":
    generate_and_save()

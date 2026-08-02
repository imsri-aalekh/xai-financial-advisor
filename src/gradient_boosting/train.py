"""
PCA-MSE Gradient Boosting Engine: Training Pipeline
=============================================
Generates synthetic data, trains both gradient boosting models,
and validates them.

Usage:
    python -m src.gradient_boosting.train
    python -m src.gradient_boosting.train --samples 10000
    python -m src.gradient_boosting.train --test-violations
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.gradient_boosting.data_generator import generate_and_save
from src.gradient_boosting.model import train_models, GradientBoostingEngine
from src.symbolic.rule_engine import SymbolicRuleEngine


def test_violations(n_tests: int = 200):
    """
    Test how often the ML model's predictions violate compliance rules.

    This is the KEY thesis result:
        "Without Module 3 (Symbolic Rule Engine), the ML model would
         have recommended a non-compliant portfolio in X% of cases."
    """
    from src.gradient_boosting.data_generator import generate_synthetic_clients

    print("\n" + "=" * 70)
    print("  🔬 PCA-MSE VIOLATION ANALYSIS")
    print("  Testing ML predictions against Symbolic Rule Engine")
    print("=" * 70)

    engine = GradientBoostingEngine()
    if not engine.load():
        print("❌ Models not found. Run training first.")
        return

    rule_engine = SymbolicRuleEngine()

    # Generate test clients
    df = generate_synthetic_clients(n_tests, seed=999)

    violations_found = 0
    warnings_found = 0
    violation_details = []

    for _, row in df.iterrows():
        client = row.to_dict()
        client["name"] = "Test"
        client["has_401k"] = True
        client["employer_match_pct"] = 4.0
        client["has_ira"] = False
        client["goals"] = ["Retirement"]
        client["description"] = ""

        # Get ML prediction
        risk_score = engine.predict_risk_score(client)
        alloc_weights = engine.predict_allocation(client, risk_score)

        # Convert to portfolio format for rule engine
        us_eq = alloc_weights.get("alloc_us_stocks", 0)
        intl_eq = alloc_weights.get("alloc_intl_stocks", 0)
        total_equity = round((us_eq + intl_eq) * 100, 1)
        bonds_w = alloc_weights.get("alloc_bonds", 0)
        cash_w = alloc_weights.get("alloc_cash", 0)
        total_fixed = round((bonds_w + cash_w) * 100, 1)

        portfolio = {
            "allocation": {
                "us_stocks": us_eq,
                "intl_stocks": intl_eq,
                "bonds": bonds_w,
                "reits": alloc_weights.get("alloc_reits", 0),
                "cash": cash_w,
            },
            "total_equity_pct": total_equity,
            "total_fixed_pct": total_fixed,
            "reasoning": "ML-predicted allocation",
        }

        # Run symbolic validation
        result = rule_engine.evaluate_portfolio(client, portfolio)

        if result["violations"]:
            violations_found += 1
            for v in result["violations"]:
                violation_details.append({
                    "age": client["age"],
                    "risk_score": risk_score,
                    "equity_pct": total_equity,
                    "rule": v["rule_id"],
                    "description": v["description"],
                })

        if result["warnings"]:
            warnings_found += 1

    violation_rate = (violations_found / n_tests) * 100
    warning_rate = (warnings_found / n_tests) * 100

    print(f"\n  📊 Results ({n_tests} test clients):")
    print(f"  {'─' * 50}")
    print(f"  ❌ Compliance Violations: {violations_found}/{n_tests} ({violation_rate:.1f}%)")
    print(f"  ⚠️  Warnings: {warnings_found}/{n_tests} ({warning_rate:.1f}%)")
    print(f"  ✅ Fully Compliant: {n_tests - violations_found}/{n_tests} ({100-violation_rate:.1f}%)")

    if violation_details:
        print(f"\n  📋 Sample Violations (first 10):")
        for v in violation_details[:10]:
            print(
                f"    [{v['rule']}] Age={v['age']}, Risk={v['risk_score']:.0f}, "
                f"Equity={v['equity_pct']}%: {v['description']}"
            )

    print(f"\n  💡 THESIS INSIGHT:")
    print(f"     Without the Symbolic Rule Engine (Module 3), the ML model")
    print(f"     would have recommended non-compliant portfolios in")
    print(f"     {violation_rate:.1f}% of cases. The Predictive & Compliant architecture")
    print(f"     catches ALL of these violations before they reach the client.")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="PCA-MSE Gradient Boosting Engine: Training Pipeline"
    )
    parser.add_argument(
        "--samples", type=int, default=5000,
        help="Number of synthetic samples to generate (default: 5000)"
    )
    parser.add_argument(
        "--test-violations", action="store_true",
        help="After training, test how often ML violates compliance rules"
    )
    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("  🧠 PCA-MSE Gradient Boosting Engine: Training Pipeline")
    print("=" * 70)

    # Step 1: Generate synthetic data
    print("\n📦 STEP 1: Generate Synthetic Training Data")
    print("─" * 50)
    generate_and_save(n_samples=args.samples)

    # Step 2: Train models
    print("\n📦 STEP 2: Train Gradient Boosting Models")
    print("─" * 50)
    metrics = train_models()

    print("\n📦 STEP 3: Training Summary")
    print("─" * 50)
    print(f"  Risk Model:  R² = {metrics['risk_model']['r2']:.4f}, "
          f"MAE = {metrics['risk_model']['mae']:.2f}")
    for target, m in metrics["allocation_model"].items():
        print(f"  {target:<25} R² = {m['r2']:.4f}, MAE = {m['mae']:.4f}")

    # Step 3: Validate model loads
    print("\n📦 STEP 4: Validate Model Loading")
    print("─" * 50)
    engine = GradientBoostingEngine()
    if engine.load():
        print("  ✅ Models loaded successfully")

        # Quick test
        test_client = {
            "age": 35, "income": 120000, "risk_tolerance_score": 65,
            "investment_experience_years": 8, "debt_total": 30000,
            "retirement_age": 62, "current_savings": 200000,
        }
        risk = engine.predict_risk_score(test_client)
        alloc = engine.predict_allocation(test_client, risk)
        print(f"  Test prediction. Risk: {risk:.1f}, Allocation: {alloc}")
    else:
        print("  ❌ Failed to load models")

    # Step 4: Violation analysis
    if args.test_violations:
        test_violations()

    print("\n✅ Training pipeline complete!")
    print("   Run `python demo.py --client CLIENT_001` to see the ML model in action.\n")


if __name__ == "__main__":
    main()

"""
PCA-MSE Evaluation Runner
============================
CLI script that runs all evaluation metrics and ablation study,
outputs results to console and saves to data/evaluation_results/.

Usage:
    python -m src.evaluation.run_evaluation              # Run all
    python -m src.evaluation.run_evaluation --quick       # Quick mode (fewer samples)
    python -m src.evaluation.run_evaluation --metrics     # Metrics only
    python -m src.evaluation.run_evaluation --ablation    # Ablation only
"""

import argparse
import json
import os
import sys
from pathlib import Path
from datetime import datetime

# Add project root
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.evaluation.metrics import (
    compliance_interception_rate,
    recalibration_success_rate,
    shap_faithfulness_score,
)
from src.evaluation.ablation import run_ablation_study, format_ablation_table


RESULTS_DIR = Path(__file__).parent.parent.parent / "data" / "evaluation_results"


def run_all_metrics(quick: bool = False) -> dict:
    """Run all 3 fast metrics (coverage excluded — requires full agent runs)."""
    n = 100 if quick else 500
    n_shap = 50 if quick else 100

    print("=" * 70)
    print("  PCA-MSE EVALUATION FRAMEWORK")
    print("=" * 70)

    # Metric 1: Compliance Interception Rate
    print("\n📊 Metric 1: Compliance Interception Rate...")
    cir = compliance_interception_rate(n_samples=n)
    print(f"   Tested: {cir['total_tested']} profiles")
    print(f"   ML Violations Caught: {cir['ml_violations']} ({cir['interception_rate']}%)")
    print(f"   ML Compliant: {cir['ml_compliant']}")
    if cir["violation_breakdown"]:
        print(f"   Violation Breakdown:")
        for rule_id, count in sorted(cir["violation_breakdown"].items()):
            print(f"     {rule_id}: {count} violations")

    # Metric 2: Recalibration Success Rate
    print("\n🔄 Metric 2: Recalibration Success Rate...")
    rsr = recalibration_success_rate(n_samples=n)
    print(f"   Non-Compliant Portfolios: {rsr['total_non_compliant_portfolios']}")
    print(f"   Resolved by Recalibration: {rsr['resolved_by_recalibration']}")
    print(f"   Unresolved: {rsr['unresolved']}")
    print(f"   Success Rate: {rsr['success_rate']}%")

    # Metric 3: SHAP Faithfulness
    print("\n🔍 Metric 3: SHAP Faithfulness Score...")
    sf = shap_faithfulness_score(n_samples=n_shap)
    if "error" in sf:
        print(f"   ⚠ {sf['error']}")
    else:
        print(f"   Tested: {sf['total_tested']} profiles")
        print(f"   Faithful: {sf['faithful']} | Unfaithful: {sf['unfaithful']}")
        print(f"   Faithfulness Score: {sf['faithfulness_score']}%")

    return {
        "compliance_interception_rate": cir,
        "recalibration_success_rate": rsr,
        "shap_faithfulness_score": sf,
    }


def run_ablation(quick: bool = False) -> dict:
    """Run ablation study."""
    n = 50 if quick else 200

    print("\n" + "=" * 70)
    print("  ABLATION STUDY")
    print("=" * 70)

    print(f"\n⚗️  Running ablation study with {n} profiles across 4 configurations...")
    results = run_ablation_study(n_samples=n)

    print("\n" + format_ablation_table(results))

    return results


def save_results(metrics: dict, ablation: dict) -> Path:
    """Save all results to JSON file."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = RESULTS_DIR / f"evaluation_{timestamp}.json"

    combined = {
        "timestamp": datetime.now().isoformat(),
        "metrics": metrics,
        "ablation": ablation,
    }

    with open(output_path, "w") as f:
        json.dump(combined, f, indent=2, default=str)

    print(f"\n💾 Results saved to: {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="PCA-MSE Evaluation Runner")
    parser.add_argument("--quick", action="store_true", help="Quick mode (fewer samples)")
    parser.add_argument("--metrics", action="store_true", help="Run metrics only")
    parser.add_argument("--ablation", action="store_true", help="Run ablation only")
    args = parser.parse_args()

    run_metrics_flag = not args.ablation or args.metrics
    run_ablation_flag = not args.metrics or args.ablation

    metrics = {}
    ablation = {}

    if run_metrics_flag:
        metrics = run_all_metrics(quick=args.quick)

    if run_ablation_flag:
        ablation = run_ablation(quick=args.quick)

    if metrics or ablation:
        save_results(metrics, ablation)

    print("\n✅ Evaluation complete!")


if __name__ == "__main__":
    main()

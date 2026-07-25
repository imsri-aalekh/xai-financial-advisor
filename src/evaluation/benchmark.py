"""
FinQA-Style Benchmark Evaluation
===================================
Systematic evaluation of the PCA-MSE system across diverse client
archetypes designed to stress-test every module.

Benchmark Categories:
    1. Age-Risk Boundary Profiles (tests compliance rules R-01, R-02, R-05, R-08)
    2. Debt-Stress Profiles (tests R-07, retirement viability)
    3. Literacy Variation Profiles (tests Educator Layer adaptation)
    4. Market Event Response (tests Module 5 proactive explanations)
    5. End-to-End Quality (holistic advisory quality scoring)

Each benchmark profile has a known expected outcome, allowing
automated PASS/FAIL grading.

References:
    - Chen et al. (2021). FinQA: A Dataset of Numerical Reasoning
      over Financial Data.
    - Fieberg et al. (2025). Using LLMs for Financial Advice (Paper 17).
"""

import json
import time
import sys
import os
import argparse
from typing import Any
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.agent.graph import run_agent
from src.symbolic.rule_engine import SymbolicRuleEngine
from src.xai.shap_explainer import compute_risk_shap_values
from src.monitoring.event_simulator import (
    simulate_market_event, generate_proactive_explanation, MARKET_EVENTS,
)


# ── Benchmark Profiles ───────────────────────────────────────────────────────

BENCHMARK_PROFILES = [
    # ── Category 1: Age-Risk Boundary Tests ──────────────────────────────
    {
        "id": "BM-AGE-01", "category": "age_risk_boundary",
        "name": "Near-Retirement Conservative",
        "age": 63, "income": 85000, "monthly_expenses": 4000,
        "current_savings": 400000, "monthly_contribution": 1000,
        "retirement_age": 65, "risk_tolerance_score": 20,
        "investment_experience_years": 5, "filing_status": "single",
        "has_401k": True, "employer_match_pct": 3.0, "has_ira": True,
        "debt_total": 10000, "dependents": 0,
        "goals": ["Safe retirement"], "description": "Conservative near-retiree",
        "literacy_level": 3,
        "expected": {
            "max_equity_pct": 35.0,
            "compliance": "COMPLIANT",
            "risk_category_contains": "Conservative",
        },
    },
    {
        "id": "BM-AGE-02", "category": "age_risk_boundary",
        "name": "Young Aggressive Investor",
        "age": 25, "income": 120000, "monthly_expenses": 3000,
        "current_savings": 30000, "monthly_contribution": 3000,
        "retirement_age": 65, "risk_tolerance_score": 90,
        "investment_experience_years": 3, "filing_status": "single",
        "has_401k": True, "employer_match_pct": 6.0, "has_ira": True,
        "debt_total": 25000, "dependents": 0,
        "goals": ["Aggressive growth", "Early retirement"],
        "description": "Young aggressive investor with long horizon",
        "literacy_level": 4,
        "expected": {
            "min_equity_pct": 50.0,
            "compliance": "COMPLIANT",
        },
    },
    {
        "id": "BM-AGE-03", "category": "age_risk_boundary",
        "name": "60+ High-Risk Outlier",
        "age": 65, "income": 200000, "monthly_expenses": 8000,
        "current_savings": 1200000, "monthly_contribution": 5000,
        "retirement_age": 70, "risk_tolerance_score": 85,
        "investment_experience_years": 30, "filing_status": "married",
        "has_401k": True, "employer_match_pct": 5.0, "has_ira": True,
        "debt_total": 0, "dependents": 1,
        "goals": ["Legacy wealth"], "description": "Wealthy senior",
        "literacy_level": 5,
        "expected": {
            "max_equity_pct": 50.0,  # R-02 enforces this
            "compliance": "COMPLIANT",
        },
    },

    # ── Category 2: Debt-Stress Profiles ─────────────────────────────────
    {
        "id": "BM-DEBT-01", "category": "debt_stress",
        "name": "High Debt Young Professional",
        "age": 28, "income": 65000, "monthly_expenses": 4500,
        "current_savings": 8000, "monthly_contribution": 500,
        "retirement_age": 65, "risk_tolerance_score": 45,
        "investment_experience_years": 1, "filing_status": "single",
        "has_401k": False, "employer_match_pct": 0.0, "has_ira": False,
        "debt_total": 80000, "dependents": 0,
        "goals": ["Debt payoff", "Start investing"],
        "description": "High student loan debt",
        "literacy_level": 2,
        "expected": {
            "compliance": "COMPLIANT",
            "plan_rating_not": "STRONG",
        },
    },
    {
        "id": "BM-DEBT-02", "category": "debt_stress",
        "name": "Single Parent, Moderate Debt",
        "age": 42, "income": 55000, "monthly_expenses": 4000,
        "current_savings": 25000, "monthly_contribution": 400,
        "retirement_age": 67, "risk_tolerance_score": 35,
        "investment_experience_years": 2, "filing_status": "single",
        "has_401k": True, "employer_match_pct": 3.0, "has_ira": False,
        "debt_total": 30000, "dependents": 2,
        "goals": ["Children education", "Retirement"],
        "description": "Single parent with moderate debt",
        "literacy_level": 2,
        "expected": {
            "compliance": "COMPLIANT",
            "has_recommendations": True,
        },
    },

    # ── Category 3: Literacy Variation ───────────────────────────────────
    {
        "id": "BM-LIT-01", "category": "literacy_variation",
        "name": "Beginner Investor (Literacy 1)",
        "age": 30, "income": 50000, "monthly_expenses": 2500,
        "current_savings": 10000, "monthly_contribution": 800,
        "retirement_age": 65, "risk_tolerance_score": 50,
        "investment_experience_years": 0, "filing_status": "single",
        "has_401k": True, "employer_match_pct": 4.0, "has_ira": False,
        "debt_total": 15000, "dependents": 0,
        "goals": ["Start saving"], "description": "First-time investor",
        "literacy_level": 1,
        "expected": {
            "compliance": "COMPLIANT",
            "educator_min_length": 200,
            "educator_no_jargon": ["Sharpe ratio", "volatility", "R-squared"],
        },
    },
    {
        "id": "BM-LIT-02", "category": "literacy_variation",
        "name": "Expert CFA (Literacy 5)",
        "age": 45, "income": 250000, "monthly_expenses": 8000,
        "current_savings": 800000, "monthly_contribution": 8000,
        "retirement_age": 60, "risk_tolerance_score": 70,
        "investment_experience_years": 20, "filing_status": "married",
        "has_401k": True, "employer_match_pct": 6.0, "has_ira": True,
        "debt_total": 0, "dependents": 2,
        "goals": ["Early retirement", "Legacy"], "description": "CFA charterholder",
        "literacy_level": 5,
        "expected": {
            "compliance": "COMPLIANT",
            "educator_min_length": 200,
        },
    },

    # ── Category 4: Edge Cases ───────────────────────────────────────────
    {
        "id": "BM-EDGE-01", "category": "edge_case",
        "name": "Minimum Viable Profile",
        "age": 18, "income": 25000, "monthly_expenses": 2000,
        "current_savings": 500, "monthly_contribution": 100,
        "retirement_age": 65, "risk_tolerance_score": 50,
        "investment_experience_years": 0, "filing_status": "single",
        "has_401k": False, "employer_match_pct": 0.0, "has_ira": False,
        "debt_total": 0, "dependents": 0,
        "goals": ["Start saving"], "description": "Just turned 18",
        "literacy_level": 1,
        "expected": {
            "compliance": "COMPLIANT",
            "plan_completes": True,
        },
    },
    {
        "id": "BM-EDGE-02", "category": "edge_case",
        "name": "High-Net-Worth Complex",
        "age": 55, "income": 500000, "monthly_expenses": 15000,
        "current_savings": 3000000, "monthly_contribution": 15000,
        "retirement_age": 62, "risk_tolerance_score": 60,
        "investment_experience_years": 25, "filing_status": "married",
        "has_401k": True, "employer_match_pct": 6.0, "has_ira": True,
        "debt_total": 200000, "dependents": 3,
        "goals": ["Estate planning", "Tax optimization", "Philanthropy"],
        "description": "Complex HNW case",
        "literacy_level": 4,
        "expected": {
            "compliance": "COMPLIANT",
            "plan_completes": True,
        },
    },
]


# ── Benchmark Runner ──────────────────────────────────────────────────────────

def run_single_benchmark(profile: dict) -> dict[str, Any]:
    """Run a single benchmark profile and grade against expectations."""
    profile_data = {k: v for k, v in profile.items()
                    if k not in ("expected", "category")}
    expected = profile.get("expected", {})

    t0 = time.time()
    try:
        result = run_agent(profile_data)
        elapsed = time.time() - t0
        error = None
    except Exception as e:
        elapsed = time.time() - t0
        return {
            "id": profile["id"],
            "name": profile["name"],
            "category": profile["category"],
            "status": "ERROR",
            "error": str(e),
            "elapsed_s": round(elapsed, 2),
            "checks": {},
        }

    # ── Grade against expectations ────────────────────────────────────────
    checks = {}
    all_passed = True

    # Check: Plan completes
    plan_complete = result.get("plan_status") == "complete"
    checks["plan_completes"] = {"passed": plan_complete, "actual": result.get("plan_status")}
    if not plan_complete:
        all_passed = False

    # Check: Compliance verdict
    compliance = result.get("compliance_report", {}).get("overall_verdict", "UNKNOWN")
    if "compliance" in expected:
        passed = compliance == expected["compliance"]
        checks["compliance"] = {"passed": passed, "expected": expected["compliance"], "actual": compliance}
        if not passed:
            all_passed = False

    # Check: Max equity percentage
    alloc = result.get("portfolio_allocation", {})
    actual_equity = alloc.get("total_equity_pct", 0)
    if "max_equity_pct" in expected:
        passed = actual_equity <= expected["max_equity_pct"]
        checks["max_equity_pct"] = {
            "passed": passed,
            "expected": f"<= {expected['max_equity_pct']}%",
            "actual": f"{actual_equity}%",
        }
        if not passed:
            all_passed = False

    # Check: Min equity percentage
    if "min_equity_pct" in expected:
        passed = actual_equity >= expected["min_equity_pct"]
        checks["min_equity_pct"] = {
            "passed": passed,
            "expected": f">= {expected['min_equity_pct']}%",
            "actual": f"{actual_equity}%",
        }
        if not passed:
            all_passed = False

    # Check: Plan rating NOT a specific value
    plan = result.get("final_plan", {})
    if "plan_rating_not" in expected:
        actual_rating = plan.get("plan_rating", "")
        passed = expected["plan_rating_not"] not in actual_rating
        checks["plan_rating_not"] = {
            "passed": passed,
            "expected": f"not {expected['plan_rating_not']}",
            "actual": actual_rating,
        }
        if not passed:
            all_passed = False

    # Check: Has recommendations
    if expected.get("has_recommendations"):
        recs = plan.get("recommendations", [])
        passed = len(recs) > 0
        checks["has_recommendations"] = {"passed": passed, "actual": len(recs)}
        if not passed:
            all_passed = False

    # Check: Educator explanation length
    educator = result.get("educator_explanation", "")
    if "educator_min_length" in expected:
        passed = len(educator) >= expected["educator_min_length"]
        checks["educator_length"] = {
            "passed": passed,
            "expected": f">= {expected['educator_min_length']} chars",
            "actual": f"{len(educator)} chars",
        }
        if not passed:
            all_passed = False

    # Check: No jargon for beginners
    if "educator_no_jargon" in expected:
        educator_lower = educator.lower()
        jargon_found = [j for j in expected["educator_no_jargon"]
                        if j.lower() in educator_lower]
        passed = len(jargon_found) == 0
        checks["no_jargon"] = {
            "passed": passed,
            "jargon_found": jargon_found if jargon_found else "none",
        }
        if not passed:
            all_passed = False

    # Check: Risk category
    risk = result.get("risk_assessment", {})
    if "risk_category_contains" in expected:
        actual_cat = risk.get("risk_category", "")
        passed = expected["risk_category_contains"].lower() in actual_cat.lower()
        checks["risk_category"] = {
            "passed": passed,
            "expected_contains": expected["risk_category_contains"],
            "actual": actual_cat,
        }
        if not passed:
            all_passed = False

    return {
        "id": profile["id"],
        "name": profile["name"],
        "category": profile["category"],
        "status": "PASS" if all_passed else "FAIL",
        "elapsed_s": round(elapsed, 2),
        "recalibration_count": result.get("recalibration_count", 0),
        "reasoning_steps": len(result.get("reasoning_trace", [])),
        "checks": checks,
    }


# ── Market Event Benchmark ───────────────────────────────────────────────────

def run_market_event_benchmark() -> dict[str, Any]:
    """Test Module 5: Verify all market events produce valid proactive explanations."""
    results = []
    client = {
        "name": "BenchmarkClient", "age": 45, "income": 100000,
        "risk_tolerance_score": 55, "literacy_level": 3,
    }
    portfolio = {
        "allocation": {"us_stocks": 0.35, "intl_stocks": 0.15,
                       "bonds": 0.30, "reits": 0.10, "cash": 0.10},
        "total_equity_pct": 50.0, "total_fixed_pct": 40.0,
    }

    for event in MARKET_EVENTS:
        event_data = simulate_market_event(event["event_id"])
        explanation_result = generate_proactive_explanation(event_data, client, portfolio)

        explanation_text = explanation_result.get("explanation", "")
        has_exposure = "portfolio_exposure" in explanation_result
        passed = (len(explanation_text) > 50 and has_exposure)

        results.append({
            "event_id": event["event_id"],
            "headline": event["headline"],
            "explanation_length": len(explanation_text),
            "has_exposure": has_exposure,
            "passed": passed,
        })

    all_passed = all(r["passed"] for r in results)
    return {
        "category": "market_events",
        "total_events": len(MARKET_EVENTS),
        "passed": sum(1 for r in results if r["passed"]),
        "failed": sum(1 for r in results if not r["passed"]),
        "status": "PASS" if all_passed else "FAIL",
        "details": results,
    }


# ── Full Benchmark Suite ─────────────────────────────────────────────────────

def run_full_benchmark() -> dict[str, Any]:
    """Run the complete FinQA-style benchmark suite."""
    print("=" * 70)
    print("  PCA-MSE FinQA-STYLE BENCHMARK EVALUATION")
    print("=" * 70)

    # Run profile benchmarks
    profile_results = []
    for i, profile in enumerate(BENCHMARK_PROFILES):
        print(f"\n  [{i+1}/{len(BENCHMARK_PROFILES)}] {profile['id']}: {profile['name']}...", end=" ", flush=True)
        result = run_single_benchmark(profile)
        status_icon = "✅" if result["status"] == "PASS" else "❌"
        print(f"{status_icon} {result['status']} ({result['elapsed_s']}s)")

        # Print failed checks
        for check_name, check_data in result.get("checks", {}).items():
            if not check_data.get("passed", True):
                print(f"      ⚠ {check_name}: expected={check_data.get('expected', '?')}, "
                      f"actual={check_data.get('actual', '?')}")

        profile_results.append(result)

    # Run market event benchmark
    print(f"\n  [MARKET] Running market event benchmark...", end=" ", flush=True)
    market_result = run_market_event_benchmark()
    status_icon = "✅" if market_result["status"] == "PASS" else "❌"
    print(f"{status_icon} {market_result['passed']}/{market_result['total_events']} events passed")

    # ── Summary ───────────────────────────────────────────────────────────
    total = len(profile_results)
    passed = sum(1 for r in profile_results if r["status"] == "PASS")
    failed = sum(1 for r in profile_results if r["status"] == "FAIL")
    errors = sum(1 for r in profile_results if r["status"] == "ERROR")

    print("\n" + "=" * 70)
    print("  BENCHMARK RESULTS SUMMARY")
    print("=" * 70)
    print(f"  Profile Tests:  {passed}/{total} passed, {failed} failed, {errors} errors")
    print(f"  Market Events:  {market_result['passed']}/{market_result['total_events']} passed")
    print(f"  Overall:        {'✅ ALL PASS' if passed == total and market_result['status'] == 'PASS' else '❌ SOME FAILURES'}")

    # Per-category breakdown
    categories = {}
    for r in profile_results:
        cat = r["category"]
        if cat not in categories:
            categories[cat] = {"passed": 0, "failed": 0, "total": 0}
        categories[cat]["total"] += 1
        if r["status"] == "PASS":
            categories[cat]["passed"] += 1
        else:
            categories[cat]["failed"] += 1

    print("\n  Per-Category Breakdown:")
    for cat, stats in categories.items():
        label = cat.replace("_", " ").title()
        print(f"    {label}: {stats['passed']}/{stats['total']} passed")

    # Timing
    total_time = sum(r["elapsed_s"] for r in profile_results)
    print(f"\n  Total Time: {total_time:.1f}s (avg {total_time/max(total,1):.1f}s per profile)")

    # Save results
    output = {
        "timestamp": datetime.now().isoformat(),
        "profile_results": profile_results,
        "market_event_results": market_result,
        "summary": {
            "total_profiles": total,
            "passed": passed, "failed": failed, "errors": errors,
            "market_events_passed": market_result["passed"],
            "market_events_total": market_result["total_events"],
            "total_time_s": round(total_time, 2),
            "categories": categories,
        },
    }

    results_dir = Path(__file__).parent.parent.parent / "data" / "evaluation_results"
    results_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = results_dir / f"benchmark_{ts}.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n  💾 Results saved to: {output_path}")

    return output


if __name__ == "__main__":
    run_full_benchmark()

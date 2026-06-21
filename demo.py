"""
NSARA-Dx CLI Demo Script
=========================
Runs the full NSARA-Dx pipeline (Neuro-Symbolic Agentic Robo-Advisor
with Dual-Layer Explainability) and displays:
    1. Agent reasoning trace (ReAct-style)
    2. Financial plan summary
    3. SHAP feature attributions
    4. Symbolic Rule Engine compliance report
    5. Layer 1 (The Educator) — personalized natural language
    6. Layer 2 (The Auditor) — structured compliance audit
    7. Market Event Simulation (Module 5)

Usage:
    python demo.py                       # Run all clients
    python demo.py --client CLIENT_001   # Run single client
    python demo.py --quiet               # Summary only
"""

import json
import sys
import os
import argparse

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.agent.graph import run_agent, print_reasoning_trace, print_plan_summary
from src.xai.shap_explainer import compute_risk_shap_values, generate_shap_explanation_text
from src.xai.auditor import format_auditor_summary
from src.monitoring.event_simulator import simulate_market_event, generate_proactive_explanation
from src.config import SYNTHETIC_DATA_DIR


def load_personas() -> list[dict]:
    """Load synthetic client personas from JSON."""
    path = SYNTHETIC_DATA_DIR / "client_personas.json"
    with open(path) as f:
        return json.load(f)


def print_nsara_dx_output(result: dict, verbose: bool = True) -> None:
    """Print the NSARA-Dx dual-layer explainability output."""
    if not verbose:
        return

    # ── Layer 1: The Educator ─────────────────────────────────────────────
    educator = result.get("educator_explanation", "")
    if educator:
        print("\n" + "=" * 80)
        print("  🎓 NSARA-Dx LAYER 1: THE EDUCATOR")
        print("  (Personalized Natural Language Explanation)")
        print("=" * 80)
        print()
        print(educator)

    # ── Compliance Report ─────────────────────────────────────────────────
    compliance = result.get("compliance_report", {})
    if compliance:
        print("\n" + "=" * 80)
        print("  ⚖️  NSARA-Dx SYMBOLIC RULE ENGINE — COMPLIANCE REPORT")
        print("=" * 80)
        verdict = compliance.get("overall_verdict", "UNKNOWN")
        emoji = "✅" if verdict == "COMPLIANT" else "❌"
        print(f"\n  {emoji} Overall Verdict: {verdict}")
        print(f"  Rules Evaluated: {compliance.get('total_rules_evaluated', 0)}")
        print(f"  Passed: {compliance.get('rules_passed', 0)} | "
              f"Failed: {compliance.get('rules_failed', 0)} | "
              f"Warnings: {compliance.get('rules_warned', 0)}")
        print(f"  EU AI Act Article 13: {compliance.get('eu_ai_act_article_13', 'N/A')}")

        if compliance.get("violations"):
            print(f"\n  ❌ VIOLATIONS:")
            for v in compliance["violations"]:
                print(f"     [{v['rule_id']}] {v['description']}")
                print(f"       Remedy: {v['remediation']}")
                print(f"       Ref: {v['regulatory_ref']}")

        if compliance.get("warnings"):
            print(f"\n  ⚠️  WARNINGS:")
            for w in compliance["warnings"]:
                print(f"     [{w['rule_id']}] {w['description']}")
                print(f"       Suggestion: {w['remediation']}")

    # ── Layer 2: The Auditor ──────────────────────────────────────────────
    auditor_log = result.get("auditor_log", [])
    if auditor_log:
        print("\n" + "=" * 80)
        print("  📋 NSARA-Dx LAYER 2: THE AUDITOR")
        print("  (Structured Compliance Audit Trail)")
        print("=" * 80)
        print()
        print(format_auditor_summary(auditor_log))

    # ── Symbolic Trace Summary ────────────────────────────────────────────
    trace = result.get("symbolic_trace", [])
    if trace:
        print("\n" + "-" * 80)
        print("  📝 Symbolic Trace Summary (Rule-by-Rule)")
        print("-" * 80)
        for entry in trace:
            verdict = entry.get("verdict", "?")
            emoji = "✅" if verdict == "PASS" else "❌" if verdict == "FAIL" else "⚠️"
            print(f"  {emoji} [{entry['rule_id']}] {entry['description']} → {verdict}")


def print_market_event_demo(client: dict, portfolio: dict) -> None:
    """Run a market event simulation for demo purposes."""
    print("\n" + "=" * 80)
    print("  🌍 NSARA-Dx MODULE 5: CONTINUOUS MONITORING AGENT")
    print("  (Market Event Simulation)")
    print("=" * 80)

    # Simulate 2 different events
    for event_id in ["EVT-001", "EVT-002"]:
        event = simulate_market_event(event_id)
        result = generate_proactive_explanation(event, client, portfolio)

        print(f"\n{'─' * 70}")
        print(result["explanation"])
        print(f"{'─' * 70}")


def run_single_client(client: dict, verbose: bool = True) -> dict:
    """Run the full NSARA-Dx pipeline for a single client."""
    print(f"\n{'🔹' * 40}")
    print(f"  Processing: {client.get('name', 'Unknown Client')}")
    print(f"  {client.get('description', '')}")
    print(f"  Literacy Level: {client.get('literacy_level', 3)}/5")
    print(f"{'🔹' * 40}")

    # Run agent (now includes NSARA-Dx nodes)
    result = run_agent(client)

    if verbose:
        # Print reasoning trace (includes NSARA-Dx steps)
        print_reasoning_trace(result)

        # Print plan summary
        print_plan_summary(result)

        # Print SHAP explanation
        if result.get("risk_assessment"):
            shap = compute_risk_shap_values(result["risk_assessment"])
            print(generate_shap_explanation_text(shap))
            print()

        # Print NSARA-Dx outputs (Modules 3 & 4)
        print_nsara_dx_output(result, verbose)

        # Print Market Event Demo (Module 5)
        if result.get("portfolio_allocation"):
            print_market_event_demo(client, result["portfolio_allocation"])

    return result


def main():
    parser = argparse.ArgumentParser(
        description="NSARA-Dx Financial Advisor — CLI Demo"
    )
    parser.add_argument(
        "--client",
        type=str,
        default=None,
        help="Client ID to run (e.g., CLIENT_001). Runs all if not specified.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Only show plan summary, skip reasoning trace.",
    )
    args = parser.parse_args()

    personas = load_personas()

    print("\n" + "=" * 80)
    print("  🤖 NSARA-Dx: Neuro-Symbolic Agentic Robo-Advisor")
    print("  with Dual-Layer Explainability")
    print("  ─────────────────────────────────────────────────")
    print("  Explainable AI for Financial Advisory")
    print("  BITS Pilani WILP — M.Tech AI & ML Dissertation")
    print("=" * 80)

    if args.client:
        # Run single client
        client = next(
            (p for p in personas if p["id"] == args.client), None
        )
        if client is None:
            print(f"❌ Client '{args.client}' not found.")
            print(f"   Available: {[p['id'] for p in personas]}")
            sys.exit(1)
        run_single_client(client, verbose=not args.quiet)
    else:
        # Run all clients
        results = []
        for client in personas:
            result = run_single_client(client, verbose=not args.quiet)
            results.append(result)

        # Summary table
        print("\n" + "=" * 80)
        print("  📊 NSARA-Dx SUMMARY: All Client Plans")
        print("=" * 80)
        print(f"  {'Client':<30} {'Risk':<18} {'Success%':>9} {'Compliance':>12} {'Rating':>10}")
        print(f"  {'─' * 82}")
        for r in results:
            plan = r.get("final_plan", {})
            compliance = r.get("compliance_report", {})
            verdict = compliance.get("overall_verdict", "N/A")
            verdict_emoji = "✅" if verdict == "COMPLIANT" else "❌"
            print(
                f"  {plan.get('client_name', 'N/A'):<30} "
                f"{plan.get('risk_profile', {}).get('category', 'N/A'):<18} "
                f"{plan.get('retirement', {}).get('success_probability', 'N/A'):>8}% "
                f"{verdict_emoji} {verdict:>10} "
                f"{plan.get('plan_rating', 'N/A'):>10}"
            )
        print()


if __name__ == "__main__":
    main()

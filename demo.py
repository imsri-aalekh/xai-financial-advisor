"""
CLI Demo Script
===============
Runs the XAI Financial Advisor agent on all synthetic client personas
and displays the complete reasoning trace and financial plan.

Usage:
    python demo.py
    python demo.py --client CLIENT_001
"""

import json
import sys
import os
import argparse

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.agent.graph import run_agent, print_reasoning_trace, print_plan_summary
from src.xai.shap_explainer import compute_risk_shap_values, generate_shap_explanation_text
from src.config import SYNTHETIC_DATA_DIR


def load_personas() -> list[dict]:
    """Load synthetic client personas from JSON."""
    path = SYNTHETIC_DATA_DIR / "client_personas.json"
    with open(path) as f:
        return json.load(f)


def run_single_client(client: dict, verbose: bool = True) -> dict:
    """Run the agent for a single client and display results."""
    print(f"\n{'🔹' * 40}")
    print(f"  Processing: {client.get('name', 'Unknown Client')}")
    print(f"  {client.get('description', '')}")
    print(f"{'🔹' * 40}")

    # Run agent
    result = run_agent(client)

    if verbose:
        # Print reasoning trace
        print_reasoning_trace(result)

        # Print plan summary
        print_plan_summary(result)

        # Print SHAP explanation
        if result.get("risk_assessment"):
            shap = compute_risk_shap_values(result["risk_assessment"])
            print(generate_shap_explanation_text(shap))
            print()

    return result


def main():
    parser = argparse.ArgumentParser(
        description="XAI Financial Advisor — CLI Demo"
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
    print("  🤖 XAI Financial Advisor — Autonomous Agent Demo")
    print("  Explainable AI for Wealth & Retirement Planning")
    print("  ReAct + Multi-Layer Interpretability")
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
        print("  📊 SUMMARY: All Client Plans")
        print("=" * 80)
        print(f"  {'Client':<30} {'Risk':<20} {'Success%':>10} {'Rating':>12}")
        print(f"  {'─' * 72}")
        for r in results:
            plan = r.get("final_plan", {})
            print(
                f"  {plan.get('client_name', 'N/A'):<30} "
                f"{plan.get('risk_profile', {}).get('category', 'N/A'):<20} "
                f"{plan.get('retirement', {}).get('success_probability', 'N/A'):>9}% "
                f"{plan.get('plan_rating', 'N/A'):>12}"
            )
        print()


if __name__ == "__main__":
    main()

"""
Symbolic Rule Engine — Constraint Checker & Decision Logger
============================================================
Core of NSARA-Dx Module 3. Evaluates every portfolio recommendation
against the codified compliance rule base, producing a deterministic,
auditable trace of every rule evaluation.

Unlike post-hoc SHAP/LIME (which approximate a black-box model's
reasoning), this engine IS the reasoning — rules are deterministic
IF-THEN structures that produce the same output for the same input.

This resolves Gap 3 (Post-Hoc Limitations) from the Literature Survey.

References:
    - Rogers (2026) — Built-in vs. bolt-on XAI (Paper 21)
    - Bhattacharya (2026) — Algorithmic accountability (Paper 8)
    - Evite et al. (2026) — The Trilemma (Paper 9)
"""

from typing import Any
from datetime import datetime, timezone

from src.symbolic.compliance_rules import get_all_rules


class SymbolicRuleEngine:
    """
    Deterministic rule-based constraint checker for portfolio recommendations.

    Evaluates all compliance rules against a client profile and proposed
    portfolio, producing an immutable trace of every rule evaluation.
    """

    def __init__(self):
        self.rules = get_all_rules()

    def evaluate_portfolio(
        self,
        client: dict[str, Any],
        portfolio: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Run all compliance rules against the portfolio recommendation.

        Args:
            client: Client profile data.
            portfolio: Portfolio allocation data (from asset_allocator).

        Returns:
            Dictionary with:
                - symbolic_trace: List of individual rule evaluation results
                - compliance_report: Overall compliance verdict
                - violations: List of failed rules
                - warnings: List of soft-constraint warnings
        """
        timestamp = datetime.now(timezone.utc).isoformat()
        symbolic_trace = []
        violations = []
        warnings = []

        for rule in self.rules:
            result = rule.evaluate(client, portfolio)
            result["timestamp"] = timestamp
            result["client_id"] = client.get("id", "UNKNOWN")

            # Add input context for auditability
            result["inputs"] = {
                "client_age": client.get("age"),
                "risk_tolerance_score": client.get("risk_tolerance_score"),
                "retirement_age": client.get("retirement_age"),
                "years_to_retirement": (
                    client.get("retirement_age", 65) - client.get("age", 0)
                ),
                "total_equity_pct": portfolio.get("total_equity_pct"),
                "debt_to_income": round(
                    client.get("debt_total", 0) / max(client.get("income", 1), 1), 3
                ),
            }

            symbolic_trace.append(result)

            if result["verdict"] == "FAIL":
                violations.append(result)
            elif result["verdict"] == "WARNING":
                warnings.append(result)

        # Overall compliance verdict
        all_passed = len(violations) == 0
        compliance_report = {
            "timestamp": timestamp,
            "client_id": client.get("id", "UNKNOWN"),
            "overall_verdict": "COMPLIANT" if all_passed else "NON-COMPLIANT",
            "total_rules_evaluated": len(self.rules),
            "rules_passed": len(symbolic_trace) - len(violations) - len(warnings),
            "rules_failed": len(violations),
            "rules_warned": len(warnings),
            "violations": [
                {
                    "rule_id": v["rule_id"],
                    "description": v["description"],
                    "remediation": v["remediation"],
                    "regulatory_ref": v["regulatory_ref"],
                }
                for v in violations
            ],
            "warnings": [
                {
                    "rule_id": w["rule_id"],
                    "description": w["description"],
                    "remediation": w["remediation"],
                }
                for w in warnings
            ],
            "eu_ai_act_article_13": "SATISFIED" if all_passed else "REQUIRES_REMEDIATION",
        }

        return {
            "symbolic_trace": symbolic_trace,
            "compliance_report": compliance_report,
            "violations": violations,
            "warnings": warnings,
            "is_compliant": all_passed,
        }

    def generate_remediation_plan(
        self, violations: list[dict[str, Any]]
    ) -> list[str]:
        """
        Generate a list of remediation steps for any rule violations.

        Args:
            violations: List of failed rule results.

        Returns:
            List of human-readable remediation steps.
        """
        if not violations:
            return ["All compliance rules satisfied. No remediation needed."]

        steps = []
        for v in violations:
            steps.append(
                f"[{v['rule_id']}] {v['remediation']} "
                f"(Ref: {v['regulatory_ref']})"
            )
        return steps

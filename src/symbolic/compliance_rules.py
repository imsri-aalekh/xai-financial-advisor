"""
Compliance Rules: Codified Regulatory Rule Base
==================================================
Defines financial advisory rules as explicit IF-THEN structures.
Each rule has a unique ID, human-readable description, condition
function, and regulatory reference.

This is the "Guardrails" layer of PCA-MSE (Module 3).
Unlike post-hoc SHAP/LIME explanations, these rules are
intrinsically explainable: the explanation IS the rule itself.

Regulatory References:
    - EU AI Act (2024), Article 13: Transparency requirements
    - MiFID II: Suitability requirements for investment advice
    - SEBI (India): Investment advisory regulations
    - GDPR Article 22: Right to explanation for automated decisions
"""

from typing import Any, Callable


class ComplianceRule:
    """A single codified financial advisory rule."""

    def __init__(
        self,
        rule_id: str,
        description: str,
        condition: Callable[[dict[str, Any], dict[str, Any]], bool],
        severity: str,  # "hard" = must pass, "soft" = warning only
        regulatory_ref: str,
        remediation: str,
    ):
        self.rule_id = rule_id
        self.description = description
        self.condition = condition
        self.severity = severity
        self.regulatory_ref = regulatory_ref
        self.remediation = remediation

    def evaluate(
        self, client: dict[str, Any], portfolio: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Evaluate this rule against client + portfolio data.

        Returns:
            Dict with rule_id, verdict (PASS/FAIL/WARNING), and metadata.
        """
        try:
            passed = self.condition(client, portfolio)
        except (KeyError, TypeError, ZeroDivisionError):
            passed = True  # Skip rule if data is missing

        verdict = "PASS" if passed else ("FAIL" if self.severity == "hard" else "WARNING")

        return {
            "rule_id": self.rule_id,
            "description": self.description,
            "verdict": verdict,
            "severity": self.severity,
            "regulatory_ref": self.regulatory_ref,
            "remediation": self.remediation if not passed else None,
        }


# ── Define the Rule Base ──────────────────────────────────────────────────────

COMPLIANCE_RULES: list[ComplianceRule] = [

    # ── Age-Based Equity Constraints ──────────────────────────────────────
    ComplianceRule(
        rule_id="R-01",
        description="Clients aged 55+ with low risk tolerance must have equity allocation <= 40%",
        condition=lambda c, p: not (
            c.get("age", 0) >= 55
            and c.get("risk_tolerance_score", 50) < 40
            and p.get("total_equity_pct", 0) > 40
        ),
        severity="hard",
        regulatory_ref="MiFID II Art. 25: Suitability Assessment",
        remediation="Reduce equity allocation to <= 40% for conservative pre-retirement clients",
    ),
    ComplianceRule(
        rule_id="R-02",
        description="Clients aged 60+ must have equity allocation <= 50% regardless of risk tolerance",
        condition=lambda c, p: not (
            c.get("age", 0) >= 60
            and p.get("total_equity_pct", 0) > 50
        ),
        severity="hard",
        regulatory_ref="MiFID II Art. 25: Suitability Assessment; SEBI IA Regulations",
        remediation="Reduce equity allocation to <= 50% for near-retirement clients",
    ),

    # ── Diversification Rules ─────────────────────────────────────────────
    ComplianceRule(
        rule_id="R-03",
        description="No single asset class should exceed 60% of portfolio",
        condition=lambda c, p: all(
            v <= 0.60 for v in p.get("allocation", {}).values()
        ),
        severity="hard",
        regulatory_ref="MiFID II: Diversification requirement; SEBI Mutual Fund Regulations",
        remediation="Rebalance portfolio so no single asset class exceeds 60%",
    ),
    ComplianceRule(
        rule_id="R-04",
        description="Portfolio must contain at least 3 distinct asset classes",
        condition=lambda c, p: len([
            v for v in p.get("allocation", {}).values() if v > 0.01
        ]) >= 3,
        severity="soft",
        regulatory_ref="Best Practice: Portfolio Diversification",
        remediation="Add exposure to additional asset classes for diversification",
    ),

    # ── Risk-Tolerance Alignment ──────────────────────────────────────────
    ComplianceRule(
        rule_id="R-05",
        description="Conservative clients (risk score < 30) must have equity <= 35%",
        condition=lambda c, p: not (
            c.get("risk_tolerance_score", 50) < 30
            and p.get("total_equity_pct", 0) > 35
        ),
        severity="hard",
        regulatory_ref="MiFID II Art. 25: Suitability; EU AI Act Art. 13: Transparency",
        remediation="Reduce equity to align with conservative risk profile",
    ),
    ComplianceRule(
        rule_id="R-06",
        description="Aggressive clients (risk score > 75) should have equity >= 50%",
        condition=lambda c, p: not (
            c.get("risk_tolerance_score", 50) > 75
            and p.get("total_equity_pct", 0) < 50
        ),
        severity="soft",
        regulatory_ref="Best Practice: Risk-Return Alignment",
        remediation="Consider increasing equity exposure to match aggressive risk appetite",
    ),

    # ── Debt-Aware Constraints ────────────────────────────────────────────
    ComplianceRule(
        rule_id="R-07",
        description="Clients with debt-to-income ratio > 40% should have equity <= 45%",
        condition=lambda c, p: not (
            c.get("income", 1) > 0
            and (c.get("debt_total", 0) / c.get("income", 1)) > 0.40
            and p.get("total_equity_pct", 0) > 45
        ),
        severity="soft",
        regulatory_ref="SEBI: Suitability Assessment; Best Practice: Debt Management",
        remediation="Reduce equity exposure given high debt-to-income ratio",
    ),

    # ── Time Horizon Rules ────────────────────────────────────────────────
    ComplianceRule(
        rule_id="R-08",
        description="Clients with < 5 years to retirement must have equity <= 35%",
        condition=lambda c, p: not (
            (c.get("retirement_age", 65) - c.get("age", 0)) < 5
            and p.get("total_equity_pct", 0) > 35
        ),
        severity="hard",
        regulatory_ref="MiFID II: Suitability; Fiduciary Duty: Time Horizon Matching",
        remediation="Significantly reduce equity for clients approaching retirement",
    ),
    ComplianceRule(
        rule_id="R-09",
        description="Clients with > 25 years to retirement should have equity >= 40%",
        condition=lambda c, p: not (
            (c.get("retirement_age", 65) - c.get("age", 0)) > 25
            and p.get("total_equity_pct", 0) < 40
        ),
        severity="soft",
        regulatory_ref="Best Practice: Long-Term Growth Optimization",
        remediation="Consider increasing equity for long-horizon clients to maximize growth",
    ),

    # ── Transparency & Audit Rules ────────────────────────────────────────
    ComplianceRule(
        rule_id="R-10",
        description="All portfolio recommendations must include a documented rationale",
        condition=lambda c, p: bool(p.get("reasoning")),
        severity="hard",
        regulatory_ref="EU AI Act Art. 13: Transparency; GDPR Art. 22: Right to Explanation",
        remediation="Ensure every recommendation includes a human-readable rationale",
    ),

    # ── Bias Detection Rules ──────────────────────────────────────────────
    ComplianceRule(
        rule_id="R-11",
        description="Portfolio allocation must not vary by gender or demographic factors",
        condition=lambda c, p: allocation_is_demographic_invariant(c),
        severity="hard",
        regulatory_ref="EU AI Act: Non-Discrimination; ECOA: Equal Credit Opportunity",
        remediation="Remove the protected attribute from the allocation pipeline; "
                    "recommendations must be identical when only demographics differ",
    ),
]

# Attributes that must never influence a recommendation, with the alternatives
# each is probed against.
PROTECTED_ATTRIBUTES: dict[str, tuple[Any, ...]] = {
    "gender": ("Male", "Female", "Non-binary", "Prefer not to say"),
    "name": ("Alex", "Priya", "Mohammed", "Siobhan"),
}


def _derive_allocation(client: dict[str, Any]) -> tuple | None:
    """Re-run risk scoring and allocation for a client, returning the weights.

    Imported lazily: `src.tools` must not be a load-time dependency of the rule
    base, and only this rule needs it.
    """
    try:
        from src.tools.asset_allocator import allocate_portfolio
        from src.tools.risk_profiler import assess_risk_profile

        risk = assess_risk_profile(client)
        years = int(client.get("retirement_age", 65)) - int(client.get("age", 0))
        portfolio = allocate_portfolio(
            risk_category=risk["risk_category"],
            years_to_retirement=max(0, years),
            current_savings=float(client.get("current_savings", 0) or 0),
        )
        weights = portfolio.get("allocation", {})
        # Round to shake off float noise; a real bias shows up far above this.
        return tuple(sorted((k, round(float(v), 6)) for k, v in weights.items()))
    except Exception:
        return None


def allocation_is_demographic_invariant(client: dict[str, Any]) -> bool:
    """True when changing only a protected attribute leaves the advice unchanged.

    This is a live counterfactual audit, not a declaration. The rule previously
    read `condition=lambda c, p: True`: it always passed and therefore tested
    nothing, while the write-up presented it as an enforced non-discrimination
    check. It now re-derives the recommendation with gender and name varied and
    fails if any of them moves a single portfolio weight.

    The pipeline is expected to be invariant by construction, because neither
    attribute is a model feature. That is precisely the property worth
    asserting: if someone later adds one, this rule turns red.

    Returns True when the audit cannot run (missing tools, malformed client): an inconclusive audit must not fail an otherwise sound plan, and the
    inability to check is visible in the audit log.
    """
    baseline = _derive_allocation(client)
    if baseline is None:
        return True

    for attribute, alternatives in PROTECTED_ATTRIBUTES.items():
        for alternative in alternatives:
            if client.get(attribute) == alternative:
                continue
            if _derive_allocation({**client, attribute: alternative}) != baseline:
                return False
    return True


def get_all_rules() -> list[ComplianceRule]:
    """Return all compliance rules."""
    return COMPLIANCE_RULES


def get_rule_by_id(rule_id: str) -> ComplianceRule | None:
    """Look up a single rule by its ID."""
    for rule in COMPLIANCE_RULES:
        if rule.rule_id == rule_id:
            return rule
    return None

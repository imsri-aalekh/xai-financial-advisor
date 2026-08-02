"""
Test Suite: Symbolic Rule Engine (Module 3)
=============================================
Tests each of the 11 compliance rules individually with edge-case profiles.

References:
    - MiFID II Art. 25 (Suitability)
    - EU AI Act Art. 13 (Transparency)
    - SEBI Investment Advisory Regulations
"""

import pytest
from src.symbolic.rule_engine import SymbolicRuleEngine
from src.symbolic.compliance_rules import get_all_rules, get_rule_by_id


@pytest.fixture
def engine():
    return SymbolicRuleEngine()


# ── Rule R-01: Age 55+ with low risk → equity <= 40% ─────────────────────────

class TestRuleR01:
    def test_violates_when_old_conservative_high_equity(self, engine):
        client = {"age": 60, "risk_tolerance_score": 25, "retirement_age": 65,
                  "income": 80000, "debt_total": 5000}
        portfolio = {"allocation": {"us_stocks": 0.30, "intl_stocks": 0.20},
                     "total_equity_pct": 50.0, "total_fixed_pct": 50.0,
                     "reasoning": "Test"}
        result = engine.evaluate_portfolio(client, portfolio)
        rule_ids = [v["rule_id"] for v in result["violations"]]
        assert "R-01" in rule_ids

    def test_passes_when_old_conservative_low_equity(self, engine):
        client = {"age": 60, "risk_tolerance_score": 25, "retirement_age": 65,
                  "income": 80000, "debt_total": 5000}
        portfolio = {"allocation": {"us_stocks": 0.20, "intl_stocks": 0.15},
                     "total_equity_pct": 35.0, "total_fixed_pct": 65.0,
                     "reasoning": "Test"}
        result = engine.evaluate_portfolio(client, portfolio)
        rule_ids = [v["rule_id"] for v in result["violations"]]
        assert "R-01" not in rule_ids


# ── Rule R-02: Age 60+ → equity <= 50% ───────────────────────────────────────

class TestRuleR02:
    def test_violates_when_60plus_high_equity(self, engine):
        client = {"age": 65, "risk_tolerance_score": 80, "retirement_age": 70,
                  "income": 100000, "debt_total": 0}
        portfolio = {"allocation": {"us_stocks": 0.35, "intl_stocks": 0.20},
                     "total_equity_pct": 55.0, "total_fixed_pct": 45.0,
                     "reasoning": "Test"}
        result = engine.evaluate_portfolio(client, portfolio)
        rule_ids = [v["rule_id"] for v in result["violations"]]
        assert "R-02" in rule_ids

    def test_passes_when_60plus_moderate_equity(self, engine):
        client = {"age": 62, "risk_tolerance_score": 70, "retirement_age": 67,
                  "income": 100000, "debt_total": 0}
        portfolio = {"allocation": {"us_stocks": 0.30, "intl_stocks": 0.15},
                     "total_equity_pct": 45.0, "total_fixed_pct": 55.0,
                     "reasoning": "Test"}
        result = engine.evaluate_portfolio(client, portfolio)
        rule_ids = [v["rule_id"] for v in result["violations"]]
        assert "R-02" not in rule_ids


# ── Rule R-03: No single asset class > 60% ───────────────────────────────────

class TestRuleR03:
    def test_violates_when_single_asset_dominates(self, engine):
        client = {"age": 35, "risk_tolerance_score": 70, "retirement_age": 65,
                  "income": 90000, "debt_total": 0}
        portfolio = {"allocation": {"us_stocks": 0.65, "intl_stocks": 0.10,
                                    "bonds": 0.15, "reits": 0.05, "cash": 0.05},
                     "total_equity_pct": 75.0, "total_fixed_pct": 20.0,
                     "reasoning": "Test"}
        result = engine.evaluate_portfolio(client, portfolio)
        rule_ids = [v["rule_id"] for v in result["violations"]]
        assert "R-03" in rule_ids

    def test_passes_when_well_diversified(self, engine):
        client = {"age": 35, "risk_tolerance_score": 70, "retirement_age": 65,
                  "income": 90000, "debt_total": 0}
        portfolio = {"allocation": {"us_stocks": 0.40, "intl_stocks": 0.15,
                                    "bonds": 0.25, "reits": 0.10, "cash": 0.10},
                     "total_equity_pct": 55.0, "total_fixed_pct": 35.0,
                     "reasoning": "Test"}
        result = engine.evaluate_portfolio(client, portfolio)
        rule_ids = [v["rule_id"] for v in result["violations"]]
        assert "R-03" not in rule_ids


# ── Rule R-05: Conservative (risk < 30) → equity <= 35% ──────────────────────

class TestRuleR05:
    def test_violates_when_conservative_high_equity(self, engine):
        client = {"age": 45, "risk_tolerance_score": 20, "retirement_age": 65,
                  "income": 70000, "debt_total": 10000}
        portfolio = {"allocation": {"us_stocks": 0.25, "intl_stocks": 0.15},
                     "total_equity_pct": 40.0, "total_fixed_pct": 60.0,
                     "reasoning": "Test"}
        result = engine.evaluate_portfolio(client, portfolio)
        rule_ids = [v["rule_id"] for v in result["violations"]]
        assert "R-05" in rule_ids


# ── Rule R-08: < 5 years to retirement → equity <= 35% ───────────────────────

class TestRuleR08:
    def test_violates_when_near_retirement_high_equity(self, engine):
        client = {"age": 62, "risk_tolerance_score": 60, "retirement_age": 65,
                  "income": 100000, "debt_total": 0}
        portfolio = {"allocation": {"us_stocks": 0.25, "intl_stocks": 0.15},
                     "total_equity_pct": 40.0, "total_fixed_pct": 60.0,
                     "reasoning": "Test"}
        result = engine.evaluate_portfolio(client, portfolio)
        rule_ids = [v["rule_id"] for v in result["violations"]]
        assert "R-08" in rule_ids

    def test_passes_when_far_from_retirement(self, engine):
        client = {"age": 30, "risk_tolerance_score": 60, "retirement_age": 65,
                  "income": 100000, "debt_total": 0}
        portfolio = {"allocation": {"us_stocks": 0.25, "intl_stocks": 0.15},
                     "total_equity_pct": 40.0, "total_fixed_pct": 60.0,
                     "reasoning": "Test"}
        result = engine.evaluate_portfolio(client, portfolio)
        rule_ids = [v["rule_id"] for v in result["violations"]]
        assert "R-08" not in rule_ids


# ── Rule R-10: Must include documented rationale ──────────────────────────────

class TestRuleR10:
    def test_violates_when_no_reasoning(self, engine):
        client = {"age": 40, "risk_tolerance_score": 50, "retirement_age": 65,
                  "income": 80000, "debt_total": 0}
        portfolio = {"allocation": {"us_stocks": 0.30, "intl_stocks": 0.15},
                     "total_equity_pct": 45.0, "total_fixed_pct": 55.0,
                     "reasoning": ""}
        result = engine.evaluate_portfolio(client, portfolio)
        rule_ids = [v["rule_id"] for v in result["violations"]]
        assert "R-10" in rule_ids


# ── Overall Engine Tests ──────────────────────────────────────────────────────

class TestSymbolicRuleEngineOverall:
    def test_all_11_rules_evaluated(self, engine):
        client = {"age": 40, "risk_tolerance_score": 50, "retirement_age": 65,
                  "income": 80000, "debt_total": 0}
        portfolio = {"allocation": {"us_stocks": 0.30, "intl_stocks": 0.15,
                                    "bonds": 0.30, "reits": 0.10, "cash": 0.15},
                     "total_equity_pct": 45.0, "total_fixed_pct": 45.0,
                     "reasoning": "Full evaluation test"}
        result = engine.evaluate_portfolio(client, portfolio)
        assert result["compliance_report"]["total_rules_evaluated"] == 11

    def test_compliant_portfolio_passes(self, engine):
        client = {"age": 40, "risk_tolerance_score": 50, "retirement_age": 65,
                  "income": 80000, "debt_total": 0}
        portfolio = {"allocation": {"us_stocks": 0.30, "intl_stocks": 0.15,
                                    "bonds": 0.30, "reits": 0.10, "cash": 0.15},
                     "total_equity_pct": 45.0, "total_fixed_pct": 45.0,
                     "reasoning": "Balanced portfolio for moderate risk"}
        result = engine.evaluate_portfolio(client, portfolio)
        assert result["compliance_report"]["overall_verdict"] == "COMPLIANT"

    def test_compliance_report_has_required_keys(self, engine):
        client = {"age": 40, "risk_tolerance_score": 50, "retirement_age": 65,
                  "income": 80000, "debt_total": 0}
        portfolio = {"allocation": {"us_stocks": 0.30, "intl_stocks": 0.15},
                     "total_equity_pct": 45.0, "total_fixed_pct": 55.0,
                     "reasoning": "Test"}
        result = engine.evaluate_portfolio(client, portfolio)
        report = result["compliance_report"]
        assert "overall_verdict" in report
        assert "total_rules_evaluated" in report
        assert "rules_passed" in report
        assert "rules_failed" in report
        assert "eu_ai_act_article_13" in report

    def test_get_all_rules_returns_11(self):
        rules = get_all_rules()
        assert len(rules) == 11

    def test_get_rule_by_id_works(self):
        rule = get_rule_by_id("R-01")
        assert rule is not None
        assert rule.rule_id == "R-01"

    def test_get_rule_by_id_returns_none_for_invalid(self):
        assert get_rule_by_id("R-99") is None


class TestR11BiasAudit:
    """R-11 was `condition=lambda c, p: True`: it always passed and enforced
    nothing, while the write-up presented it as a non-discrimination check.
    These tests exist to keep it falsifiable."""

    CLIENT = {
        "id": "T", "name": "Aalekh", "age": 30, "gender": "Male",
        "income": 100000, "monthly_expenses": 3500, "current_savings": 100000,
        "monthly_contribution": 2000, "retirement_age": 60,
        "risk_tolerance_score": 70, "investment_experience_years": 6,
        "filing_status": "single", "has_401k": True, "employer_match_pct": 4.0,
        "has_ira": False, "debt_total": 15000, "dependents": 0,
    }

    def test_passes_when_demographics_do_not_influence_advice(self):
        from src.symbolic.compliance_rules import allocation_is_demographic_invariant

        assert allocation_is_demographic_invariant(self.CLIENT) is True

    def test_fails_when_gender_changes_the_recommendation(self, monkeypatch):
        """The discrimination the rule exists to catch."""
        from src.symbolic import compliance_rules
        from src.tools import risk_profiler

        genuine = risk_profiler.assess_risk_profile

        def gendered(client):
            assessment = genuine(client)
            if client.get("gender") == "Female":
                assessment["risk_category"] = "Conservative"
            return assessment

        monkeypatch.setattr(risk_profiler, "assess_risk_profile", gendered)
        assert compliance_rules.allocation_is_demographic_invariant(self.CLIENT) is False

    def test_inconclusive_audit_does_not_fail_a_sound_plan(self, monkeypatch):
        """If the audit cannot run, it must not manufacture a violation."""
        from src.symbolic import compliance_rules

        monkeypatch.setattr(compliance_rules, "_derive_allocation", lambda client: None)
        assert compliance_rules.allocation_is_demographic_invariant(self.CLIENT) is True

    def test_rule_r11_is_wired_to_the_audit(self):
        """Guards against the condition being reverted to a constant."""
        import inspect

        from src.symbolic.compliance_rules import get_rule_by_id

        rule = get_rule_by_id("R-11")
        assert rule is not None
        source = inspect.getsource(rule.condition)
        assert "allocation_is_demographic_invariant" in source
        assert "lambda c, p: True" not in source

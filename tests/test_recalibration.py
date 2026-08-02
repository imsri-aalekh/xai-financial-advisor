"""
Test Suite: Reject & Recalibrate Loop
========================================
Verifies the PCA-MSE feedback loop:
    1. Recalibration corrections resolve violations
    2. Max recalibration safety valve works
    3. Full agent pipeline handles recalibration gracefully
    4. Recalibration history is properly tracked

References:
    - PCA-MSE Architecture (Srivastava, 2026)
    - Rogers (2026): Built-in vs. bolt-on XAI
"""

import pytest
from src.agent.nodes import _apply_recalibration_corrections
from src.symbolic.rule_engine import SymbolicRuleEngine
from src.agent.graph import run_agent


@pytest.fixture
def engine():
    return SymbolicRuleEngine()


# ── Recalibration Corrections ─────────────────────────────────────────────────

class TestRecalibrationCorrections:
    def test_resolves_r01_equity_cap(self, engine):
        """R-01: Age 55+ with low risk → equity must be <= 40%."""
        client = {"age": 60, "risk_tolerance_score": 20, "retirement_age": 65,
                  "income": 80000, "debt_total": 5000}
        bad_alloc = {"us_stocks": 0.35, "intl_stocks": 0.20,
                     "bonds": 0.25, "reits": 0.10, "cash": 0.10}
        violations = [{"rule_id": "R-01", "description": "test"}]

        corrected = _apply_recalibration_corrections(bad_alloc, violations, client)
        total_eq = corrected["us_stocks"] + corrected["intl_stocks"]
        assert total_eq <= 0.40, f"Equity {total_eq:.2%} should be <= 40%"

    def test_resolves_r03_concentration(self, engine):
        """R-03: No single asset class > 60%."""
        client = {"age": 35, "risk_tolerance_score": 70, "retirement_age": 65}
        bad_alloc = {"us_stocks": 0.65, "intl_stocks": 0.10,
                     "bonds": 0.15, "reits": 0.05, "cash": 0.05}
        violations = [{"rule_id": "R-03", "description": "test"}]

        corrected = _apply_recalibration_corrections(bad_alloc, violations, client)
        for asset, weight in corrected.items():
            assert weight <= 0.60, f"{asset} at {weight:.2%} exceeds 60%"

    def test_resolves_r08_retirement_equity(self, engine):
        """R-08: < 5 years to retirement → equity <= 35%."""
        client = {"age": 62, "risk_tolerance_score": 50, "retirement_age": 65}
        bad_alloc = {"us_stocks": 0.30, "intl_stocks": 0.15,
                     "bonds": 0.30, "reits": 0.10, "cash": 0.15}
        violations = [{"rule_id": "R-08", "description": "test"}]

        corrected = _apply_recalibration_corrections(bad_alloc, violations, client)
        total_eq = corrected["us_stocks"] + corrected["intl_stocks"]
        assert total_eq <= 0.35, f"Equity {total_eq:.2%} should be <= 35%"

    def test_weights_sum_to_one(self):
        """After any correction, weights must still sum to 1.0."""
        client = {"age": 60, "risk_tolerance_score": 20, "retirement_age": 65}
        bad_alloc = {"us_stocks": 0.35, "intl_stocks": 0.20,
                     "bonds": 0.25, "reits": 0.10, "cash": 0.10}
        violations = [{"rule_id": "R-01"}, {"rule_id": "R-08"}]

        corrected = _apply_recalibration_corrections(bad_alloc, violations, client)
        total = sum(corrected.values())
        assert abs(total - 1.0) < 0.01, f"Weights sum to {total}, expected 1.0"

    def test_no_negative_weights(self):
        """Corrected weights must never go negative."""
        client = {"age": 62, "risk_tolerance_score": 15, "retirement_age": 65}
        bad_alloc = {"us_stocks": 0.40, "intl_stocks": 0.25,
                     "bonds": 0.20, "reits": 0.10, "cash": 0.05}
        violations = [{"rule_id": "R-01"}, {"rule_id": "R-05"}, {"rule_id": "R-08"}]

        corrected = _apply_recalibration_corrections(bad_alloc, violations, client)
        for asset, weight in corrected.items():
            assert weight >= 0, f"{asset} has negative weight: {weight}"

    def test_multi_violation_resolution(self, engine):
        """Multiple violations resolved in a single recalibration pass."""
        client = {"age": 62, "risk_tolerance_score": 20, "retirement_age": 65,
                  "income": 90000, "debt_total": 5000}
        bad_alloc = {"us_stocks": 0.35, "intl_stocks": 0.20,
                     "bonds": 0.25, "reits": 0.10, "cash": 0.10}
        bad_portfolio = {
            "allocation": bad_alloc,
            "total_equity_pct": 55.0, "total_fixed_pct": 35.0,
            "reasoning": "Non-compliant test",
        }

        # Get violations
        result1 = engine.evaluate_portfolio(client, bad_portfolio)
        assert len(result1["violations"]) > 0

        # Apply corrections
        corrected = _apply_recalibration_corrections(
            bad_alloc, result1["violations"], client
        )
        total_eq = corrected["us_stocks"] + corrected["intl_stocks"]
        corrected_portfolio = {
            "allocation": corrected,
            "total_equity_pct": round(total_eq * 100, 1),
            "total_fixed_pct": round((corrected["bonds"] + corrected["cash"]) * 100, 1),
            "reasoning": "Recalibrated portfolio",
        }

        # Re-validate
        result2 = engine.evaluate_portfolio(client, corrected_portfolio)
        assert len(result2["violations"]) == 0, (
            f"Still has violations after recalibration: "
            f"{[v['rule_id'] for v in result2['violations']]}"
        )


# ── Full Agent Pipeline with Recalibration ────────────────────────────────────

class TestAgentRecalibration:
    def test_normal_profile_no_recalibration(self):
        """A standard moderate-risk profile should not trigger recalibration."""
        result = run_agent({
            "id": "RECAL-01", "name": "Normal User", "age": 40,
            "income": 100000, "monthly_expenses": 4000,
            "current_savings": 200000, "monthly_contribution": 2000,
            "retirement_age": 65, "risk_tolerance_score": 55,
            "investment_experience_years": 8, "filing_status": "single",
            "has_401k": True, "employer_match_pct": 5.0, "has_ira": True,
            "debt_total": 20000, "dependents": 1,
            "goals": ["Retirement"], "description": "Normal",
            "literacy_level": 3,
        })
        assert result.get("recalibration_count", 0) == 0
        assert result.get("compliance_report", {}).get("overall_verdict") == "COMPLIANT"

    def test_recalibration_history_is_list(self):
        """Recalibration history should always be a list."""
        result = run_agent({
            "id": "RECAL-02", "name": "HistoryTest", "age": 35,
            "income": 80000, "monthly_expenses": 3000,
            "current_savings": 100000, "monthly_contribution": 1500,
            "retirement_age": 65, "risk_tolerance_score": 60,
            "investment_experience_years": 5, "filing_status": "single",
            "has_401k": True, "employer_match_pct": 3.0, "has_ira": False,
            "debt_total": 10000, "dependents": 0,
            "goals": ["Growth"], "description": "History test",
            "literacy_level": 2,
        })
        assert isinstance(result.get("recalibration_history", []), list)

    def test_agent_completes_despite_edge_case(self):
        """Even with an extreme edge case, the agent should complete."""
        result = run_agent({
            "id": "EDGE-001", "name": "EdgeCase", "age": 63,
            "income": 40000, "monthly_expenses": 3500,
            "current_savings": 50000, "monthly_contribution": 500,
            "retirement_age": 65, "risk_tolerance_score": 15,
            "investment_experience_years": 1, "filing_status": "single",
            "has_401k": False, "employer_match_pct": 0.0, "has_ira": False,
            "debt_total": 30000, "dependents": 2,
            "goals": ["Safe retirement"], "description": "Edge case",
            "literacy_level": 1,
        })
        assert result.get("plan_status") == "complete"
        assert result.get("final_plan") is not None
        assert len(result.get("reasoning_trace", [])) >= 8


class TestCorrectionDirection:
    """R-02 is a ceiling and R-06 is a floor. The handlers were crossed: the
    R-02 branch raised equity under a comment describing R-06, so its guard was
    false exactly when R-02 had failed and an over-invested 60+ client was
    never corrected. R-06 had no handler at all."""

    CLIENT = {"age": 62, "risk_tolerance_score": 80, "retirement_age": 65,
              "income": 100000, "debt_total": 0}

    @staticmethod
    def _equity(allocation):
        return allocation["us_stocks"] + allocation["intl_stocks"]

    def test_r02_lowers_equity_below_the_cap(self):
        from src.agent.nodes import _apply_recalibration_corrections

        over = {"us_stocks": 0.45, "intl_stocks": 0.25, "bonds": 0.20,
                "reits": 0.05, "cash": 0.05}
        corrected = _apply_recalibration_corrections(over, [{"rule_id": "R-02"}], self.CLIENT)
        assert self._equity(corrected) <= 0.50, "R-02 is a ceiling, not a floor"
        assert self._equity(corrected) < self._equity(over), "equity must come down"
        assert abs(sum(corrected.values()) - 1.0) < 1e-6

    def test_r06_raises_equity_above_the_floor(self):
        from src.agent.nodes import _apply_recalibration_corrections

        under = {"us_stocks": 0.20, "intl_stocks": 0.15, "bonds": 0.45,
                 "reits": 0.10, "cash": 0.10}
        corrected = _apply_recalibration_corrections(under, [{"rule_id": "R-06"}], self.CLIENT)
        assert self._equity(corrected) >= 0.50, "R-06 is a floor"
        assert abs(sum(corrected.values()) - 1.0) < 1e-6

    def test_an_r02_breach_is_actually_resolved(self):
        """End to end: the corrected portfolio must pass the rule it violated."""
        from src.agent.nodes import _apply_recalibration_corrections
        from src.symbolic.compliance_rules import get_rule_by_id

        rule = get_rule_by_id("R-02")
        over = {"us_stocks": 0.45, "intl_stocks": 0.25, "bonds": 0.20,
                "reits": 0.05, "cash": 0.05}
        assert not rule.condition(self.CLIENT, {"total_equity_pct": self._equity(over) * 100})

        corrected = _apply_recalibration_corrections(over, [{"rule_id": "R-02"}], self.CLIENT)
        assert rule.condition(self.CLIENT, {"total_equity_pct": self._equity(corrected) * 100}), (
            "recalibration ran but the portfolio still breaches R-02"
        )

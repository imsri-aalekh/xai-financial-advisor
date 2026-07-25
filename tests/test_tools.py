"""
Unit Tests for XAI Financial Advisor
=====================================
Tests core financial tools, agent pipeline, and XAI modules.

Run with:
    python -m pytest tests/test_tools.py -v
"""

import json
import sys
import os
import pytest

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.tools.risk_profiler import assess_risk_profile
from src.tools.asset_allocator import allocate_portfolio
from src.tools.retirement_calculator import project_retirement
from src.tools.tax_estimator import estimate_taxes
from src.xai.shap_explainer import compute_risk_shap_values
from src.xai.counterfactual_explainer import generate_counterfactuals
from src.agent.graph import run_agent
from src.config import SYNTHETIC_DATA_DIR


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_client():
    """A representative sample client for testing."""
    return {
        "id": "TEST_001",
        "name": "Test Client",
        "age": 35,
        "income": 120000,
        "monthly_expenses": 5000,
        "current_savings": 200000,
        "monthly_contribution": 2500,
        "retirement_age": 65,
        "risk_tolerance_score": 60,
        "investment_experience_years": 8,
        "filing_status": "single",
        "has_401k": True,
        "employer_match_pct": 5.0,
        "has_ira": True,
        "debt_total": 20000,
        "dependents": 0,
        "goals": ["Comfortable retirement"],
    }


@pytest.fixture
def all_personas():
    """Load all synthetic client personas."""
    path = SYNTHETIC_DATA_DIR / "client_personas.json"
    with open(path) as f:
        return json.load(f)


# ─── Risk Profiler Tests ─────────────────────────────────────────────────────

class TestRiskProfiler:
    def test_returns_composite_score(self, sample_client):
        result = assess_risk_profile(sample_client)
        assert "composite_score" in result
        assert 0 <= result["composite_score"] <= 100

    def test_returns_risk_category(self, sample_client):
        result = assess_risk_profile(sample_client)
        valid_categories = [
            "Conservative", "Moderately Conservative", "Moderate",
            "Moderately Aggressive", "Aggressive",
        ]
        assert result["risk_category"] in valid_categories

    def test_returns_factor_scores(self, sample_client):
        result = assess_risk_profile(sample_client)
        expected_factors = [
            "self_reported", "time_horizon", "age", "income",
            "experience", "debt_ratio",
        ]
        for factor in expected_factors:
            assert factor in result["factor_scores"]

    def test_young_aggressive_gets_high_score(self):
        young_aggressive = {
            "age": 25, "income": 100000, "retirement_age": 65,
            "risk_tolerance_score": 90, "investment_experience_years": 5,
            "debt_total": 0,
        }
        result = assess_risk_profile(young_aggressive)
        assert result["composite_score"] > 70

    def test_old_conservative_gets_low_score(self):
        old_conservative = {
            "age": 60, "income": 80000, "retirement_age": 62,
            "risk_tolerance_score": 10, "investment_experience_years": 30,
            "debt_total": 100000,
        }
        result = assess_risk_profile(old_conservative)
        assert result["composite_score"] < 30

    def test_reasoning_is_nonempty(self, sample_client):
        result = assess_risk_profile(sample_client)
        assert len(result["reasoning"]) > 50


# ─── Asset Allocator Tests ───────────────────────────────────────────────────

class TestAssetAllocator:
    def test_allocation_sums_to_one(self):
        result = allocate_portfolio("Moderate", 20)
        total = sum(result["allocation"].values())
        assert abs(total - 1.0) < 0.01

    def test_all_risk_categories(self):
        categories = [
            "Conservative", "Moderately Conservative", "Moderate",
            "Moderately Aggressive", "Aggressive",
        ]
        for cat in categories:
            result = allocate_portfolio(cat, 20)
            assert result["risk_category"] == cat

    def test_aggressive_has_more_equity(self):
        conservative = allocate_portfolio("Conservative", 20)
        aggressive = allocate_portfolio("Aggressive", 20)
        assert aggressive["total_equity_pct"] > conservative["total_equity_pct"]

    def test_glide_path_reduces_equity_near_retirement(self):
        far = allocate_portfolio("Moderate", 25)
        near = allocate_portfolio("Moderate", 5)
        assert near["total_equity_pct"] < far["total_equity_pct"]

    def test_invalid_category_raises_error(self):
        with pytest.raises(ValueError):
            allocate_portfolio("InvalidCategory", 20)

    def test_portfolio_metrics_present(self):
        result = allocate_portfolio("Moderate", 20)
        assert "expected_annual_return" in result["metrics"]
        assert "portfolio_volatility" in result["metrics"]
        assert "sharpe_ratio" in result["metrics"]


# ─── Retirement Calculator Tests ─────────────────────────────────────────────

class TestRetirementCalculator:
    def test_returns_success_probability(self, sample_client):
        metrics = {"expected_annual_return": 0.08, "portfolio_volatility": 0.10}
        result = project_retirement(sample_client, metrics)
        assert 0 <= result["success_probability"] <= 100

    def test_portfolio_values_are_realistic(self, sample_client):
        metrics = {"expected_annual_return": 0.08, "portfolio_volatility": 0.10}
        result = project_retirement(sample_client, metrics)
        median = result["monte_carlo"]["terminal_values_percentiles"]["p50_median"]
        # Should be between $100k and $50M for a 30-year horizon
        assert 100_000 < median < 50_000_000

    def test_percentile_ordering(self, sample_client):
        metrics = {"expected_annual_return": 0.08, "portfolio_volatility": 0.10}
        result = project_retirement(sample_client, metrics)
        pcts = result["monte_carlo"]["terminal_values_percentiles"]
        assert pcts["p10"] <= pcts["p25"] <= pcts["p50_median"]
        assert pcts["p50_median"] <= pcts["p75"] <= pcts["p90"]

    def test_has_recommendations(self, sample_client):
        metrics = {"expected_annual_return": 0.08, "portfolio_volatility": 0.10}
        result = project_retirement(sample_client, metrics)
        assert len(result["recommendations"]) > 0


# ─── Tax Estimator Tests ─────────────────────────────────────────────────────

class TestTaxEstimator:
    def test_effective_rate_less_than_marginal(self, sample_client):
        result = estimate_taxes(sample_client)
        assert result["federal_tax"]["effective_rate"] < result["federal_tax"]["marginal_rate"]

    def test_higher_income_higher_tax(self):
        low = {"age": 35, "income": 50000, "retirement_age": 65,
               "monthly_contribution": 1000, "filing_status": "single"}
        high = {"age": 35, "income": 200000, "retirement_age": 65,
                "monthly_contribution": 1000, "filing_status": "single"}
        assert estimate_taxes(high)["federal_tax"]["federal_tax"] > \
               estimate_taxes(low)["federal_tax"]["federal_tax"]

    def test_married_lower_tax_than_single(self):
        single = {"age": 35, "income": 100000, "retirement_age": 65,
                  "monthly_contribution": 1000, "filing_status": "single"}
        married = {"age": 35, "income": 100000, "retirement_age": 65,
                   "monthly_contribution": 1000, "filing_status": "married"}
        assert estimate_taxes(married)["federal_tax"]["federal_tax"] < \
               estimate_taxes(single)["federal_tax"]["federal_tax"]


# ─── SHAP Explainer Tests ────────────────────────────────────────────────────

class TestSHAPExplainer:
    def test_shap_values_produced(self, sample_client):
        risk = assess_risk_profile(sample_client)
        shap = compute_risk_shap_values(risk)
        assert "shap_values" in shap
        assert len(shap["shap_values"]) == 6

    def test_sorted_features(self, sample_client):
        risk = assess_risk_profile(sample_client)
        shap = compute_risk_shap_values(risk)
        # Should be sorted by absolute value
        abs_vals = [abs(f["shap_value"]) for f in shap["sorted_features"]]
        assert abs_vals == sorted(abs_vals, reverse=True)


# ─── Counterfactual Explainer Tests ──────────────────────────────────────────

class TestCounterfactualExplainer:
    def test_at_risk_generates_counterfactuals(self, all_personas):
        # Johnson family (at-risk)
        client = all_personas[4]
        result = run_agent(client)
        cfs = generate_counterfactuals(client, result)
        assert len(cfs) > 0

    def test_counterfactual_has_required_fields(self, all_personas):
        client = all_personas[4]
        result = run_agent(client)
        cfs = generate_counterfactuals(client, result)
        if cfs:
            cf = cfs[0]
            assert "strategy" in cf
            assert "change_display" in cf
            assert "original_success" in cf
            assert "new_success" in cf
            assert "improvement" in cf


# ─── End-to-End Agent Tests ──────────────────────────────────────────────────

class TestAgentPipeline:
    def test_runs_all_personas(self, all_personas):
        for persona in all_personas:
            result = run_agent(persona)
            assert result["plan_status"] == "complete"
            assert result["final_plan"] is not None

    def test_reasoning_trace_has_pca_mse_steps(self, sample_client):
        result = run_agent(sample_client)
        # Original 6 steps + PCA-MSE symbolic_validation + dual_layer_explanation = 8 minimum
        # May be more if Reject & Recalibrate loop fires
        assert len(result["reasoning_trace"]) >= 8

    def test_plan_has_all_sections(self, sample_client):
        result = run_agent(sample_client)
        plan = result["final_plan"]
        assert "risk_profile" in plan
        assert "portfolio" in plan
        assert "retirement" in plan
        assert "tax" in plan
        assert "recommendations" in plan
        assert "plan_rating" in plan

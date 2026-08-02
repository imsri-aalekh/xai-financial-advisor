"""
Agent Nodes
===========
Defines the individual processing nodes for the LangGraph financial advisor.
Each node implements one step of the ReAct-style reasoning loop:
    Thought → Action (tool call) → Observation (tool output)

The nodes are designed to be modular and independently testable,
following the architecture taxonomy from Wang et al. (2024).

References:
    - Yao et al. (2023). ReAct: Synergizing Reasoning and Acting in LLMs.
    - Wang et al. (2024). A Survey on LLM-based Autonomous Agents.
"""

from typing import Any
from src.tools.risk_profiler import assess_risk_profile
from src.tools.asset_allocator import allocate_portfolio
from src.tools.retirement_calculator import project_retirement
from src.tools.tax_estimator import estimate_taxes
from src.symbolic.rule_engine import SymbolicRuleEngine
from src.xai.shap_explainer import compute_risk_shap_values
from src.xai.educator import generate_educator_explanation
from src.xai.auditor import generate_auditor_log
from src.gradient_boosting.model import GradientBoostingEngine

# ── Initialize Gradient Boosting Engine (loads if models exist) ─────────────────────────
_gb_engine = GradientBoostingEngine()
_gb_available = _gb_engine.load()


def _add_reasoning_step(
    state: dict[str, Any],
    step_name: str,
    thought: str,
    action: str,
    observation: str,
) -> list[dict[str, str]]:
    """Append a ReAct-style reasoning step to the trace."""
    trace = state.get("reasoning_trace", [])
    step_num = len(trace) + 1
    trace.append({
        "step": step_num,
        "name": step_name,
        "thought": thought,
        "action": action,
        "observation": observation,
    })
    return trace


# ─── Node 1: Analyze Client ──────────────────────────────────────────────────

def analyze_client_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    Entry node: Validates client data and initiates the planning process.
    ReAct Thought: "I need to understand the client's profile before making
    any recommendations."
    """
    client = state["client"]
    pronouns = client.get("pronouns", {"subject": "They", "possessive": "their", "object": "them"})

    thought = (
        f"I have received a client profile for {client.get('name', 'Unknown')}. "
        f"{pronouns['subject']} {'is' if pronouns['subject'] != 'They' else 'are'} {client['age']} years old with an annual income of "
        f"${client['income']:,.0f} and want{'s' if pronouns['subject'] != 'They' else ''} to retire at age {client['retirement_age']}. "
        f"I need to first assess {pronouns['possessive'].lower()} risk tolerance to determine the right "
        f"investment strategy."
    )

    action = "Validating client data and preparing for risk assessment."

    # Validate key fields
    required = ["age", "income", "retirement_age", "current_savings", "monthly_contribution"]
    missing = [f for f in required if f not in client]
    if missing:
        return {
            "error": f"Missing required fields: {missing}",
            "plan_status": "needs_revision",
        }

    observation = (
        f"Client profile validated. {client.get('name', 'Client')} is "
        f"{client['retirement_age'] - client['age']} years from retirement "
        f"with ${client['current_savings']:,.0f} in current savings. "
        f"Goals: {', '.join(client.get('goals', ['General retirement planning']))}. "
        f"Proceeding to risk assessment."
    )

    return {
        "reasoning_trace": _add_reasoning_step(
            state, "Client Analysis", thought, action, observation
        ),
        "current_step": 1,
        "plan_status": "in_progress",
    }


# ─── Node 2: Risk Assessment ─────────────────────────────────────────────────

def risk_assessment_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    Calls the Risk Profiler tool and records the assessment.
    PCA-MSE: Uses ML model (gradient boosting) when available,
    falls back to rule-based profiler otherwise.
    """
    client = state["client"]

    thought = (
        f"To recommend an appropriate portfolio, I need to assess "
        f"{client.get('name', 'the client')}'s risk tolerance. I'll evaluate "
        f"multiple factors: age ({client['age']}), income (${client['income']:,.0f}), "
        f"investment experience ({client.get('investment_experience_years', 0)} years), "
        f"self-reported risk score ({client.get('risk_tolerance_score', 50)}/100), "
        f"and time horizon ({client['retirement_age'] - client['age']} years)."
    )

    # ── Execute Tool (ML model or rule-based) ─────────────────────────────
    if _gb_available:
        action = "Calling Gradient Boosting Risk Predictor with client features."

        # Get ML prediction
        ml_risk_score = _gb_engine.predict_risk_score(client)

        # Map to category
        if ml_risk_score < 20:
            ml_category = "Conservative"
        elif ml_risk_score < 40:
            ml_category = "Moderately Conservative"
        elif ml_risk_score < 60:
            ml_category = "Moderate"
        elif ml_risk_score < 80:
            ml_category = "Moderately Aggressive"
        else:
            ml_category = "Aggressive"

        # Also run rule-based for comparison (needed for factor scores/weights)
        rule_result = assess_risk_profile(client)

        # Use ML score but keep rule-based factor breakdown for SHAP
        risk_result = rule_result.copy()
        risk_result["composite_score"] = ml_risk_score
        risk_result["risk_category"] = ml_category
        risk_result["prediction_method"] = "gradient_boosting"
        risk_result["rule_based_score"] = rule_result["composite_score"]
        risk_result["rule_based_category"] = rule_result["risk_category"]

        observation = (
            f"Risk assessment complete (Gradient Boosting Engine).\n"
            f"  ML Predicted Score: {ml_risk_score}/100 → {ml_category}\n"
            f"  Rule-Based Score: {rule_result['composite_score']}/100 → {rule_result['risk_category']}\n"
            f"  Delta: {abs(ml_risk_score - rule_result['composite_score']):.2f} points\n"
            f"  Top factors: {', '.join(f[0] for f in risk_result['top_factors'])}"
        )
    else:
        action = "Calling Risk Profiler tool with client profile data."
        risk_result = assess_risk_profile(client)
        risk_result["prediction_method"] = "rule_based"

        observation = (
            f"Risk assessment complete (Rule-Based).\n"
            f"  {risk_result['reasoning']}\n"
            f"  Composite score: {risk_result['composite_score']}/100\n"
            f"  Category: {risk_result['risk_category']}\n"
            f"  Top factors: {', '.join(f[0] for f in risk_result['top_factors'])}"
        )

    return {
        "risk_assessment": risk_result,
        "reasoning_trace": _add_reasoning_step(
            state, "Risk Assessment", thought, action, observation
        ),
        "current_step": 2,
    }


# ─── Node 3: Portfolio Allocation ─────────────────────────────────────────────

def _apply_recalibration_corrections(
    allocation: dict[str, float],
    violations: list[dict[str, Any]],
    client: dict[str, Any],
) -> dict[str, float]:
    """
    Apply targeted corrections to allocation weights based on violation details.
    This is the core of the "Recalibrate" step: adjusting weights to resolve
    specific compliance failures while minimizing overall portfolio disruption.
    """
    corrected = dict(allocation)

    for v in violations:
        rule_id = v.get("rule_id", "")

        # R-01: Age 55+ with low risk → equity <= 40%
        if rule_id == "R-01":
            total_eq = corrected["us_stocks"] + corrected["intl_stocks"]
            if total_eq > 0.40:
                scale = 0.38 / total_eq  # Target 38% to give buffer
                corrected["us_stocks"] *= scale
                corrected["intl_stocks"] *= scale
                corrected["bonds"] += (total_eq - 0.38) * 0.7
                corrected["cash"] += (total_eq - 0.38) * 0.3

        # R-02: Clients aged 60+ must have equity <= 50%.
        #
        # This handler used to hold the opposite correction: it raised equity
        # when `total_eq < 0.50`, under a comment reading "Age < 30 aggressive
        # → equity >= 50%". R-02 is a ceiling, so the guard was false exactly
        # when the rule had failed: a 60+ client over the equity cap was never
        # corrected at all, and the Reject & Recalibrate loop spent its whole
        # attempt budget re-proposing the same non-compliant portfolio. The
        # raise-equity logic belongs to R-06 and now lives there.
        elif rule_id == "R-02":
            total_eq = corrected["us_stocks"] + corrected["intl_stocks"]
            if total_eq > 0.50:
                target_eq = 0.48  # Undershoot the cap to leave a buffer.
                scale = target_eq / total_eq
                shed = total_eq - target_eq
                corrected["us_stocks"] *= scale
                corrected["intl_stocks"] *= scale
                corrected["bonds"] += shed * 0.7
                corrected["cash"] += shed * 0.3

        # R-06: Aggressive clients (risk > 75) should have equity >= 50%.
        # Previously unhandled, so a soft breach here was reported and never
        # acted on.
        elif rule_id == "R-06":
            total_eq = corrected["us_stocks"] + corrected["intl_stocks"]
            if total_eq < 0.50:
                deficit = 0.52 - total_eq
                corrected["us_stocks"] += deficit * 0.6
                corrected["intl_stocks"] += deficit * 0.4
                corrected["bonds"] = max(0.05, corrected["bonds"] - deficit * 0.6)
                corrected["cash"] = max(0.02, corrected["cash"] - deficit * 0.4)

        # R-03: No single asset class > 60%
        elif rule_id == "R-03":
            for asset, weight in list(corrected.items()):
                if weight > 0.60:
                    excess = weight - 0.58
                    corrected[asset] = 0.58
                    # Redistribute excess equally to other assets
                    others = [a for a in corrected if a != asset]
                    for other in others:
                        corrected[other] += excess / len(others)

        # R-05: Conservative clients (risk < 30) → equity <= 35%
        elif rule_id == "R-05":
            total_eq = corrected["us_stocks"] + corrected["intl_stocks"]
            if total_eq > 0.35:
                scale = 0.33 / total_eq  # Target 33% to give buffer
                corrected["us_stocks"] *= scale
                corrected["intl_stocks"] *= scale
                corrected["bonds"] += (total_eq - 0.33) * 0.7
                corrected["cash"] += (total_eq - 0.33) * 0.3

        # R-08: < 5 years to retirement → equity <= 35%
        elif rule_id == "R-08":
            total_eq = corrected["us_stocks"] + corrected["intl_stocks"]
            if total_eq > 0.35:
                scale = 0.33 / total_eq
                corrected["us_stocks"] *= scale
                corrected["intl_stocks"] *= scale
                corrected["bonds"] += (total_eq - 0.33) * 0.8
                corrected["cash"] += (total_eq - 0.33) * 0.2

    # Normalize to ensure weights sum to 1.0
    total = sum(corrected.values())
    if total > 0 and abs(total - 1.0) > 0.001:
        corrected = {k: v / total for k, v in corrected.items()}

    # Clamp negatives
    corrected = {k: max(0.0, v) for k, v in corrected.items()}
    total = sum(corrected.values())
    if total > 0:
        corrected = {k: v / total for k, v in corrected.items()}

    return corrected


def allocation_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    Calls the Asset Allocator tool based on risk assessment results.
    PCA-MSE: Uses ML model when available, rule-based otherwise.

    Supports RECALIBRATION: If needs_recalibration is set, applies
    targeted corrections based on the previous compliance violations.
    """
    client = state["client"]
    risk = state["risk_assessment"]
    from src.config import ASSET_PARAMS

    is_recalibration = state.get("needs_recalibration", False)
    recal_count = state.get("recalibration_count", 0)

    if is_recalibration:
        # ── RECALIBRATION MODE ────────────────────────────────────────────
        violations = state.get("compliance_report", {}).get("violations_detail", [])
        prev_allocation = state["portfolio_allocation"]["allocation"]

        thought = (
            f"[RECALIBRATION #{recal_count}] The Symbolic Rule Engine rejected the "
            f"previous portfolio. {len(violations)} violation(s) detected. I must now "
            f"apply targeted corrections to resolve these compliance failures while "
            f"minimizing disruption to the overall portfolio strategy."
        )
        action = f"Applying recalibration corrections for {len(violations)} violation(s)."

        # Apply corrections
        corrected_weights = _apply_recalibration_corrections(
            prev_allocation, violations, client
        )

        allocation = corrected_weights
    else:
        # ── NORMAL MODE ───────────────────────────────────────────────────
        thought = (
            f"The risk assessment classified {client.get('name', 'the client')} as "
            f"'{risk['risk_category']}' (score: {risk['composite_score']}/100). "
            f"With {risk['years_to_retirement']} years to retirement, I now need to "
            f"determine the optimal asset allocation. I'll use a glide-path model "
            f"that adjusts equity exposure based on time horizon."
        )
        action = "placeholder"  # Set below

        if _gb_available:
            action = (
                f"Calling Gradient Boosting Allocation Predictor with "
                f"risk_score={risk['composite_score']}, "
                f"years_to_retirement={risk['years_to_retirement']}."
            )
            ml_weights = _gb_engine.predict_allocation(client, risk["composite_score"])
            allocation = {
                "us_stocks": ml_weights.get("alloc_us_stocks", 0.35),
                "intl_stocks": ml_weights.get("alloc_intl_stocks", 0.15),
                "bonds": ml_weights.get("alloc_bonds", 0.30),
                "reits": ml_weights.get("alloc_reits", 0.10),
                "cash": ml_weights.get("alloc_cash", 0.10),
            }
        else:
            action = (
                f"Calling Asset Allocator with risk_category='{risk['risk_category']}', "
                f"years_to_retirement={risk['years_to_retirement']}."
            )
            rule_result = allocate_portfolio(
                risk_category=risk["risk_category"],
                years_to_retirement=risk["years_to_retirement"],
                current_savings=client["current_savings"],
            )
            rule_result["prediction_method"] = "rule_based"
            observation = (
                f"Portfolio allocated (Rule-Based). {rule_result['reasoning']}\n"
                f"  Equity: {rule_result['total_equity_pct']}% | "
                f"Fixed Income: {rule_result['total_fixed_pct']}%\n"
                f"  Expected Return: {rule_result['metrics']['expected_annual_return_pct']} | "
                f"Sharpe: {rule_result['metrics']['sharpe_ratio']}"
            )
            return {
                "portfolio_allocation": rule_result,
                "needs_recalibration": False,
                "reasoning_trace": _add_reasoning_step(
                    state, "Portfolio Allocation", thought, action, observation
                ),
                "current_step": 3,
            }

    # ── Compute metrics from allocation weights ───────────────────────────
    expected_return = sum(
        allocation[asset] * ASSET_PARAMS[asset]["expected_return"]
        for asset in allocation
    )
    portfolio_volatility = sum(
        allocation[asset] * ASSET_PARAMS[asset]["std_dev"]
        for asset in allocation
    )
    num_assets = sum(1 for w in allocation.values() if w >= 0.05)
    div_factor = max(0.65, 1 - (num_assets * 0.07))
    portfolio_volatility *= div_factor
    sharpe = (expected_return - 0.045) / portfolio_volatility if portfolio_volatility > 0 else 0

    total_equity = allocation["us_stocks"] + allocation["intl_stocks"]
    total_fixed = allocation["bonds"] + allocation["cash"]

    # Get rule-based for comparison (only in normal mode)
    if not is_recalibration:
        rule_alloc = allocate_portfolio(
            risk_category=risk["risk_category"],
            years_to_retirement=risk["years_to_retirement"],
            current_savings=client["current_savings"],
        )
        rule_based_alloc = rule_alloc["allocation"]
        compare_note = (
            f"\n  Rule-based comparison. Equity: {rule_alloc['total_equity_pct']}% "
            f"vs ML: {round(total_equity * 100, 1)}%"
        )
    else:
        rule_based_alloc = None
        compare_note = ""

    method_label = "recalibrated" if is_recalibration else (
        "gradient_boosting" if _gb_available else "rule_based"
    )
    step_name = f"Portfolio Recalibration #{recal_count}" if is_recalibration else "Portfolio Allocation"

    allocation_result = {
        "risk_category": risk["risk_category"],
        "allocation": allocation,
        "allocation_table": [],
        "metrics": {
            "expected_annual_return": round(expected_return, 4),
            "expected_annual_return_pct": f"{expected_return * 100:.2f}%",
            "portfolio_volatility": round(portfolio_volatility, 4),
            "portfolio_volatility_pct": f"{portfolio_volatility * 100:.2f}%",
            "sharpe_ratio": round(sharpe, 3),
        },
        "glide_path_applied": risk["years_to_retirement"] < 15,
        "total_equity_pct": round(total_equity * 100, 1),
        "total_fixed_pct": round(total_fixed * 100, 1),
        "reasoning": (
            f"Portfolio {'Recalibration' if is_recalibration else 'Allocation'} "
            f"({method_label}, {risk['risk_category']} profile):\n"
            f"  • Total Equity: {total_equity * 100:.1f}%\n"
            f"  • Total Fixed: {total_fixed * 100:.1f}%\n"
            f"  • Expected Return: {expected_return * 100:.2f}%\n"
            f"  • Sharpe Ratio: {sharpe:.3f}"
        ),
        "prediction_method": method_label,
    }
    if rule_based_alloc:
        allocation_result["rule_based_allocation"] = rule_based_alloc

    observation = (
        f"Portfolio {'recalibrated' if is_recalibration else 'allocated'} "
        f"({method_label}).\n"
        f"  {allocation_result['reasoning']}{compare_note}"
    )

    return {
        "portfolio_allocation": allocation_result,
        "needs_recalibration": False,
        "reasoning_trace": _add_reasoning_step(
            state, step_name, thought, action, observation
        ),
        "current_step": 3,
    }


# ─── Node 4: Retirement Projection ───────────────────────────────────────────

def retirement_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    Calls the Retirement Calculator with portfolio metrics.
    ReAct Action: Run Monte Carlo simulation for retirement projection.
    """
    client = state["client"]
    allocation = state["portfolio_allocation"]

    thought = (
        f"With the portfolio allocation set "
        f"({allocation['total_equity_pct']}% equity / "
        f"{allocation['total_fixed_pct']}% fixed income), "
        f"I now need to project whether this plan will meet "
        f"{client.get('name', 'the client')}'s retirement goals. "
        f"I'll run a Monte Carlo simulation with 1,000 scenarios to "
        f"estimate the probability of success."
    )

    action = "Running Monte Carlo retirement simulation with portfolio metrics."

    # ── Execute Tool ──────────────────────────────────────────────────────
    retirement_result = project_retirement(
        client=client,
        portfolio_metrics=allocation["metrics"],
    )

    observation = (
        f"Retirement projection complete. {retirement_result['reasoning']}\n"
        f"  Success probability: {retirement_result['success_probability']}%\n"
        f"  Median portfolio at retirement: "
        f"${retirement_result['monte_carlo']['terminal_values_percentiles']['p50_median']:,.0f}\n"
        f"  Income replacement: {retirement_result['income_replacement_pct']}"
    )

    return {
        "retirement_projection": retirement_result,
        "reasoning_trace": _add_reasoning_step(
            state, "Retirement Projection", thought, action, observation
        ),
        "current_step": 4,
    }


# ─── Node 5: Tax Analysis ────────────────────────────────────────────────────

def tax_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    Calls the Tax Estimator for tax-efficient strategy recommendations.
    ReAct Action: Analyze tax implications of the investment plan.
    """
    client = state["client"]
    allocation = state["portfolio_allocation"]
    pronouns = client.get("pronouns", {"subject": "They", "possessive": "their", "object": "them"})

    thought = (
        f"Before finalizing the plan, I should analyze the tax implications. "
        f"{client.get('name', 'The client')} earns ${client['income']:,.0f}/year "
        f"(filing: {client.get('filing_status', 'single')}). I need to determine "
        f"how tax-advantaged accounts can optimize {pronouns['possessive'].lower()} after-tax returns."
    )

    action = "Calling Tax Estimator with income and account details."

    # ── Execute Tool ──────────────────────────────────────────────────────
    tax_result = estimate_taxes(
        client=client,
        portfolio_metrics=allocation["metrics"],
    )

    observation = (
        f"Tax analysis complete. {tax_result['reasoning']}\n"
        f"  Federal tax: ${tax_result['federal_tax']['federal_tax']:,.0f}\n"
        f"  Effective rate: {tax_result['federal_tax']['effective_rate_pct']}\n"
        f"  Annual tax savings from deferral: "
        f"${tax_result['tax_advantage']['annual_tax_savings']:,.0f}"
    )

    return {
        "tax_analysis": tax_result,
        "reasoning_trace": _add_reasoning_step(
            state, "Tax Analysis", thought, action, observation
        ),
        "current_step": 5,
    }


# ─── Node 6: Synthesize Final Plan ───────────────────────────────────────────

def synthesize_plan_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    Synthesizes all tool outputs into a comprehensive financial plan.
    This is the final node that produces the advisor-facing summary.
    """
    client = state["client"]
    risk = state["risk_assessment"]
    allocation = state["portfolio_allocation"]
    retirement = state["retirement_projection"]
    tax = state["tax_analysis"]

    thought = (
        f"I have completed all analyses for {client.get('name', 'the client')}. "
        f"Let me synthesize the findings into a comprehensive financial plan.\n"
        f"  • Risk Profile: {risk['risk_category']} (score: {risk['composite_score']})\n"
        f"  • Portfolio: {allocation['total_equity_pct']}% equity / "
        f"{allocation['total_fixed_pct']}% fixed income\n"
        f"  • Retirement Success: {retirement['success_probability']}%\n"
        f"  • Effective Tax Rate: {tax['federal_tax']['effective_rate_pct']}"
    )

    action = "Generating comprehensive financial plan summary."

    # ── Build Final Plan ──────────────────────────────────────────────────
    plan_summary = {
        "client_name": client.get("name", "Client"),
        "client_age": client["age"],
        "retirement_age": client["retirement_age"],
        "years_to_retirement": client["retirement_age"] - client["age"],

        "risk_profile": {
            "category": risk["risk_category"],
            "score": risk["composite_score"],
            "top_factors": risk["top_factors"],
        },

        "portfolio": {
            "allocation": allocation["allocation"],
            "total_equity_pct": allocation["total_equity_pct"],
            "total_fixed_pct": allocation["total_fixed_pct"],
            "expected_return": allocation["metrics"]["expected_annual_return_pct"],
            "volatility": allocation["metrics"]["portfolio_volatility_pct"],
            "sharpe_ratio": allocation["metrics"]["sharpe_ratio"],
            "glide_path_applied": allocation["glide_path_applied"],
        },

        "retirement": {
            "success_probability": retirement["success_probability"],
            "median_portfolio": retirement["monte_carlo"]["terminal_values_percentiles"]["p50_median"],
            "target_portfolio": retirement["target"]["target_portfolio"],
            "income_replacement": retirement["income_replacement_pct"],
            "monthly_retirement_income": retirement["income_estimate"]["total_monthly_income"],
            "shortfall": retirement["median_shortfall"],
        },

        "tax": {
            "federal_tax": tax["federal_tax"]["federal_tax"],
            "effective_rate": tax["federal_tax"]["effective_rate_pct"],
            "marginal_rate": tax["federal_tax"]["marginal_rate_pct"],
            "annual_tax_savings": tax["tax_advantage"]["annual_tax_savings"],
        },

        "recommendations": (
            retirement["recommendations"]
            + tax["recommendations"]
        ),
    }

    # ── Plan Rating ───────────────────────────────────────────────────────
    if retirement["success_probability"] >= 75:
        plan_rating = "STRONG ✅"
    elif retirement["success_probability"] >= 50:
        plan_rating = "MODERATE ⚡"
    else:
        plan_rating = "AT RISK ⚠"

    plan_summary["plan_rating"] = plan_rating

    observation = (
        f"Financial plan synthesized successfully.\n"
        f"  Plan Rating: {plan_rating}\n"
        f"  Key Metric, Retirement Success Probability: "
        f"{retirement['success_probability']}%\n"
        f"  {len(plan_summary['recommendations'])} recommendations generated."
    )

    return {
        "final_plan": plan_summary,
        "plan_status": "complete",
        "reasoning_trace": _add_reasoning_step(
            state, "Plan Synthesis", thought, action, observation
        ),
        "current_step": 6,
    }


# ─── Node 7: PCA-MSE Symbolic Validation (Module 3) ─────────────────────────

def symbolic_validation_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    PCA-MSE Module 3: Run the Symbolic Rule Engine on the portfolio.

    Evaluates all compliance rules against the client profile and
    portfolio allocation, producing a deterministic symbolic trace
    and compliance report.

    If violations are found AND recalibration limit not reached,
    sets needs_recalibration=True to trigger the Reject & Recalibrate loop.
    """
    client = state["client"]
    allocation = state["portfolio_allocation"]
    recal_count = state.get("recalibration_count", 0)
    max_recal = state.get("max_recalibrations", 3)

    recal_label = f" (Post-Recalibration #{recal_count})" if recal_count > 0 else ""

    thought = (
        f"[PCA-MSE] Now I must validate the portfolio through the Symbolic "
        f"Rule Engine{recal_label}. This checks {allocation['total_equity_pct']}% equity / "
        f"{allocation['total_fixed_pct']}% fixed income allocation against "
        f"all codified compliance rules (EU AI Act Art. 13, MiFID II, SEBI) "
        f"for a {client.get('age')}-year-old {allocation.get('reasoning', 'client')}."
    )

    action = f"Running PCA-MSE Symbolic Rule Engine (11 compliance rules){recal_label}."

    # ── Execute Symbolic Rule Engine ──────────────────────────────────────
    engine = SymbolicRuleEngine()
    result = engine.evaluate_portfolio(client, allocation)

    symbolic_trace = result["symbolic_trace"]
    compliance_report = result["compliance_report"]

    # ── Determine if recalibration is needed ──────────────────────────────
    has_violations = len(result["violations"]) > 0
    can_recalibrate = recal_count < max_recal
    needs_recal = has_violations and can_recalibrate

    # Store violation details in compliance_report for the recalibration node
    compliance_report["violations_detail"] = result["violations"]

    # Build observation
    observation = (
        f"Symbolic validation complete{recal_label}.\n"
        f"  Overall Verdict: {compliance_report['overall_verdict']}\n"
        f"  Rules Evaluated: {compliance_report['total_rules_evaluated']}\n"
        f"  Passed: {compliance_report['rules_passed']} | "
        f"Failed: {compliance_report['rules_failed']} | "
        f"Warnings: {compliance_report['rules_warned']}\n"
        f"  EU AI Act Article 13: {compliance_report['eu_ai_act_article_13']}"
    )

    if result["violations"]:
        observation += "\n  Violations:"
        for v in result["violations"]:
            observation += f"\n    [{v['rule_id']}] {v['description']}"

    if result["warnings"]:
        observation += "\n  Warnings:"
        for w in result["warnings"]:
            observation += f"\n    [{w['rule_id']}] {w['description']}"

    if needs_recal:
        observation += (
            f"\n  → REJECTING portfolio. Triggering Recalibration "
            f"(attempt {recal_count + 1}/{max_recal})."
        )
    elif has_violations and not can_recalibrate:
        observation += (
            f"\n  → Max recalibrations ({max_recal}) reached. "
            f"Proceeding with warnings."
        )

    # ── Build recalibration history entry ─────────────────────────────────
    recal_history = list(state.get("recalibration_history", []))
    if has_violations:
        recal_history.append({
            "attempt": recal_count + 1,
            "violations": [v["rule_id"] for v in result["violations"]],
            "portfolio_snapshot": dict(allocation.get("allocation", {})),
            "verdict": "REJECTED: recalibrating" if needs_recal else "ACCEPTED with warnings",
        })

    step_name = f"Symbolic Validation{recal_label} (PCA-MSE)"

    return {
        "symbolic_trace": symbolic_trace,
        "compliance_report": compliance_report,
        "needs_recalibration": needs_recal,
        "recalibration_count": recal_count + 1 if needs_recal else recal_count,
        "recalibration_history": recal_history,
        "reasoning_trace": _add_reasoning_step(
            state, step_name, thought, action, observation
        ),
        "current_step": 7,
    }


# ─── Node 8: PCA-MSE Dual-Layer Explainability (Module 4) ───────────────────

def explanation_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    PCA-MSE Module 4: Generate Dual-Layer Explanations.

    Produces two parallel explanation outputs from the same symbolic trace:
        - Layer 1 (The Educator): Personalized natural language for the investor
        - Layer 2 (The Auditor): Structured JSON audit trail for compliance

    This addresses Gap 2 (Single-Audience Explanations): serving both
    retail investors and regulators from a single architecture.
    """
    client = state["client"]
    allocation = state["portfolio_allocation"]
    risk = state["risk_assessment"]
    symbolic_trace = state["symbolic_trace"]
    compliance_report = state["compliance_report"]
    retirement = state.get("retirement_projection")

    literacy = client.get("literacy_level", 3)

    thought = (
        f"[PCA-MSE] Generating Dual-Layer Explanations.\n"
        f"  Layer 1 (Educator): Adaptive natural language for "
        f"{client.get('name', 'client')} at literacy level {literacy}/5.\n"
        f"  Layer 2 (Auditor): Deterministic compliance audit trail with "
        f"integrity hashing and bias detection report."
    )

    action = "Generating Layer 1 (Educator) and Layer 2 (Auditor) explanations."

    # ── Compute SHAP values for richer explanations ───────────────────────
    shap_result = None
    if risk:
        try:
            shap_result = compute_risk_shap_values(risk)
        except Exception:
            pass

    # ── Layer 1: The Educator ─────────────────────────────────────────────
    educator_explanation = generate_educator_explanation(
        client=client,
        portfolio=allocation,
        risk_assessment=risk,
        symbolic_trace=symbolic_trace,
        compliance_report=compliance_report,
        shap_result=shap_result,
        retirement_projection=retirement,
    )

    # ── Layer 2: The Auditor ──────────────────────────────────────────────
    auditor_log = generate_auditor_log(
        client=client,
        portfolio=allocation,
        risk_assessment=risk,
        symbolic_trace=symbolic_trace,
        compliance_report=compliance_report,
        retirement_projection=retirement,
    )

    observation = (
        f"Dual-layer explanations generated successfully.\n"
        f"  Layer 1 (Educator): {len(educator_explanation)} chars, "
        f"literacy level {literacy}/5\n"
        f"  Layer 2 (Auditor): {len(auditor_log)} audit entries "
        f"with SHA-256 integrity hash"
    )

    return {
        "educator_explanation": educator_explanation,
        "auditor_log": auditor_log,
        "reasoning_trace": _add_reasoning_step(
            state, "Dual-Layer Explainability (PCA-MSE)",
            thought, action, observation
        ),
        "current_step": 8,
    }


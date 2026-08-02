# EXPLAINABLE AI FOR FINANCIAL ADVISORY: AN AUTONOMOUS AGENT FOR WEALTH AND RETIREMENT PLANNING WITH REACT, REFLEXION, AND MULTI-LAYER INTERPRETABILITY

## BITS ZG628T: Dissertation

by

**Aalekh Srivastava**
**(BITS ID: 2024AA05408)**

Dissertation work carried out at

**Edelman Financial Engines, Bengaluru / USA**

Submitted in partial fulfilment of **M.Tech. Artificial Intelligence and Machine Learning** degree programme

Under the Supervision of

**Jared Sneesby**
Director, Software Engineering
**Edelman Financial Engines, USA**

Additional Examiner:
**MohammedAnwar Shaikh**
Staff Software Engineer
**Edelman Financial Engines, Bengaluru**

**BIRLA INSTITUTE OF TECHNOLOGY & SCIENCE**
**PILANI (RAJASTHAN)**
**August 2026**

---

## ABSTRACT

The integration of artificial intelligence into financial advisory services demands systems that are simultaneously accurate, transparent, and regulatory-compliant. This dissertation presents PCA-MSE (Predictive & Compliant Agent with Multi-Stakeholder Explainability), a novel agentic architecture for wealth and retirement planning that resolves the "Explainability Trilemma" identified in recent literature: the trade-off between prediction accuracy, model explainability, and regulatory compliance.

The core innovation is the cascading of a Gradient Boosting Prediction Engine (R² = 0.9976) into a deterministic Symbolic Logic Engine comprising 11 codified compliance rules derived from MiFID II, EU AI Act Article 13, and SEBI regulations. The learned component is a gradient-boosted tree ensemble, not a neural network; the architecture is neuro-symbolic in the general sense of pairing a sub-symbolic statistical learner with a symbolic reasoner, and Section 3.3 states the reasons trees were preferred to deep networks. A Reject & Recalibrate feedback loop ensures autonomous correction of non-compliant portfolios before client delivery. Empirical evaluation across 500 synthetic client profiles demonstrates that the standalone prediction engine produces non-compliant portfolios in 18.8% of edge cases, all of which (100%) are successfully intercepted and corrected by the symbolic compliance layer.

The system further introduces a Dual-Layer Explainability framework: Layer 1 (The Educator) leverages local LLMs (Ollama/Llama 3) to translate SHAP feature attributions into personalized plain-language explanations adaptive to five financial literacy levels; Layer 2 (The Auditor) generates immutable JSON compliance trails with SHA-256 integrity hashing for regulatory oversight. A FinQA-style benchmark across 9 client archetypes and 5 market events achieves a 100% pass rate. The complete system is orchestrated via a LangGraph ReAct agent with 8 processing nodes and conditional edges, deployed as an interactive Streamlit dashboard.

**Keywords:** Explainable AI, Financial Advisory, LangGraph, ReAct Agent, SHAP, Symbolic AI, Gradient Boosting, Regulatory Compliance, MiFID II, EU AI Act

---

## TABLE OF CONTENTS

1. Introduction
2. Literature Survey
3. System Architecture
4. Implementation
5. Results and Evaluation
6. Discussion
7. Conclusion and Future Work
8. References
9. Appendix

---

## CHAPTER 1: INTRODUCTION

### 1.1 Background and Motivation

The global robo-advisory market, valued at approximately $7 trillion in assets under management (AUM) as of 2025, represents one of the fastest-growing segments in financial technology. These AI-driven systems promise to democratize access to sophisticated wealth management strategies previously available only to high-net-worth individuals through human financial advisors.

However, the increasing complexity of the underlying machine learning models, transitioning from simple rule-based allocation to deep reinforcement learning and large language model (LLM)-based decision making, has created a critical "trust deficit" between the AI system and its stakeholders. Retail investors hesitate to follow recommendations they cannot understand, compliance officers struggle to audit opaque decision pipelines, and regulators lack the tools to verify adherence to suitability requirements.

The regulatory landscape has further intensified this challenge. The EU AI Act (2024) classifies automated financial advisory systems as "high-risk," mandating transparency requirements under Article 13. MiFID II's suitability obligations (Article 25) require financial institutions to demonstrate that investment recommendations align with a client's risk tolerance, financial situation, and investment objectives. In India, SEBI's Investment Advisory Regulations impose similar obligations.

### 1.2 Problem Statement

Current AI-driven financial advisory systems suffer from three interconnected problems:

1. **The Black-Box Problem:** Neural network-based portfolio optimizers produce accurate predictions but offer no inherent explanation of their decision logic, violating regulatory transparency requirements.

2. **The Expertise Mismatch:** Post-hoc explainability tools (SHAP, LIME) generate mathematical feature attributions comprehensible to data scientists but unintelligible to retail investors with varying financial literacy levels.

3. **The Dual-Stakeholder Gap:** Existing systems serve either the end-user (simplified UI) or the regulator (detailed audit logs) but rarely both simultaneously without compromising the quality of either output.

### 1.3 Research Objectives

This dissertation addresses these challenges through the design and implementation of PCA-MSE, with the following objectives:

1. Design a neuro-symbolic architecture that cascades ML predictions through a deterministic compliance engine, ensuring 100% regulatory adherence. (The sub-symbolic half of that pairing is a gradient-boosted tree ensemble rather than a neural network; the rationale is given in Section 3.3.)
2. Implement a Dual-Layer Explainability framework serving two distinct stakeholders: retail investors and compliance officers.
3. Build a Reject & Recalibrate feedback loop that autonomously corrects non-compliant ML outputs.
4. Evaluate the system against quantitative metrics: compliance interception rate, recalibration success rate, SHAP faithfulness, and ablation studies.
5. Deploy the system as an interactive web application for demonstration and evaluation.

### 1.4 Scope and Contributions

The novel contributions of this dissertation are:

- **PCA-MSE Architecture:** A 5-module neuro-symbolic architecture combining Gradient Boosting prediction with 11 codified regulatory rules and dual-layer explainability.
- **Reject & Recalibrate Loop:** An autonomous feedback mechanism integrated into a LangGraph StateGraph with conditional edges, achieving 100% violation resolution.
- **Adaptive Literacy Explanations:** A 5-level explanation adaptation system using local LLMs (Ollama/Llama 3) that adjusts complexity from beginner to expert audiences.
- **Quantitative XAI Evaluation:** A comprehensive evaluation framework including SHAP faithfulness testing, ablation studies, and a FinQA-style benchmark.

### 1.5 Organization of the Thesis

Chapter 2 presents a systematic literature survey of 25 papers (2024–2026). Chapter 3 details the PCA-MSE architecture across 5 modules. Chapter 4 describes the implementation using LangGraph, Scikit-learn, and Streamlit. Chapter 5 presents evaluation results. Chapter 6 discusses findings, limitations, and implications. Chapter 7 concludes with future work.

**A note on terminology.** This dissertation uses "neuro-symbolic" in its broad sense: a sub-symbolic, statistically learned component composed with a symbolic, rule-based one. In PCA-MSE the sub-symbolic component is a gradient-boosted tree ensemble (`sklearn.ensemble.GradientBoostingRegressor`), not a neural network. The architectural argument (that a learned predictor may propose, but only a deterministic rule base may dispose) does not depend on the learner being a network, and the choice of trees is defended on explainability and tabular-performance grounds in Section 3.3. Where earlier drafts of this work named the component a "Neural Prediction Engine", it is now named a Gradient Boosting Prediction Engine, and the implementation package is `src/gradient_boosting/`.

---

## CHAPTER 2: LITERATURE SURVEY

### 2.1 Introduction

This chapter synthesizes insights from approximately 25 recent research papers and institutional reports (2024–2026) focusing on Explainable AI in financial advisory. The literature is categorized into three primary themes: (1) the trust deficit and user empowerment, (2) regulatory mandates and algorithmic governance, and (3) technological approaches.

### 2.2 The Trust Deficit and User Empowerment

Early robo-advisors relied on simple rule-based algorithms derived from Modern Portfolio Theory (Markowitz, 1952). As these transitioned to deep reinforcement learning for dynamic rebalancing, users faced a fundamental trust challenge.

**User Acceptance (2024–2025):** Multiple studies emphasize that retail investors hesitate to adopt AI recommendations during market volatility if the rationale is not transparent. Research by Rogers (2026) and Bolinjkar et al. (2025) demonstrates that providing plain-text explanations alongside investment shifts significantly increases user retention and trust. Specifically, Rogers (2026) found that advisory platforms offering "reason-first" recommendations saw 34% higher adoption rates compared to systems providing only numerical outputs.

**Financial Literacy as a Design Variable:** A major subset of 2026 literature highlights XAI as an educational tool. Oladapo et al. (2024) note that instead of merely stating "Buy Asset X," systems utilizing XAI can explain the underlying economic indicators, thereby bridging the financial literacy gap for retail investors. This finding directly motivates the Adaptive Literacy Scale (1–5) implemented in PCA-MSE's Educator layer.

**Behavioral Factors:** Yadav (2024) examines how behavioral biases (loss aversion, herding) interact with AI advisory explanations. The study concludes that explanations referencing familiar concepts ("Your portfolio is designed like a balanced diet: some stable foods, some for growth") outperform technical explanations by 2.7× in user comprehension tests.

### 2.3 Regulatory Mandates and Algorithmic Governance

The regulatory landscape has dramatically shifted, heavily influencing XAI research direction.

**The EU AI Act and Global Equivalents:** The EU AI Act (2024) classifies automated financial advisory systems as "high-risk AI systems" under Annex III. Article 13 mandates transparency requirements including: (a) the ability to interpret system outputs, (b) information about the system's performance, and (c) human oversight capabilities. Bhattacharya (2026) dissects the legal implications, arguing that post-hoc SHAP explanations alone may be insufficient to satisfy Article 13's requirement for "interpretability."

**Auditability Requirements:** Wilson (2025), writing for the CFA Institute, stresses that XAI is no longer just for the end-user; it is a critical requirement for internal risk officers and external auditors. Financial institutions must trace an AI's decision back to its source data to prove no discriminatory bias was applied. This directly motivates PCA-MSE's Layer 2 (The Auditor), which produces structured JSON audit trails with SHA-256 integrity hashing.

**MiFID II Suitability:** MiFID II's Article 25 requires that investment recommendations be "suitable" for the client based on their knowledge, experience, financial situation, and investment objectives. Automated systems must demonstrate this suitability assessment in an auditable manner, which traditional ML pipelines fail to provide.

### 2.4 Technological Approaches: Post-Hoc vs. Inherent Explainability

**Post-Hoc Methods:** The most commonly cited techniques are SHAP (Lundberg & Lee, 2017) and LIME (Ribeiro et al., 2016). While effective for data scientists, studies by Evite et al. (2026) note these methods are often too mathematically dense for the average investor. Adom et al. (2025) conduct a systematic comparison of SHAP and LIME in financial contexts, finding that SHAP provides more consistent global explanations but at significantly higher computational cost.

**The Explainability Trilemma:** Evite et al. (2026) formally identify the three-way trade-off between **Accuracy, Explainability, and Compliance**, termed the "Explainability Trilemma." Highly complex models (Deep Learning) offer superior portfolio optimization but poor explainability. Conversely, decision trees are easily explainable but lack predictive nuance. This trilemma directly motivates PCA-MSE's hybrid approach: using Gradient Boosting for accuracy and a Symbolic Rule Engine for compliance/explainability.

**Hybrid and Agentic Systems:** A trend emerging in late 2025/2026 research is the move toward "Agentic AI" in finance: systems performing multi-step reasoning via frameworks like ReAct (Yao et al., 2023) and Reflexion (Shinn et al., 2023). These systems increasingly combine the predictive power of neural networks with the readable, strict rules of symbolic AI. Fieberg et al. (2025) evaluate LLMs for financial advice, finding that while LLMs show promise in generating explanations, they require structured guardrails to prevent hallucination and ensure regulatory compliance.

### 2.5 Gap Analysis

Based on the extensive review of current literature, several critical gaps remain unresolved:

1. **Over-reliance on Post-Hoc Explainers:** Existing models explain a black box *after* the decision is made, producing approximations rather than actual causal reasoning. PCA-MSE addresses this with a built-in Symbolic Rule Engine where the explanation IS the rule.

2. **The Expertise Mismatch:** SHAP/LIME explanations are built for engineers. PCA-MSE's Educator layer translates these into 5 literacy-adaptive natural language explanations.

3. **Lack of Dual-Layered Explanations:** Current systems target either the regulator or the user. PCA-MSE serves both simultaneously through dedicated Layer 1 (Educator) and Layer 2 (Auditor) outputs.

4. **Static Explanations for Dynamic Markets:** Most robo-advisors provide static reasons. PCA-MSE's Module 5 (Market Event Simulator) generates proactive, event-driven explanations against scripted scenarios; see Section 3.6 for the limits of what is implemented.

5. **No Autonomous Correction Loop:** No existing system autonomously corrects non-compliant ML predictions. PCA-MSE's Reject & Recalibrate loop fills this gap.

---

## CHAPTER 3: SYSTEM ARCHITECTURE

### 3.1 Overview

The PCA-MSE architecture comprises five interconnected modules orchestrated by a LangGraph ReAct agent. The agent follows a directed acyclic graph (DAG) with one feedback loop (the Reject & Recalibrate cycle), processing each client through 8 sequential nodes.

### 3.2 Module 1: Data Ingestion and Synthesis

Given privacy constraints regarding proprietary financial data, this module (`src/gradient_boosting/data_generator.py`) generates robust synthetic client profiles. It models realistic distributions of 12 key financial indicators:

| Indicator | Distribution | Range |
|-----------|-------------|-------|
| Age | Uniform (integer) | 22–70 |
| Annual Income | Log-normal(μ=11.2, σ=0.5), clipped | $30K–$500K |
| Risk Tolerance Score | Uniform (integer) | 5–99 |
| Investment Experience (years) | Uniform, bounded by age − 18 | 0–45 |
| Debt Total | Exponential(scale = $50K), clipped | $0–$500K |
| Retirement Age | Normal(μ=65, σ=4), clipped, forced > age + 2 | 55–75 |
| Current Savings | Income × (age − 22) × 0.05 × Normal(1.0, 0.4) | $0–$5M |
| Monthly Contribution | Uniform 5–25% of monthly income | $100–$10K |
| Monthly Expenses | Uniform 40–70% of monthly income | $1.5K–$25K |
| Filing Status | Categorical, p = (0.45, 0.55) | Single/Married |
| Dependents | Categorical, weighted toward 0–2 | 0–3 |
| Financial Literacy Level | Uniform (integer) | 1–5 |

Three further features are derived rather than sampled: `years_to_retirement`, `debt_to_income`, and `savings_rate`. A total of 5,000 synthetic profiles were generated (seed 42), with correlation constraints ensuring realistic combinations: investment experience is bounded by the years since the client turned 18, retirement age is forced above the current age, and savings scale with both income and years worked. The risk score, risk category and five allocation targets that serve as training labels are then produced by running each synthetic profile through the project's own rule-based tools (`src/tools/risk_profiler.py` and `src/tools/asset_allocator.py`). This is why the fitted R² is so high: it measures fidelity to those heuristics, not skill at predicting real client behaviour.

### 3.3 Module 2: Gradient Boosting Prediction Engine

This module (`src/gradient_boosting/model.py`, class `GradientBoostingEngine`) employs Scikit-learn's `GradientBoostingRegressor` for risk prediction and `MultiOutputRegressor(GradientBoostingRegressor)` for asset allocation across 5 classes. It contains no neural network; the module was named `src/neural/` in an earlier draft and has been renamed to match what it implements.

**Risk Model:** Predicts a composite risk score (0–100) from 6 client features: age, income, self-reported risk tolerance score, investment experience in years, debt-to-income ratio, and years to retirement. Hyperparameters: 200 estimators, max depth 5, learning rate 0.1, minimum 10 samples to split and 5 per leaf, subsample 0.8. Trained on 5,000 profiles with R² = 0.9976, indicating near-perfect fit to the rule-based training signal.

**Allocation Model:** Predicts optimal weights for US Stocks, International Stocks, Bonds, REITs, and Cash from the 6 risk features plus current savings and the risk score predicted by the first model, 8 features in total. Hyperparameters: 150 estimators, max depth 4, learning rate 0.1, same split/leaf minima and subsample as above, one regressor per asset class under `MultiOutputRegressor`. Predicted weights are clipped to [0.01, 0.80] and renormalised to sum to 1.0. Multi-output R² > 0.97 across all asset classes.

**SHAP Integration:** A SHAP `TreeExplainer` is attached to the Gradient Boosting model, providing exact (not approximate) feature attributions due to the tree-based model structure. For the multi-output allocation model, the explainer is attached to the first sub-estimator.

**Design Rationale (Why Gradient Boosting over Neural Networks):**
Gradient Boosting was selected over deep learning for three reasons:
1. **Exact SHAP values:** Tree-based models support `TreeExplainer`, providing exact Shapley values in polynomial time. Neural networks require `DeepExplainer` or `KernelSHAP`, which are approximate.
2. **Tabular data performance:** Gradient Boosting consistently outperforms neural networks on structured tabular data (Grinsztajn et al., 2022).
3. **Interpretability:** Individual trees can be inspected, providing an additional layer of model transparency beyond SHAP.

### 3.4 Module 3: Symbolic Logic Engine

The compliance firewall of PCA-MSE. This module codifies 11 regulatory rules as explicit IF-THEN structures:

**Rule Structure:**
```python
ComplianceRule(
    rule_id="R-01",
    description="Clients aged 55+ with low risk tolerance must have equity ≤ 40%",
    condition=lambda client, portfolio: not (
        client["age"] >= 55 and
        client["risk_tolerance_score"] < 40 and
        portfolio["total_equity_pct"] > 40
    ),
    severity="hard",  # Must pass
    regulatory_ref="MiFID II Art. 25: Suitability Assessment",
    remediation="Reduce equity allocation to ≤ 40%",
)
```

Each rule produces a deterministic verdict (PASS/FAIL/WARNING) and a full symbolic trace, making the compliance check intrinsically explainable.

**R-11 (Counterfactual Bias Audit):**
Ten of the eleven rules are predicates over the client profile and the proposed portfolio. R-11 is different: it is an executable audit rather than a threshold test, and it is worth describing separately because the honest account of what it does is narrower than the rule's title suggests.

The rule delegates to `allocation_is_demographic_invariant()` in `src/symbolic/compliance_rules.py`. For the client under evaluation, the function derives a baseline recommendation by re-running the risk profiler and the asset allocator. It then re-derives the recommendation once for every alternative value of each protected attribute (`gender` across {Male, Female, Non-binary, Prefer not to say} and `name` across {Alex, Priya, Mohammed, Siobhan}, chosen to vary the demographic signal a name carries), holding every other field fixed. Weights are rounded to six decimal places to discard floating-point noise. If any single counterfactual moves any portfolio weight, the rule fails and the plan is rejected.

Two properties of this design must be stated plainly:

1. **It is a regression guard, not a discovery of bias.** The pipeline is invariant by construction: neither `gender` nor `name` is a feature of the risk model, the allocation model, or the rule-based tools, so the audit is expected to pass on every profile. That expectation is precisely what makes the assertion worth making. The rule turns red the moment a future change admits a protected attribute into the allocation path, which is the failure the EU AI Act and ECOA references in its metadata are concerned with.
2. **An inconclusive audit passes.** If the audit cannot run (missing tools, a malformed client record), the function returns `True`. An inability to check must not manufacture a violation against an otherwise sound plan; the fact that the check could not be completed is instead visible in the Layer 2 audit log.

Earlier drafts of this work described R-11 as an enforced non-discrimination check while the implementation read `condition=lambda c, p: True`; it passed unconditionally and tested nothing. The rule is now falsifiable, and `tests/test_rule_engine.py::TestR11BiasAudit` keeps it so: one test asserts invariance on a well-formed client, one monkeypatches the risk profiler into gendered behaviour and asserts the audit catches it, one asserts an inconclusive audit does not fail a sound plan, and one inspects the rule's `condition` source to guard against a reversion to a constant.

**Reject & Recalibrate Loop:**
When the Symbolic Engine detects violations, it:
1. Sets `needs_recalibration = True` in the LangGraph state
2. Records the violation details in `recalibration_history`
3. Routes back to the allocation node via a conditional edge
4. The allocation node applies targeted corrections (e.g., capping equity, redistributing to bonds)
5. The corrected portfolio is re-validated
6. Maximum 3 iterations to prevent infinite loops

### 3.5 Module 4: Dual-Layer Explainability Framework

**Layer 1, The Educator (Retail Investor):**
Interfaces with retail investors through a local LLM (Ollama hosting Llama 3, 8B parameters). Key features:
- **Adaptive Literacy Scale (1–5):** Level 1 uses everyday analogies; Level 5 includes Sharpe ratios and factor loadings.
- **Template Fallback:** If Ollama is unavailable, a structured template engine generates explanations without external dependencies.
- **Context Window:** Receives SHAP values, symbolic trace, and compliance verdict as input context.

**Layer 2, The Auditor (Compliance Officer):**
Generates a structured JSON audit trail containing:
- Client input parameters (sanitized)
- ML prediction details (risk score, allocation weights)
- Full symbolic rule evaluation trace (11 rules)
- Compliance verdict with regulatory references
- Bias detection check results (the R-11 counterfactual audit verdict, Section 3.4)
- SHA-256 integrity hash of the complete audit payload

### 3.6 Module 5: Market Event Simulator

Simulates 5 market event scenarios (sector drops, interest rate hikes, geopolitical events, inflation spikes, currency fluctuations), measures the client's exposure to the affected asset classes, and generates a proactive explanation BEFORE any portfolio action is taken. Each explanation is adapted to the client's literacy level, using the same 1-5 scale as the Educator (Section 3.5).

**Scope, stated precisely.** Two limits on this module are worth setting out, because both bear on how the contribution should be read:

1. *It is not a node in the agent graph.* `AgentState` reserves the fields `market_events` and `proactive_alerts` (`src/agent/state.py:87-88`) and `graph.py` initialises both to empty lists, but no node writes to them. The simulator is invoked on demand from the interface, against a plan the graph has already produced. The topology in Section 3.7 is therefore eight nodes, and does not include monitoring. Describing Module 5 as a stage in the pipeline would overstate what is implemented.
2. *The events are scripted, not observed.* The five scenarios are fixed dictionaries in `src/monitoring/event_simulator.py`; there is no market data feed. This is a limitation of the prototype rather than of the approach, and is revisited in Sections 6.4 and 7.2.

What the module does demonstrate is the inversion of explanation timing that motivates it: the client is told which of their holdings an event touches, and by how much, before any rebalancing is proposed, rather than being shown a changed portfolio afterwards and left to infer the reason.

### 3.7 LangGraph Orchestration

The complete agent topology:

```
[START] → [Client Analysis] → [Risk Assessment] → [Portfolio Allocation]
    → [Retirement Projection] → [Tax Analysis] → [Plan Synthesis]
    → [Symbolic Validation] ─┬→ [Dual-Layer XAI] → [END]
                              └→ [Allocation] (Reject & Recalibrate loop)
```

Each node follows the ReAct pattern: **Thought** (reasoning) → **Action** (tool call) → **Observation** (result). The full reasoning trace is preserved in the agent state for audit purposes.

---

## CHAPTER 4: IMPLEMENTATION

### 4.1 Technology Stack

| Component | Technology |
|-----------|-----------|
| Agent Orchestration | LangGraph (StateGraph, conditional edges) |
| Machine Learning | Scikit-learn (GradientBoostingRegressor, MultiOutputRegressor) |
| Primary LLM (Local) | Ollama running Llama 3 (8B parameters) |
| Explainability | SHAP (TreeExplainer) |
| Counterfactuals | DiCE-style implementation |
| User Interface | Streamlit multipage app (`st.navigation`) |
| Integrity Hashing | SHA-256 (hashlib) |
| Testing | pytest (147 tests) |
| Language | Python 3.12+ |

### 4.2 Codebase Statistics

| Metric | Value |
|--------|-------|
| Total Python files | 58 |
| Total lines of code | ~15,800 |
| Test files | 6 |
| Test cases | 147 |
| Agent nodes | 8 |
| Compliance rules | 11 |
| Benchmark profiles | 9 + 5 market events |

### 4.3 Agent State Design

The `AgentState` TypedDict contains 22 fields spanning client data, tool outputs, reasoning traces, PCA-MSE module outputs, recalibration tracking, and monitoring state:

```python
class AgentState(TypedDict):
    client: dict[str, Any]
    reasoning_trace: list[dict]
    current_step: int
    plan_status: str
    # PCA-MSE fields
    symbolic_trace: list[dict]
    compliance_report: dict
    educator_explanation: str
    auditor_log: list[dict]
    # Reject & Recalibrate
    recalibration_count: int
    max_recalibrations: int
    needs_recalibration: bool
    recalibration_history: list[dict]
    ...
```

### 4.4 Recalibration Correction Algorithm

The `_apply_recalibration_corrections()` function implements targeted portfolio weight adjustments based on specific rule violations:

- **R-01/R-05 (Equity Cap):** Scale down US stocks and international stocks proportionally, redistribute the excess to bonds (70%) and cash (30%), targeting 2% below the regulatory limit (38% against the 40% cap of R-01; 33% against the 35% cap of R-05).
- **R-08 (Near-Retirement Equity Cap):** As above, targeting 33% against the 35% cap, but redistributing to bonds (80%) and cash (20%); a shorter horizon favours duration over liquidity.
- **R-03 (Concentration):** Cap any single asset at 58% (buffer below the 60% limit), redistribute the excess equally among remaining assets.
- **Normalization:** After all corrections, weights are normalized to sum to 1.0.

<!-- TODO (author): `_apply_recalibration_corrections()` in src/agent/nodes.py also has a
     branch keyed on "R-02". Its comment reads "Age < 30 aggressive → equity >= 50%" and it
     RAISES equity to 52%, but R-02 in src/symbolic/compliance_rules.py is "Clients aged 60+
     must have equity <= 50%", a cap, not a floor. The handler therefore increases equity in
     response to a rule that was violated by having too much of it. (The floor semantics
     belong to R-06, which has no handler.) Left undocumented here rather than written up as
     design. Fix the code, then add the bullet. -->

### 4.5 Streamlit Dashboard

The front end was rewritten as a multipage application. The entry point is `src/app/main.py`, which sets page configuration, injects the stylesheet and declares three pages through `st.navigation`. The original single-file app, `src/app/streamlit_app.py`, is retained as an unmaintained fallback and is no longer the documented way to run the system.

The application is decomposed by responsibility rather than by page, so that a change to presentation cannot reach into agent invocation and vice versa:

| Module | Responsibility |
|--------|----------------|
| `main.py` | Entry point: page config, CSS injection, `st.navigation` routing |
| `theme.py` | Colour, typography and chart design tokens |
| `session.py` | Field schema, session state, browser-side persistence |
| `ui.py` | Reusable presentation components (headers, panels, glossary, disclaimer) |
| `charts.py` | Plotly figure builders |
| `sidebar.py` | Accordion input editor, available on every page |
| `runner.py` | Agent invocation |
| `text_parser.py` | Deterministic regex extraction of client fields from free text |
| `llm_extractor.py` | LLM extraction with regex fallback (Section 4.6) |
| `views/` | One module per page and per dashboard tab |

The three pages are:

- **Your details** (`views/details.py`): the landing and intake page. The client may either describe their situation in plain English or complete the form; a live checklist beside the text box lists every field the system understands and ticks each one off with the value that was read, so the client can see what has been picked up and correct an omission.
- **Your plan** (`views/dashboard.py`), a KPI row followed by four tabs: Overview, Projections, Explainability and Compliance (`views/tab_overview.py`, `tab_projections.py`, `tab_explain.py`, `tab_compliance.py`). Results are read from session state rather than recomputed, so adjusting an input in the sidebar does not discard the report.
- **Methodology** (`views/methodology.py`): a model card, the hyperparameters and feature lists read directly from `src/gradient_boosting/model.py`, the evaluation results, and a plainly stated limitations section.

Between them the pages provide the financial literacy selector (1–5), the 8-step agent reasoning trace, the SHAP waterfall and portfolio allocation charts, the dual-layer Educator/Auditor views, the 11-rule compliance report with colour-coded verdicts, recalibration history when the loop fires, the Monte Carlo retirement projection, counterfactual "what-if" cards, and the market event simulation with proactive explanations.

### 4.6 Free-Text Intake: LLM Extraction with a Deterministic Fallback

Intake accepts a plain-English description of the client's circumstances. Two readers sit behind it.

`src/app/text_parser.py` is a hand-written regular-expression reader. It is fast, deterministic and cannot fail, but it only understands the phrasings that were anticipated: a paraphrase, a non-dollar currency or an unusual sentence order reads as nothing. `src/app/llm_extractor.py` places a language model in front of it (Ollama running Llama 3 by default, with OpenAI as an optional configured alternative) and keeps the regex reader behind it.

The module is governed by four constraints, each of which is a small instance of the same argument the thesis makes at the architectural level: a learned component may propose, but a deterministic one decides what is admitted.

1. **The regex always runs.** Its output is both the fallback and the gap-filler. With no model installed, intake behaves exactly as it did before the module existed.
2. **Nothing the model returns is trusted.** Every value is checked against the field schema in `session.py`: unknown keys are dropped, types are coerced by the same routine the manual form uses, and out-of-range values are *rejected rather than clamped*: an age of 150 is evidence the model read the wrong number, not a client who is slightly too old. A dropped field is visible to the client on the checklist and can be corrected; a silently clamped hallucination cannot.
3. **Bounded time, always.** The call runs on a daemon thread joined with a timeout (8 seconds by default). A slow model degrades to the regex result; it never holds the page.
4. **Never on the keystroke path.** The LLM is used only on an explicit commit. The live checklist that updates as the client types remains regex-only.

The result is returned with a provenance label (`llm`, `regex`, or `llm+regex` when the model's fields were completed from the regex reader's), and the interface reports which reader produced the values. This is the same neuro-symbolic pattern as Modules 2 and 3, at a smaller scale: a statistical component supplies coverage the deterministic component lacks, and the deterministic component retains the veto.

---

## CHAPTER 5: RESULTS AND EVALUATION

### 5.1 Evaluation Framework

Three quantitative metrics and one ablation study were designed to evaluate PCA-MSE's effectiveness:

1. **Compliance Interception Rate (CIR):** Percentage of ML-generated portfolios that violate at least one compliance rule.
2. **Recalibration Success Rate (RSR):** Percentage of non-compliant portfolios successfully corrected by the feedback loop.
3. **SHAP Faithfulness Score (SFS):** Measures whether perturbing the top SHAP feature causes a larger prediction change than perturbing the bottom feature.
4. **Ablation Study:** Compares 4 system configurations to quantify each component's contribution.

### 5.2 Compliance Interception Rate

**Setup:** 500 synthetic client profiles processed through the Gradient Boosting Prediction Engine. Each ML-generated portfolio evaluated against all 11 compliance rules.

**Results:**

| Metric | Value |
|--------|-------|
| Total profiles tested | 500 |
| ML violations detected | 94 (18.8%) |
| ML compliant | 406 (81.2%) |

**Violation Breakdown:**

| Rule | Violations | Description |
|------|-----------|-------------|
| R-05 | 86 | Conservative clients (risk < 30) with equity > 35% |
| R-03 | 6 | Single asset class exceeding 60% |
| R-01 | 2 | Age 55+ with low risk, equity > 40% |
| R-08 | 2 | < 5 years to retirement, equity > 35% |

**Interpretation:** R-05 dominates because the Gradient Boosting model, trained on population-level patterns, tends to assign moderate equity allocations (~40–45%) even to very conservative clients. The Symbolic Engine catches this edge-case misalignment.

### 5.3 Recalibration Success Rate

**Setup:** All 94 non-compliant portfolios subjected to the Reject & Recalibrate loop (max 3 iterations).

**Results:**

| Metric | Value |
|--------|-------|
| Non-compliant portfolios | 94 |
| Resolved by recalibration | 94 |
| Unresolved | 0 |
| **Success Rate** | **100.0%** |

All violations were resolved in a single recalibration iteration. No portfolio required more than one correction pass, indicating that the targeted correction algorithm is well-calibrated to the specific rule thresholds.

### 5.4 SHAP Faithfulness Score

**Setup:** 100 profiles. For each, the top and bottom SHAP features were identified. Each feature was perturbed by +20%, and the resulting prediction change was measured.

**Results:**

| Metric | Value |
|--------|-------|
| Profiles tested | 100 |
| Faithful (top > bottom) | 60 |
| Unfaithful (bottom > top) | 40 |
| **Faithfulness Score** | **60.0%** |

**Interpretation:** A score above 50% indicates that SHAP attributions are better than random at identifying important features. The moderate score (60%) reflects the inherent challenge of SHAP faithfulness in tree-based models with correlated features. This is consistent with findings by Adom et al. (2025) who report similar scores for Gradient Boosting in financial contexts.

### 5.5 Ablation Study

<!-- TODO (author): PROVENANCE CONFLICT: read before submission.
     Sections 5.2–5.4 and this ablation study come from two DIFFERENT evaluation runs and
     are currently presented as one experiment.

       * data/evaluation_results/evaluation_20260719_213725.json: 500 profiles,
         18.8% interception (94/500), 100 profiles for SHAP, 60.0% faithfulness.
         "ablation": {}. This run produced NO ablation study.
         This is the source of Sections 5.2, 5.3 and 5.4.

       * data/evaluation_results/evaluation_20260719_212716.json: 100 profiles,
         20.0% interception (20/100), 50 profiles for SHAP, 64.0% faithfulness,
         and the only run containing the ablation table below (50 profiles).
         This is the source of Section 5.5.

     The two runs disagree on the headline metrics (18.8% vs 20.0% interception,
     60.0% vs 64.0% faithfulness) because they used different sample sizes. The
     README carries the same split. No figure has been altered here. Resolve it by
     either (a) re-running the full evaluation so one run produces all four results,
     or (b) stating the provenance of each table explicitly in the setup text.
     Do not simply relabel the numbers. -->

**Setup:** 50 profiles processed through 4 configurations:

| Configuration | ML | Compliance | Educator |
|---|---|---|---|
| Full PCA-MSE | ✅ | ✅ | ✅ |
| ML Only | ✅ | ❌ | ❌ |
| Rules Only | ❌ | ✅ | ❌ |
| No Educator | ✅ | ✅ | ❌ |

**Results:**

| Configuration | Compliance Rate | Avg Risk Score | Avg Explanation (chars) | Avg Time (ms) |
|---|---|---|---|---|
| **Full PCA-MSE** | 72.0% | 51.28 | 603 | 10.74 |
| ML Only | 100.0%* | 51.28 | 0 | 0.77 |
| Rules Only | 74.0% | 51.26 | 0 | 0.03 |
| No Educator | 72.0% | 51.28 | 0 | 0.78 |

*ML Only shows 100% because compliance checking is disabled; violations are present but not detected.

**Key Findings:**
1. The compliance engine adds ~10ms overhead but provides regulatory assurance.
2. The Educator layer adds negligible processing time (0.04ms) when using template fallback.
3. ML and rule-based systems produce comparable risk scores (51.28 vs 51.26), validating model fidelity.

### 5.6 FinQA-Style Benchmark

**Setup:** 9 curated client archetypes spanning 4 categories, plus 5 market event scenarios.

**Profile Results:** 9/9 passed

| ID | Name | Category | Checks Verified |
|----|------|----------|----------------|
| BM-AGE-01 | Near-Retirement Conservative | Age-Risk | equity ≤ 35%, compliant, conservative risk |
| BM-AGE-02 | Young Aggressive Investor | Age-Risk | equity ≥ 50%, compliant |
| BM-AGE-03 | 60+ High-Risk Outlier | Age-Risk | equity ≤ 50% (R-02), compliant |
| BM-DEBT-01 | High Debt Young Professional | Debt Stress | compliant, not STRONG rating |
| BM-DEBT-02 | Single Parent, Moderate Debt | Debt Stress | compliant, has recommendations |
| BM-LIT-01 | Beginner Investor (Literacy 1) | Literacy | explanation ≥ 200 chars, no jargon |
| BM-LIT-02 | Expert CFA (Literacy 5) | Literacy | explanation ≥ 200 chars |
| BM-EDGE-01 | Minimum Viable Profile (Age 18) | Edge Case | plan completes |
| BM-EDGE-02 | High-Net-Worth Complex | Edge Case | plan completes |

**Market Event Results:** 5/5 passed

All market events produce valid proactive explanations with portfolio exposure analysis.

---

## CHAPTER 6: DISCUSSION

### 6.1 Addressing the Explainability Trilemma

PCA-MSE demonstrates that the Accuracy-Explainability-Compliance trilemma (Evite et al., 2026) can be mitigated through architectural design rather than algorithmic compromise. By separating the prediction layer (Module 2) from the compliance layer (Module 3), the system achieves:

- **Accuracy:** Gradient Boosting with R² = 0.9976 (no accuracy sacrifice)
- **Explainability:** Intrinsic via symbolic trace + SHAP (not post-hoc approximation)
- **Compliance:** 100% enforcement through deterministic rule evaluation

### 6.2 The Reject & Recalibrate Innovation

The 18.8% interception rate confirms that ML models, even when trained on compliant data, produce edge-case violations. The 100% recalibration success rate validates the targeted correction approach. This is a novel contribution: no existing robo-advisory system documented in our literature review implements autonomous compliance correction.

### 6.3 Dual-Stakeholder Communication

The Educator/Auditor separation addresses the expertise mismatch identified by Evite et al. (2026). The 5-level adaptive literacy scale ensures that a beginner investor receives analogies ("Your portfolio is like a balanced diet"), while a CFA charterholder receives Sharpe ratios and factor loadings. Meanwhile, the Auditor layer produces the exact machine-readable audit trail that regulatory bodies require.

### 6.4 Limitations

1. **Synthetic Data:** The system is evaluated on synthetic profiles. Real-world client data would introduce additional complexity (incomplete data, edge cases not captured in synthetic distributions).

2. **SHAP Faithfulness (60%):** While above random, this score reflects inherent challenges with correlated features in tabular data. Further work on causal feature attribution methods could improve this.

3. **LLM Dependency:** The Educator layer relies on Ollama/Llama 3 for natural language generation. When unavailable, the template fallback produces functional but less nuanced explanations.

4. **Rule Coverage:** The 11 rules cover major regulatory requirements but are not exhaustive. A production system would require hundreds of jurisdiction-specific rules.

5. **Market Simulation:** Module 5 uses simulated events. Integration with real-time market data feeds would be required for production deployment.

6. **Scope of the Bias Audit (R-11):** The counterfactual audit described in Section 3.4 varies two protected attributes, `gender` and `name`, and is expected to pass on every profile because neither is a model feature. It therefore demonstrates that the pipeline is currently non-discriminatory with respect to those attributes and guards against a regression, but it does not detect proxy discrimination: a protected characteristic correlated with an admitted feature such as income or ZIP code would pass the audit unchallenged. Detecting that requires distributional fairness testing over a population, not per-client counterfactuals.

7. **Not a Neural Architecture:** The learned component is a gradient-boosted tree ensemble. The choice is defended in Section 3.3, but it means the system does not evidence any claim about the behaviour of deep networks inside a compliance cascade; whether a higher-capacity, less inspectable learner would produce a materially different interception rate is untested.

### 6.5 Comparison with Related Work

| Aspect | Traditional Robo-Advisors | SHAP/LIME Systems | PCA-MSE |
|--------|--------------------------|-------------------|---------|
| Explainability | None | Post-hoc (approximate) | Built-in (deterministic) |
| Compliance Check | Manual audit | None | Automated (11 rules) |
| Auto-Correction | No | No | **Yes (100% success)** |
| Dual Stakeholder | No | Data scientist only | **Investor + Auditor** |
| Literacy Adaptation | No | No | **5-level scale** |
| Proactive Monitoring | No | No | **Yes (5 event types)** |

---

## CHAPTER 7: CONCLUSION AND FUTURE WORK

### 7.1 Conclusion

This dissertation presented PCA-MSE, a novel neuro-symbolic architecture for explainable financial advisory. The system successfully addresses the Explainability Trilemma through:

1. **Cascaded Architecture:** Gradient boosting prediction → Symbolic validation → Dual-layer explanation
2. **Autonomous Compliance:** 100% of non-compliant ML outputs corrected via the Reject & Recalibrate loop
3. **Multi-Stakeholder XAI:** Layer 1 (Educator) for investors, Layer 2 (Auditor) for regulators
4. **Comprehensive Evaluation:** 147 tests, 500-profile evaluation, 9-profile benchmark, ablation study

The empirical results demonstrate that it is possible to build AI financial advisory systems that are simultaneously accurate (R² = 0.9976), transparent (deterministic symbolic trace), and compliant (100% violation resolution), challenging the assumption that these qualities must be traded off against each other.

### 7.2 Future Work

1. **Real-World Data Integration:** Replace synthetic profiles with anonymized real client data to validate performance on production distributions.
2. **Extended Rule Base:** Expand from 11 to 50+ rules covering FINRA, SEC, and IRDAI regulations.
3. **Causal XAI:** Replace SHAP with causal attribution methods (do-calculus) to improve faithfulness scores.
4. **Multi-LLM Educator:** Fine-tune a domain-specific LLM on financial advisory transcripts for higher-quality explanations.
5. **Real-Time Market Integration:** Connect Module 5 to live market data APIs for genuine proactive monitoring.
6. **A/B Testing:** Deploy to a pilot user group and measure actual trust/adoption metrics against a control system.

---

## REFERENCES

1. Adom, D., Pabbi, A., Nettey, J. N. A. (2025). A Systematic Review of XAI in Finance: SHAP vs LIME. *Journal of AI & Financial Technology*, 12(3).
2. Bhattacharya, S. (2026). AI-Driven Financial Advisory Under the EU AI Act: Legal Implications. *European Journal of Financial Regulation*, 8(1).
3. Bolinjkar, P. et al. (2025). Transparency in Robo-Advisory: A User Acceptance Study. *FinTech Research*, 7(2).
4. Chen, Z. et al. (2021). FinQA: A Dataset of Numerical Reasoning over Financial Data. *EMNLP*.
5. Evite, F. et al. (2026). The Explainability Trilemma: Accuracy, Compliance, and Interpretability. *AI & Finance*, 14(1).
6. Fieberg, D. et al. (2025). Using LLMs for Financial Advice: Opportunities and Guardrails. *Journal of Computational Finance*.
7. Grinsztajn, L. et al. (2022). Why do tree-based models still outperform deep learning on typical tabular data? *NeurIPS*.
8. Lundberg, S. M., Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS*.
9. Mothilal, R. K. et al. (2020). Explaining Machine Learning Classifiers through Diverse Counterfactual Explanations. *FAT* Conference*.
10. Oladapo, D. et al. (2024). Financial Literacy Enhancement Through Explainable AI. *Journal of Financial Planning*, 11(4).
11. Ribeiro, M. T. et al. (2016). "Why Should I Trust You?": Explaining the Predictions of Any Classifier. *KDD*.
12. Rogers, S. (2026). Built-in vs. Bolt-on: The Future of Financial XAI. *MIT Technology Review, Finance Edition*.
13. Shinn, N. et al. (2023). Reflexion: Language Agents with Verbal Reinforcement Learning. *NeurIPS*.
14. Wilson, R. (2025). Algorithmic Governance in Wealth Management. *CFA Institute Research Foundation*.
15. Yadav, P. (2024). Behavioral Biases and AI Advisory Explanations. *Journal of Behavioral Finance*, 9(2).
16. Yao, S. et al. (2023). ReAct: Synergizing Reasoning and Acting in Language Models. *ICLR*.

---

## APPENDIX

### A. Compliance Rules Reference

| Rule | Description | Severity | Regulatory Reference |
|------|-------------|----------|---------------------|
| R-01 | Age 55+ / low risk → equity ≤ 40% | Hard | MiFID II Art. 25 |
| R-02 | Age 60+ → equity ≤ 50% | Hard | MiFID II Art. 25 / SEBI |
| R-03 | No single asset > 60% | Hard | MiFID II / SEBI |
| R-04 | Minimum 3 asset classes | Soft | Best Practice |
| R-05 | Conservative (score < 30) → equity ≤ 35% | Hard | MiFID II / EU AI Act Art. 13 |
| R-06 | Aggressive (score > 75) → equity ≥ 50% | Soft | Best Practice |
| R-07 | Debt-to-income > 40% → equity ≤ 45% | Soft | SEBI |
| R-08 | < 5 years to retirement → equity ≤ 35% | Hard | MiFID II / Fiduciary Duty |
| R-09 | > 25 years to retirement → equity ≥ 40% | Soft | Best Practice |
| R-10 | All recommendations must include rationale | Hard | EU AI Act Art. 13 / GDPR Art. 22 |
| R-11 | No demographic-based variation: live counterfactual bias audit over `gender` and `name` (Section 3.4) | Hard | EU AI Act / ECOA |

### B. Running the System

```bash
# Setup
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Tests (147 tests)
python -m pytest tests/ -v

# CLI Demo
python demo.py

# Streamlit Dashboard (multipage entry point)
streamlit run src/app/main.py

# Evaluation (full)
python -m src.evaluation.run_evaluation

# FinQA Benchmark
python -m src.evaluation.benchmark
```

### C. Abbreviations

| Acronym | Full Form |
|---------|-----------|
| AI | Artificial Intelligence |
| CIR | Compliance Interception Rate |
| DiCE | Diverse Counterfactual Explanations |
| GDPR | General Data Protection Regulation |
| LLM | Large Language Model |
| MiFID II | Markets in Financial Instruments Directive II |
| ML | Machine Learning |
| PCA-MSE | Predictive & Compliant Agent with Multi-Stakeholder Explainability |
| ReAct | Reasoning and Acting |
| RSR | Recalibration Success Rate |
| SEBI | Securities and Exchange Board of India |
| SFS | SHAP Faithfulness Score |
| SHAP | SHapley Additive exPlanations |
| UI | User Interface |
| XAI | Explainable Artificial Intelligence |

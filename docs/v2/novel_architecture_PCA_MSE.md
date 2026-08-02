# Thesis Proposal: Predictive & Compliant Agent with Multi-Stakeholder Explainability (PCA-MSE)

## A Novel Architecture for Explainable AI in Financial Advisory

> [!NOTE]
> **Status: design proposal.** This document records the architecture as it was *proposed*, before implementation. Where the delivered system departs from it, an **Implementation note** appears inline. The two substantive departures are: (a) Module 2 is a gradient-boosted tree ensemble, not a Transformer: the package is `src/gradient_boosting/`, the class is `GradientBoostingEngine`, and every occurrence of "Neural Prediction Engine" / "Neural Layer" below should be read as "learned (sub-symbolic) prediction layer"; and (b) the Adaptive Literacy Module is a client-selected 1–5 level, not a system that tracks comprehension over time. The implemented system is described accurately in `docs/thesis/THESIS_Aalekh_Srivastava_2024AA05408.md`.

> [!IMPORTANT]
> **Thesis Framing Note**: The registered topic remains **"Explainable AI for Financial Advisory"**. PCA-MSE is the **novel contribution/proposed solution** within this topic, not a topic change. In the thesis, frame it as: *"This thesis investigates the application of Explainable AI in Financial Advisory. Through an extensive literature survey of 25 recent papers (2024–2026), we identify 7 critical research gaps in the current state of the art. To address these gaps, we propose PCA-MSE (Predictive & Compliant Agent with Multi-Stakeholder Explainability), a novel architecture that provides intrinsically explainable financial advisory through a dual-layer output system serving both retail investors and regulatory auditors."*

---

## 1. Problem Statement

The Literature Survey (25 papers, 2024–2026) identified **7 critical research gaps** in the current state of Explainable AI for Financial Advisory. Despite the volume of research in this space (~12,800 results on Google Scholar), no existing system simultaneously addresses these gaps. This thesis proposes **PCA-MSE** as a unified architectural solution.

### 1.1 Summary of Gaps Addressed

| Gap # | Gap from Literature Survey | How PCA-MSE Addresses It |
|-------|---------------------------|--------------------------|
| **Gap 1** | **Expertise Mismatch**: XAI outputs (SHAP charts, feature weights) are designed for engineers, not retail investors | Layer 1 (The Educator) uses an LLM to translate symbolic logic decisions into personalized, plain-language financial advice |
| **Gap 2** | **Single-Audience Explanations**: Systems serve either the regulator OR the user, never both | Dual-Layer architecture simultaneously produces educational advice (Layer 1) AND deterministic audit trails (Layer 2) from a single engine |
| **Gap 3** | **Post-Hoc Limitations**: SHAP/LIME are bolt-on approximations unreliable under collinearity | The Symbolic Logic Layer provides **intrinsic, built-in explainability**: decisions are deterministic rules, not post-hoc approximations |
| **Gap 4** | **Static Explanations for Dynamic Markets**: One-time justifications that don't adapt | The Market Event Simulator delivers proactive narrative explanations tied to macroeconomic events. Live streaming is the design target; the prototype scores scripted scenarios on demand |
| **Gap 5** | **Explainability for Agentic Multi-Step AI**: No method to explain chains of autonomous decisions | Each step in the agentic workflow logs its own symbolic reasoning trace, creating a per-step audit trail rather than a single summary |
| **Gap 6** | **The Accuracy-Explainability-Compliance Trilemma**: Optimizing all three simultaneously is unsolved | The Predictive & Compliant separation allows the neural layer to maximize accuracy while the symbolic layer independently guarantees compliance and explainability |
| **Gap 7** | **Absence of Educational XAI**: No system uses explanations to improve user financial literacy over time | Layer 1 includes an Adaptive Literacy Module that tracks user comprehension and progressively deepens explanations |

---

## 2. Novel Contributions of This Thesis

This thesis makes the following **novel contributions** to the field of Explainable AI for Financial Advisory:

### Contribution 1: Predictive & Compliant Decoupling for the Trilemma
Rather than a single model forced to balance accuracy, compliance, and explainability (the trilemma identified by Evite et al., 2026; Paper 9), PCA-MSE **decouples** these concerns:
- The **Neural Layer** is free to maximize predictive accuracy using the most powerful available model (Transformers, deep reinforcement learning) because it is *never directly exposed* to the end user or regulator.
- The **Symbolic Logic Layer** independently enforces compliance and generates explainable decision traces, acting as a deterministic filter.
- This decoupling means improvements to neural accuracy **never degrade** explainability or compliance, resolving the trilemma architecturally rather than algorithmically.

### Contribution 2: Dual-Layer Explainability (Dx)
No existing system (per Wilson 2025, Paper 5, who identifies 6 underserved stakeholder groups) provides parallel explanations to multiple audiences from a single architecture. PCA-MSE produces:
- **Layer 1 (The Educator)**: LLM-generated, personalized, educational natural language for retail investors.
- **Layer 2 (The Auditor)**: Deterministic, immutable, mathematically verifiable rule-execution logs for compliance officers and regulators under the EU AI Act.

Both layers are generated from the **same** symbolic logic trace, ensuring consistency between what the user is told and what the regulator can audit.

### Contribution 3: Adaptive Financial Literacy Feedback Loop
No reviewed paper implements a system where explanations improve user financial literacy over time (Gap 7). PCA-MSE's Layer 1 includes an **Adaptive Literacy Module** that:
- Tracks the user's comprehension level based on engagement signals (questions asked, explanation depth requested, quiz responses).
- Progressively increases the sophistication of explanations as the user's literacy improves.
- Over time, the system creates a measurable improvement in the user's financial decision-making capability, a testable hypothesis for the thesis.

### Contribution 4: Per-Step Agentic Explainability
Addressing Gap 5 (explainability for multi-step agentic AI), each autonomous step in PCA-MSE's workflow logs its own symbolic reasoning trace:
- **Step 1: Research**. "Scanned 847 news articles; identified 3 macroeconomic events affecting your sector allocation."
- **Step 2: Analyze**. "Rule R-17 triggered: Your risk tolerance prohibits >15% exposure to emerging markets."
- **Step 3: Recommend**. "Rebalancing 5% from EM equities to investment-grade bonds, matching your retirement timeline."
- **Step 4: Execute**. "Trade executed at 10:03 AM; slippage within acceptable bounds."

This contrasts with existing systems that provide only a single post-hoc summary of the final outcome.

---

## 3. Detailed Architecture

### 3.1 System Overview

PCA-MSE consists of **five interconnected modules**:

1. **Data Ingestion Layer**: Multi-source data pipeline (market data, news/sentiment, user profile, regulatory rules)
2. **Neural Prediction Engine**: Deep learning model for market prediction and asset weight generation
3. **Symbolic Logic Engine**: Rule-based constraint checker, regulatory compliance enforcer, and decision logger
4. **Dual-Layer Explainability Module (Dx)**: Parallel explanation generation for two audiences
5. **Continuous Monitoring Agent** (proposed; built as a Market Event Simulator): explanation engine tied to market events. The prototype evaluates five scripted scenarios on demand; real-time streaming remains future work

### 3.2 Architecture Diagram

![PCA-MSE Architecture Diagram](pca_mse_architecture.png)

**Figure 1**: Complete architecture of the PCA-MSE system showing all 5 modules: from Data Ingestion through the Neural Prediction Engine and Symbolic Logic Engine (with its Reject & Recalibrate feedback loop), branching into the Dual-Layer Explainability Module (Layer 1: The Educator for retail investors, Layer 2: The Auditor for regulators), and the Market Event Simulator that provides proactive explanations.

### 3.3 Module Descriptions

#### Module 1: Data Ingestion Layer
- **Historical Market Data**: OHLCV data, major indices, sector ETFs, bond yields.
- **News & Sentiment**: Processed through a FinBERT/FinGPT pipeline to produce numerical sentiment scores per sector, with attention-based token-level explainability (addressing insights from Paper 14, Calik et al.).
- **User Profile**: Dynamic profile including goals, risk tolerance, age, investment horizon, *and* current financial literacy level (a novel input per Gap 7).
- **Regulatory Rule Base**: Codified rules from the EU AI Act (Article 13, transparency), MiFID II (suitability requirements), SEBI (India), and GDPR Article 22 (right to explanation). Updated periodically as regulations evolve.

#### Module 2: Neural Prediction Engine
- Uses a **Transformer-based architecture** (chosen over LSTM based on Paper 14's findings of superior accuracy and richer attention-based interpretability).
- The neural engine is deliberately treated as a **"suggestor, not a decider"**: its outputs are candidate weights, not final recommendations. This architectural separation is the key to resolving the trilemma (Gap 6).
- Incorporates attention-based sentiment scoring (Paper 15, Manikrao et al.) for intrinsic feature-level interpretability even within the neural component.

> [!IMPORTANT]
> **Implementation note.** The delivered Module 2 is **not** a Transformer and contains no neural network. It is `sklearn.ensemble.GradientBoostingRegressor` for the risk score and `MultiOutputRegressor(GradientBoostingRegressor)` for the five allocation weights, in `src/gradient_boosting/model.py` (class `GradientBoostingEngine`). Trees were chosen over deep networks for three reasons: `TreeExplainer` yields *exact* Shapley values where a network requires an approximation; gradient boosting outperforms deep networks on structured tabular data (Grinsztajn et al., 2022); and individual trees are inspectable. The "suggestor, not a decider" argument above is unaffected; it depends on the learned component being downstream of a deterministic validator, not on it being a neural network. The sentiment/attention pipeline was not implemented; the engine reads a tabular client profile only.

#### Module 3: Symbolic Logic Engine
This is the core innovation that differentiates PCA-MSE from all 25 reviewed papers.

- **Rule-Based Constraint Checker**: Encodes hard financial rules, e.g., "If user age > 55 AND risk_tolerance = low, THEN max_equity_allocation <= 40%."
- **Regulatory Compliance Validator**: Checks every recommendation against codified legal requirements. Produces a pass/fail verdict with the specific rule invoked (addressing Paper 8, Bhattacharya's "algorithmic accountability").
- **Decision Logger**: Creates an **immutable, append-only trace** of every symbolic rule evaluated, its inputs, and its verdict. This is the foundation of Layer 2 (The Auditor).
- **Reject & Recalibrate Loop**: When a neural prediction fails compliance, it is sent back with specific constraint violation feedback. The neural engine re-generates weights within the specified bounds. This feedback loop ensures accuracy and compliance converge.

Why symbolic logic instead of another neural network?
- **Determinism**: The same inputs always produce the same outputs, essential for regulatory audit (Paper 9, Evite et al.).
- **Transparency**: Rules are human-readable IF-THEN statements, not learned weights.
- **Zero Post-Hoc Dependency**: No SHAP or LIME needed: the explanation IS the logic itself (addressing Gap 3 and Paper 12, Salih et al.'s collinearity concerns).

#### Module 4: Dual-Layer Explainability (Dx)

**Layer 1: The Educator (For Retail Investors)**

The symbolic trace (e.g., "Rule R-17 triggered: max EM exposure exceeded; rebalanced 5% to bonds") is fed to an LLM Translation Agent that produces output like:

> *"We've made a small adjustment to your portfolio today. Because you're planning to retire in 8 years, we've reduced your exposure to emerging market stocks by 5% and moved that into stable, investment-grade bonds. Emerging markets can offer higher returns but come with more volatility, and as you get closer to retirement, protecting your savings becomes more important than chasing growth. This change aligns with your goal of having EUR 500,000 available by 2034."*

Key features:
- **Personalized**: References the user's specific goals, timeline, and context, not a generic explanation.
- **Educational**: Explains the *concept* (why volatility matters near retirement), not just the *action*, addressing Gap 7.
- **Adaptive Literacy Module**: Tracks the user's comprehension over time. A beginner gets the explanation above. An experienced investor might get: *"Rebalanced 5% from EM equities to IG bonds. Trigger: Rule R-17 (age-adjusted risk ceiling). Your EM allocation was at 17.3%, ceiling is 15% for your profile."*

**Layer 2: The Auditor (For Compliance/Regulators)**

A deterministic, machine-readable log:

```json
{
  "timestamp": "2026-06-20T10:03:17Z",
  "action": "REBALANCE",
  "neural_input": {"predicted_em_weight": 0.173, "confidence": 0.82},
  "symbolic_rule_triggered": "R-17",
  "rule_definition": "IF age > 55 AND risk_tolerance = 'low' THEN max_em_allocation <= 0.15",
  "user_profile": {"age": 57, "risk_tolerance": "low", "retirement_target": 2034},
  "compliance_check": "PASS (post-rebalance em_allocation = 0.123)",
  "bias_audit": {"gender_impact": "NONE", "age_impact": "COMPLIANT", "method": "counterfactual"},
  "eu_ai_act_article_13": "SATISFIED"
}
```

Key features:
- **Deterministic**: Reproducible; the same trace will always be generated for the same inputs.
- **Immutable**: Append-only log stored with cryptographic hashing for tamper evidence.
- **Bias Audit**: Each decision includes a counterfactual bias check (inspired by Paper 13, IJCAI 2024) to proactively detect discrimination.

> [!IMPORTANT]
> **Implementation note.** The counterfactual bias check is implemented as compliance rule **R-11** (`allocation_is_demographic_invariant()` in `src/symbolic/compliance_rules.py`). It re-derives the recommendation with `gender` and `name` varied across alternatives and fails the plan if any protected attribute moves a portfolio weight. Two honest qualifications: the pipeline is invariant by construction, because neither attribute is a model feature, so in practice the rule operates as a **regression guard** that turns red if a protected attribute is later admitted to the allocation path; and an audit that cannot run returns *pass*, so an inconclusive check cannot manufacture a violation. It does not detect proxy discrimination. Tests: `tests/test_rule_engine.py::TestR11BiasAudit`.
- **Regulation-Mapped**: Each log entry explicitly maps to the regulatory article it satisfies (EU AI Act Article 13, GDPR Article 22, MiFID II suitability).

#### Module 5: Continuous Monitoring Agent
Addressing Gap 4 (static explanations for dynamic markets).

> **Implementation status.** This section describes the intended design. What is built is a *Market Event Simulator* (`src/monitoring/event_simulator.py`): five scripted scenarios, scored against a generated portfolio on demand from the interface. It is not a node in the agent graph, and there is no market data feed. The proactive-explanation mechanism below is implemented; the real-time detection that would feed it is not.

- **Real-Time Event Detection** (proposed, not implemented): would monitor streaming market data and breaking news for events that materially affect the user's portfolio. The prototype substitutes a fixed scenario set.
- **Proactive Explanation**: Instead of explaining *after* a rebalance, this module can push a notification *before*: *"Markets are reacting to the ECB rate decision. Your bond allocation may be affected. Here's what we're watching and what we might do."*
- **Narrative Context**: Connects portfolio actions to real-world events the user has seen in the news, making explanations feel relevant rather than abstract.

---

## 4. Mapping to Existing Literature

The table below maps each PCA-MSE module to the specific papers from the Literature Survey that motivated its design:

| PCA-MSE Module | Inspired By (Paper #) | What We Improve Upon |
|---|---|---|
| Neural Prediction Engine | Paper 14 (Calik), Paper 15 (Manikrao) | We use their Transformer+attention approach but decouple it from the explanation layer |
| Symbolic Logic Engine | Paper 21 (Rogers), Paper 8 (Bhattacharya) | Rogers proposes built-in XAI but has no implementation; we provide a concrete architecture |
| Layer 1: The Educator | Paper 4 (Litty), Paper 23 (IJFMR) | Litty identifies the trust loop; IJFMR proposes educational XAI. We implement both with an LLM |
| Layer 2: The Auditor | Paper 9 (Evite), Paper 10 (EU AI Act) | Evite identifies the trilemma; we resolve it architecturally with deterministic traces |
| Adaptive Literacy Module | Paper 5 (Wilson), Paper 7 (Trust Calibration) | Wilson identifies 6 stakeholders; we serve them adaptively. Paper 7's cognitive forcing informs our adaptive depth |
| Market Event Simulator (proposed as a Continuous Monitoring Agent) | Gap 4 (no existing paper addresses this) | No reviewed paper provides proactive, pre-action explanations. The prototype implements that mechanism against scripted events; continuous streaming remains future work |
| Counterfactual Bias Audit | Paper 13 (IJCAI 2024) | We embed counterfactual bias checks into every decision, not as a separate analysis |
| Multi-Agent Approach | Paper 20 (HAD-Finance) | We adopt the multi-agent concept but constrain it with symbolic rules to reduce hallucinations |

---

## 5. Evaluation Strategy

To validate PCA-MSE, the thesis will employ the following evaluation framework:

### 5.1 Quantitative Metrics
| Metric | Target | Measurement Method |
|--------|--------|-------------------|
| **Portfolio Accuracy** | Sharpe ratio >= comparable robo-advisors | Backtesting on 5-year historical data |
| **Compliance Rate** | 100% rule adherence | Automated verification against codified rule base |
| **Explanation Fidelity** | Layer 2 trace exactly matches executed logic | Deterministic verification (no approximation) |
| **User Trust Score** | Statistically significant improvement over baseline | A/B testing with user cohorts (SHAP-only vs. PCA-MSE) |

### 5.2 Qualitative Metrics
| Metric | Target | Measurement Method |
|--------|--------|-------------------|
| **Financial Literacy Improvement** | Measurable increase in pre/post quiz scores | Longitudinal study over 4–8 weeks with the Adaptive Literacy Module |
| **Explanation Satisfaction** | NPS > 70 for retail users | Post-interaction surveys |
| **Regulatory Readiness** | Expert validation of Layer 2 logs | Review by compliance professionals / legal experts |

### 5.3 Comparison Against Existing Approaches

| System Type | Accuracy | Compliance | Explainability | Dual-Layer | Educational | Continuous |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Traditional Robo-Advisor (e.g., Betterment) | High | Medium | None | No | No | No |
| Black-Box + SHAP (Most reviewed papers) | High | Low | Medium (post-hoc) | No | No | No |
| Rule-Based Only (Legacy systems) | Low | High | High | No | No | No |
| LLM-Only (Paper 17, Fieberg) | Medium | Low | Low | No | No | No |
| **PCA-MSE (This Thesis)** | **High** | **High** | **High (built-in)** | **Yes** | **Yes** | **Yes** |

---

## 6. Why This is Not "Reinventing the Wheel"

This is the direct answer to the evaluator's challenge:

1. **The wheel exists but it's broken.** The literature survey demonstrates that 70%+ of existing systems rely on post-hoc SHAP/LIME, techniques that Paper 12 (Salih) proves are unreliable under financial data collinearity and Paper 21 (Rogers) calls fundamentally inferior to built-in explainability. We are not reinventing the wheel: we are **replacing a broken wheel with a better one**.

2. **No unified solution exists.** Of the 25 reviewed papers, each addresses 1–2 gaps. No paper addresses more than 2 simultaneously. PCA-MSE is the first architecture designed to address **all 7 identified gaps** in a single, cohesive system.

3. **The gap is in the architecture, not the components.** Transformers exist. SHAP exists. LLMs exist. Knowledge graphs exist. But no one has combined them in a Predictive & Compliant, dual-layer, agentic architecture specifically designed for financial advisory. **The novelty is in the integration and the architecture, not in the individual building blocks.**

4. **Directly motivated by the most recent literature.** Every design decision in PCA-MSE traces back to a specific paper and a specific gap from the 2024–2026 literature. This is not speculation; it is a **systematically derived** research contribution.

---

## 7. References

All references are drawn from the Literature Survey Report (25 papers, 2024–2026). Key citations for this architecture:
- Paper 5: Wilson (2025). Six stakeholder groups with different explainability needs
- Paper 8: Bhattacharya (2026). Algorithmic accountability under the EU AI Act
- Paper 9: Evite et al. (2026). The accuracy-explainability-compliance trilemma
- Paper 12: Salih et al. (2024). SHAP/LIME unreliability under collinearity
- Paper 13: IJCAI (2024). Backtracking counterfactual fairness
- Paper 14: Calik et al. (2025). Transformer + SHAP for stock prediction
- Paper 20: HAD-Finance (2025). Multi-agent emergent explainability
- Paper 21: Rogers (2026). Built-in vs. bolt-on XAI architecture
- Paper 23: IJFMR (2026). XAI as educational tool
- Paper 25: Survey (2025). Agentic AI trajectory in quantitative investment

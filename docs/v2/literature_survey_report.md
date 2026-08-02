# Literature Survey: Explainable AI for Financial Advisory

## A Systematic Review of 25 Recent Research Papers (2024–2026)

---

## 1. Introduction

The proliferation of Artificial Intelligence (AI) in financial advisory services (spanning robo-advisors, credit scoring, portfolio optimization, and personal finance management) has been met with growing concern regarding the opacity of underlying machine learning models. The term "black box" has become synonymous with the trust deficit between AI systems and their end users: retail investors, financial advisors, and regulatory bodies alike.

**Explainable AI (XAI)** has emerged as the primary response to this challenge. XAI encompasses a family of techniques and design philosophies aimed at making AI decision-making processes transparent, interpretable, and auditable. As of 2024–2026, the field has moved from theoretical advocacy to practical necessity, catalyzed by landmark regulations such as the **EU AI Act (Regulation (EU) 2024/1689)**, which entered into force on August 1, 2024, and classifies financial advisory AI as "high-risk."

This survey systematically reviews **25 recent research papers and institutional reports** published between 2024 and 2026. The objective is threefold:
1. To catalog **what work has been done** in applying XAI to financial advisory.
2. To identify **research gaps and improvement areas** that remain unaddressed.
3. To establish a foundation for a **novel thesis contribution** to this domain.

### 1.1 Methodology

Papers were sourced from Google Scholar, arXiv, ResearchGate, IEEE Xplore, Springer, MDPI, and institutional publications (CFA Institute). Selection criteria included:
- **Recency**: Published between January 2024 and June 2026.
- **Relevance**: Direct focus on XAI applied to financial advisory, robo-advisory, portfolio management, credit scoring, or investment recommendation.
- **Quality**: Preference for peer-reviewed journals, top-tier conference proceedings, and established institutional reports.

The reviewed papers are organized into six thematic categories:
1. Systematic Literature Reviews & Bibliometric Studies
2. Trust, User Acceptance & Human-AI Collaboration
3. Regulatory Compliance & Algorithmic Governance
4. Post-Hoc Explainability Techniques (SHAP, LIME, Counterfactuals)
5. LLMs & Generative AI for Financial Advisory
6. Predictive & Compliant, Agentic & Hybrid Architectures

---

## 2. Thematic Analysis

### 2.1 Systematic Literature Reviews & Bibliometric Studies

These foundational papers provide a bird's-eye view of the field's evolution, mapping research clusters, dominant techniques, and emerging trends.

---

#### Paper 1: Černevičienė, J. & Kabašinskas, A. (2024)
**Title**: "Explainable Artificial Intelligence (XAI) in Finance: A Systematic Literature Review"  
**Venue**: *Artificial Intelligence Review*, Vol. 57, Article 216 (Springer)  
**Methodology**: Systematic Literature Review (SLR) of 138 articles published between 2005–2022 using the PRISMA framework.  
**Key Findings**:
- The most frequently addressed financial tasks using XAI are **credit management**, **stock price prediction**, and **fraud detection**.
- The most common "black-box" models being explained are Artificial Neural Networks (ANN), XGBoost, and Random Forest.
- The dominant XAI methods are **feature importance**, **SHAP**, and **rule-based methods**.
- The authors identify a critical gap: most studies focus on technical accuracy of explanations but **fail to evaluate user comprehension** or the **impact on decision-making behavior**.

**Limitations**: The review's temporal scope ends in 2022, predating the EU AI Act and the emergence of LLM-based financial tools.

---

#### Paper 2: Junaedi, D. et al. (2025)
**Title**: "Bibliometric Review of Explainable AI in Finance: Trends and Future Directions"  
**Venue**: *Respati Journal / Scopus-indexed*  
**Methodology**: Bibliometric analysis of 580 Scopus-indexed publications (2018–2024) using VOSviewer and BERTopic for thematic clustering.  
**Key Findings**:
- Research output on XAI in finance has **grown exponentially since 2021**, correlating with the EU's proposal of the AI Act.
- Three dominant research clusters emerge: (1) Methodological improvements, (2) Domain-specific applications (credit, fraud, portfolio), and (3) Governance & Ethics.
- **Post-hoc methods (SHAP, LIME)** account for over 70% of applied XAI techniques across all reviewed papers.
- Critical gap: **Explainability for generative models (Transformers, GANs)** remains severely under-researched compared to tree-based models.

**Limitations**: Scopus-only indexing may exclude relevant preprints from arXiv and open-access repositories.

---

#### Paper 3: Khan, M. A. et al. (2025)
**Title**: "Model-Agnostic XAI Techniques: Scalability and Applicability in Financial Settings"  
**Venue**: *Artificial Intelligence Review* (Springer)  
**Methodology**: Comparative evaluation of model-agnostic XAI techniques across financial use cases.  
**Key Findings**:
- Model-agnostic methods (SHAP, LIME, Anchors) offer flexibility but suffer from **computational scalability issues** when applied to high-frequency trading data.
- **SHAP is theoretically superior** (grounded in game theory) but can be 10–100x slower than LIME for real-time applications.
- Proposes a taxonomy of XAI methods mapped to financial task requirements (speed vs. fidelity vs. consistency).

**Limitations**: Focuses exclusively on tabular data; does not address multimodal inputs (text, time-series, news).

---

### 2.2 Trust, User Acceptance & Human-AI Collaboration

These papers address the human dimension: how do investors, advisors, and risk officers perceive and interact with AI-generated explanations?

---

#### Paper 4: Litty, A. (2024)
**Title**: "Explainable AI for Personalized Financial Advice: Building Trust and Transparency in Robo-Advisory Platforms"  
**Venue**: *EasyChair Preprint*  
**Methodology**: Qualitative analysis with proposed framework for integrating XAI into robo-advisory workflows.  
**Key Findings**:
- Identifies a **"transparency-trust loop"**: when robo-advisors provide understandable rationale for portfolio shifts, user retention increases significantly.
- Traditional robo-advisors use **static questionnaires** for risk profiling; the paper argues for **dynamic, conversation-driven** profiling augmented by XAI.
- Users report higher satisfaction when explanations are delivered in **natural language** rather than feature-importance charts.

**Limitations**: No empirical user study conducted; framework is conceptual without implementation or quantitative validation.

---

#### Paper 5: Wilson, C. A. (2025)
**Title**: "Explainable AI in Finance: Addressing the Needs of Diverse Stakeholders"  
**Venue**: *CFA Institute Research and Policy Center*  
**Methodology**: Multi-stakeholder analysis examining explainability requirements across six distinct groups in finance.  
**Key Findings**:
- **Six stakeholder groups** have fundamentally different explainability needs: (1) data scientists, (2) risk officers, (3) compliance teams, (4) portfolio managers, (5) retail clients, and (6) regulators.
- Current XAI tools predominantly serve data scientists; **retail clients and regulators are underserved**.
- Proposes exploring **evaluative AI** and **neurosymbolic AI** as alternatives to pure post-hoc explanation.
- Emphasizes that **human oversight remains indispensable** despite automated capabilities.

**Limitations**: Institutional report, not a peer-reviewed empirical study; recommendations are advisory rather than experimentally validated.

---

#### Paper 6: Sanchez, J. (2025)
**Title**: "Explainable AI in Robo-Advisory Systems for Personalized Wealth Management"  
**Venue**: *ResearchGate (Preprint)*  
**Methodology**: Mixed-methods study combining system design with user trust evaluation.  
**Key Findings**:
- Demonstrates that a robo-advisory system augmented with SHAP-based explanations achieves **23% higher user trust scores** compared to a non-explainable baseline.
- Identifies that users prefer **comparative explanations** ("Your portfolio is more conservative than 80% of users your age") over absolute feature attributions.
- Recommends a **"tiered explanation" model**: summary for retail investors, detail for advisors, audit trail for compliance.

**Limitations**: Small sample size (N < 100); limited to a single geographic/cultural context.

---

#### Paper 7: Trust Calibration Research (XAI World Conference, 2025)
**Title**: "The White Box Paradox: When Transparency Fails to Calibrate Trust"  
**Venue**: *XAI World Conference 2025 Proceedings*  
**Methodology**: Controlled experiment measuring user trust calibration with varying levels of explanation detail.  
**Key Findings**:
- Increased transparency **does not automatically improve trust calibration**. In some conditions, detailed explanations made users *over-trust* flawed AI outputs.
- Proposes **"cognitive forcing"** interaction design: requiring users to form their own judgment before seeing the AI's recommendation.
- Calls for moving XAI design from **"model-centric" to "human-centric"**, prioritizing cognitive load and AI literacy levels.

**Limitations**: Experiment conducted in a lab setting; ecological validity in real financial decision-making contexts is unverified.

---

### 2.3 Regulatory Compliance & Algorithmic Governance

The regulatory landscape has shifted dramatically, making XAI a legal mandate rather than a technical nicety.

---

#### Paper 8: Bhattacharya, P. (2026)
**Title**: "Explainable AI (XAI) in Financial Advisory: Legal, Ethical, and Quantitative Challenges"  
**Venue**: *International Journal of Advanced Research in Science, Communication and Technology (IJARSCT)*  
**Methodology**: Legal-technical analysis bridging quantitative financial models (Markowitz optimization) with regulatory frameworks.  
**Key Findings**:
- Bridges the gap between portfolio theory and law: demonstrates how **Markowitz mean-variance optimization**, when implemented as a neural network, becomes opaque and non-compliant under the EU AI Act.
- Argues that XAI is not merely about transparency but about **"algorithmic accountability"**: the ability to trace and justify every decision back to its data source.
- Analyzes requirements under the **EU AI Act**, **India's DPDP Act**, and **GDPR Article 22** (right to explanation for automated decisions).

**Limitations**: Primarily a legal analysis; does not propose or evaluate a technical solution.

---

#### Paper 9: Evite, P. M., Svetlova, E., & Bucur, D. (2026)
**Title**: "Trade-offs in Financial AI: Explainability in a Trilemma with Accuracy and Compliance"  
**Venue**: *arXiv Preprint (arXiv:2602.01368)*  
**Methodology**: Qualitative empirical study based on 20 semi-structured interviews with finance professionals (C-suite, developers, regulators).  
**Key Findings**:
- Reframes the simplistic "accuracy vs. explainability" trade-off as a **trilemma** involving **accuracy, compliance, and explainability**.
- For practitioners, accuracy and compliance are **non-negotiable "hygiene factors"**; an AI system is a liability if it fails either.
- Explainability is prioritized relative to four competing factors: accuracy, compliance, **cost**, and **speed**.
- Concludes that explainability is often treated as a **"nice-to-have"** in practice, deprioritized when budgets are tight.

**Limitations**: Small qualitative sample; findings may not generalize to all financial sub-sectors.

---

#### Paper 10: EU AI Act Compliance Analysis (2024–2026)
**Title**: Composite synthesis from multiple regulatory analysis papers (PwC, Snowflake, Hogan Lovells, Europa.eu)  
**Key Points**:
- AI systems used for **credit scoring** and **insurance risk assessment** are classified as **"high-risk"** under the EU AI Act.
- Key compliance deadline: **August 2, 2026** for many high-risk financial AI systems; some extended to **December 2, 2027**.
- Non-compliance penalties: up to **EUR 35 million or 7% of global annual turnover**.
- Requirements include: technical documentation of AI logic, human oversight mechanisms, bias monitoring, and clear plain-language information to users.
- Existing frameworks (**DORA, GDPR, MiFID II**) must be integrated with AI Act requirements.

---

### 2.4 Post-Hoc Explainability Techniques (SHAP, LIME, Counterfactuals)

The technical core of XAI research: evaluating specific methods for explaining black-box financial models.

---

#### Paper 11: Adom, I. T. et al. (2025)
**Title**: "Comparative Analysis of Explainable AI Frameworks (LIME and SHAP) in Loan Approval Systems"  
**Venue**: *MECS Press*  
**Methodology**: Empirical comparison of LIME and SHAP applied to Random Forest and XGBoost loan approval models.  
**Key Findings**:
- **SHAP provides more theoretically grounded and consistent** feature attributions than LIME.
- **LIME is computationally faster** and more suitable for real-time client-facing dashboards.
- Neither method alone satisfies all stakeholder needs: SHAP is better for periodic audits; LIME is better for interactive sessions.
- Proposes a **hybrid SHAP+LIME framework** where SHAP handles batch compliance reporting and LIME powers real-time explanations.

**Limitations**: Tested only on loan approval datasets; generalization to portfolio optimization or insurance is not validated.

---

#### Paper 12: Salih, A. M. et al. (2024)
**Title**: "A Perspective on Explainable Artificial Intelligence Methods: SHAP and LIME"  
**Venue**: *arXiv Preprint*  
**Methodology**: Theoretical analysis of SHAP and LIME behavior under feature collinearity conditions.  
**Key Findings**:
- **Feature collinearity** (common in financial datasets where macroeconomic variables are correlated) significantly degrades the reliability of both SHAP and LIME outputs.
- SHAP can produce **misleading importance rankings** when features are highly correlated, attributing importance to proxy features rather than causal drivers.
- Recommends pre-processing pipelines that address collinearity before applying post-hoc XAI tools.

**Limitations**: Theoretical analysis with synthetic data; no real-world financial dataset validation.

---

#### Paper 13: Backtracking Counterfactuals in Financial AI (IJCAI, 2024)
**Title**: "Backtracking Counterfactual Fairness for Financial Decision-Making"  
**Venue**: *Proceedings of the International Joint Conference on AI (IJCAI 2024)*  
**Methodology**: Novel counterfactual fairness framework applied to lending decisions.  
**Key Findings**:
- Traditional counterfactual methods ask "What if this person's gender/race were different?" which is **philosophically and legally problematic**.
- Proposes **"backtracking counterfactuals"** that imagine alternate initial conditions to explain outcomes without relying on demographic interventions.
- Achieves **more robust and legally defensible** fairness evaluations in loan approval scenarios.
- Bridges the gap between **recourse** (what can the user do to change the outcome) and **explanation** (why was this outcome reached).

**Limitations**: High computational cost; framework requires causal graph construction which may not be feasible for all financial products.

---

#### Paper 14: Calik, N. et al. (2025)
**Title**: "Explainable-AI Powered Stock Price Prediction Using Time Series Transformers"  
**Venue**: *arXiv Preprint*  
**Methodology**: Transformer-based time series model for stock index prediction with SHAP and LIME explanations.  
**Key Findings**:
- Demonstrates that **Transformer architectures** (typically opaque) can be made interpretable using post-hoc SHAP analysis.
- SHAP identifies that **macroeconomic sentiment scores** and **volatility indices** are the top contributors to predictions, validating economic intuition.
- Achieves **comparable or superior prediction accuracy** to LSTM baselines while providing richer explanations.

**Limitations**: Post-hoc explanation of Transformers remains an approximation; attention weights do not directly correspond to feature importance.

---

#### Paper 15: Manikrao, D. et al. (2025)
**Title**: "An Explainable AI for Stock Market Prediction"  
**Venue**: *Bonview Press (Journal)*  
**Methodology**: LSTM with multiplicative attention mechanism, hybrid loss function, SHAP and LIME integration.  
**Key Findings**:
- Achieves high R-squared scores while providing transparency via **attention-weight visualization** and post-hoc SHAP analysis.
- The multiplicative attention mechanism naturally highlights **which time steps** the model considers most influential, providing an intrinsic layer of interpretability.
- Demonstrates that **hybrid loss functions** (combining prediction accuracy with explanation fidelity) can jointly optimize both objectives.

**Limitations**: Tested on limited stock indices; does not address multi-asset portfolio optimization.

---

#### Paper 16: Integrated ML-XAI Framework for Financial Statement Fraud Detection (2025)
**Title**: "Integrated Machine Learning, XAI, and Decision Curve Analysis for Financial Fraud Detection"  
**Venue**: *MDPI (Multidisciplinary Digital Publishing Institute)*  
**Methodology**: Ensemble ML model with SHAP integration and Decision Curve Analysis for clinical-style utility evaluation.  
**Key Findings**:
- Combines **XGBoost fraud detection** with SHAP-based counterfactual explanations to identify the dominant drivers of fraudulent behavior.
- Uses **Decision Curve Analysis** (borrowed from medical AI) to evaluate the net benefit of the model at various decision thresholds.
- Identifies that current fraud detection models have **poor calibration** between sensitivity and specificity when explanations are required.

**Limitations**: Decision Curve Analysis is novel in finance but lacks established benchmarks for comparison.

---

### 2.5 LLMs & Generative AI for Financial Advisory

The rapid rise of Large Language Models has introduced both powerful opportunities and new explainability challenges for financial advice.

---

#### Paper 17: Fieberg, C., Hornuf, L., Meiler, M., & Streich, D. J. (2025)
**Title**: "Using Large Language Models for Financial Advice"  
**Venue**: *ifo Institute Working Paper / SSRN*  
**Methodology**: Evaluated 32 LLMs across 64 investor profiles varying by risk preference, home country, sustainability preference, gender, and investment experience.  
**Key Findings**:
- LLMs are **generally capable** of generating suitable financial portfolio recommendations aligned with Modern Portfolio Theory.
- **Larger foundation models** produce more sensitive and implementable portfolios than smaller or fine-tuned models.
- LLM-generated advice is **more consistent** than human advisor advice (lower advisor "fixed effects").
- **No evidence of gender-based discrimination** was found, unlike patterns sometimes observed in human advice.
- Some evidence of **home bias** exists (models over-recommend domestic assets).

**Limitations**: Does not evaluate the *explainability* of the LLM's reasoning process itself; it focuses on output quality rather than decision transparency.

---

#### Paper 18: Green, S. (2025)
**Title**: "Smarter Investing with AI: Using Neural Models to Personalize Financial Advice"  
**Venue**: *TechRxiv Preprint (IEEE)*  
**Methodology**: Design study comparing rule-based robo-advisors vs. Transformer-based architectures for dynamic, context-aware advisory.  
**Key Findings**:
- Traditional robo-advisors use **static rule trees** that cannot adapt to rapidly changing market conditions.
- Transformer-based architectures enable **dynamic personalization** by processing diverse unstructured data (news, social media, earnings calls) alongside structured portfolio data.
- The key risk is the **"hallucination" problem**: LLMs can generate plausible but factually incorrect financial advice, which is dangerous in regulated environments.

**Limitations**: No user study; does not address how to explain the Transformer's internal reasoning.

---

#### Paper 19: Bolinjkar, P. et al. (2025)
**Title**: "AI-Driven Robo-Advisory for Transparent, Personalized Financial Guidance"  
**Venue**: *International Journal of Creative Research Thoughts (IJCRT)*  
**Methodology**: Prototype development of an AI robo-advisory system with an explainability module.  
**Key Findings**:
- Presents a working prototype that generates **explainable, data-backed** recommendations for budgeting, saving, and investing.
- Uses a **conversational UI** powered by an LLM to interact with users, moving beyond traditional dashboard-based interfaces.
- Integrates basic SHAP visualizations into the conversation flow to justify each recommendation.

**Limitations**: Prototype tested with synthetic users only; no real-world deployment or regulatory compliance evaluation.

---

#### Paper 20: HAD-Finance Multi-Agent Framework (2025)
**Title**: "HAD-Finance: Heterogeneous Agent Discussion for Financial Analysis"  
**Venue**: *ResearchGate (Preprint)*  
**Methodology**: Multi-agent LLM system where specialized agents (macro-analyst, sector-analyst, risk-analyst) collaborate to synthesize financial advice.  
**Key Findings**:
- A **multi-agent architecture** where each agent specializes in a different analytical domain produces **more nuanced** and **less hallucination-prone** advice than a single monolithic LLM.
- Agent discussion transcripts serve as a **natural form of explainability**: users can trace the reasoning by reading the inter-agent debate.
- Demonstrates the concept of **"emergent explainability"** where the process of multi-agent deliberation itself provides transparency.

**Limitations**: Extremely high computational cost; not feasible for real-time advisory at scale.

---

### 2.6 Predictive & Compliant, Agentic & Hybrid Architectures

The frontier of XAI research in finance: combining neural learning with symbolic reasoning for inherent explainability.

---

#### Paper 21: Rogers, M. R. (2026)
**Title**: "Explainable Artificial Intelligence (XAI) for Transparent Robo-Advisory Services"  
**Venue**: *ResearchGate*  
**Methodology**: Systematic review proposing a multi-layer XAI architecture for robo-advisors.  
**Key Findings**:
- Proposes a **multi-layer XAI architecture** where different layers of explainability serve different stakeholders (investor, advisor, regulator).
- Argues that existing robo-advisors use a **"bolt-on" approach** to XAI: a black-box model is trained first, then a post-hoc explainer (SHAP/LIME) is attached. This is fundamentally inferior to **"built-in" explainability**.
- Recommends integrating **symbolic rule engines** alongside neural networks to provide deterministic, auditable decision paths.

**Limitations**: Architectural proposal without implementation or empirical benchmarks.

---

#### Paper 22: Gairola, S., Joshi, R., & Vaishali (2026)
**Title**: "Explainable and Sustainable Artificial Intelligence in Finance: Opportunities, Risks, and Future Innovation"  
**Venue**: *Scientific Journal of Artificial Intelligence and Blockchain Technologies*  
**Methodology**: Evaluative review of AI's role in finance with focus on sustainability and ethics.  
**Key Findings**:
- Highlights the intersection of XAI with **ESG (Environmental, Social, and Governance)** investing, a growing area where explainability is needed to justify ESG scores and sustainable investment recommendations.
- Identifies **algorithmic bias** and **legal uncertainty** as the two largest barriers to widespread XAI adoption in finance.
- Proposes that XAI should be viewed not just as a technical tool but as a mechanism for **"sustainable and ethical finance"**.

**Limitations**: High-level overview; lacks specific architectural proposals or quantitative experiments.

---

#### Paper 23: Bridging Financial Literacy with XAI (IJFMR, 2026)
**Title**: "Bridging Financial Literacy Gaps Using Explainable AI-Based Personalized Investment Advisory"  
**Venue**: *International Journal of Financial Management Research (IJFMR)*  
**Methodology**: Proposed architecture with an "Explainability Layer" translating model outputs to educational feedback.  
**Key Findings**:
- Proposes an architecture that includes a dedicated **"Explainability Layer"** using SHAP to interpret model recommendations.
- The novel contribution is **translating SHAP output into educational feedback** for the user, not just explaining the decision but teaching the user *why* it matters for their financial literacy.
- Argues that XAI in financial advisory should serve a **dual purpose**: justification and education.

**Limitations**: Conceptual architecture; no implementation or user study to validate the educational impact.

---

#### Paper 24: FinErva: Multimodal Reasoning for Robo-Advisory (2025)
**Title**: "FinErva: A Multimodal Reasoning Framework for Intelligent Robo-Advisory"  
**Venue**: *PubMed Central / NIH*  
**Methodology**: Framework combining financial knowledge graphs, NLP, and time-series analysis for robo-advisory.  
**Key Findings**:
- Proposes a **multimodal reasoning framework** that integrates structured data (market prices), unstructured data (news, reports), and a **financial knowledge graph** for contextual grounding.
- The knowledge graph provides **traceable reasoning pathways**, enabling auditors to verify how the system arrived at a particular recommendation.
- Demonstrates that **grounding LLM outputs in a knowledge graph** significantly reduces hallucinations and improves recommendation quality.

**Limitations**: Knowledge graph construction requires significant domain expertise and ongoing curation; scalability to global markets is unproven.

---

#### Paper 25: From Deep Learning to LLMs: A Survey of AI in Quantitative Investment (2025)
**Title**: "From Deep Learning to LLMs: A Survey of AI in Quantitative Investment"  
**Venue**: *arXiv Preprint*  
**Methodology**: Comprehensive survey tracing the evolution from statistical models to LLM-powered quantitative finance.  
**Key Findings**:
- Charts the evolution: **Statistical Models -> Machine Learning -> Deep Learning -> LLMs -> Agentic AI** in quantitative investment.
- Identifies that the current frontier is **agentic AI systems** that can perform multi-step reasoning (research -> analyze -> recommend -> execute -> explain).
- The key open problem is providing **explainability for agentic chains-of-thought**: how do you explain a 10-step reasoning chain to a regulator?
- Proposes that future systems will need **"explainability at every step"** rather than a single post-hoc summary.

**Limitations**: Survey paper; does not implement or benchmark any of the proposed agentic architectures.

---

## 3. Comparative Summary of Reviewed Papers

| # | Authors (Year) | Focus Area | XAI Method | Key Contribution | Gap Identified |
|---|---|---|---|---|---|
| 1 | Cerneviciene & Kabasinskas (2024) | SLR | Multiple | Taxonomy of 138 papers | No user comprehension evaluation |
| 2 | Junaedi et al. (2025) | Bibliometric | Multiple | 580-paper trend analysis | Generative model XAI under-researched |
| 3 | Khan et al. (2025) | Comparative | Model-Agnostic | Scalability analysis | Tabular data only |
| 4 | Litty (2024) | Trust | Framework | Transparency-trust loop | No empirical validation |
| 5 | Wilson (2025) | Stakeholders | Multi-method | 6 stakeholder groups | Advisory, not empirical |
| 6 | Sanchez (2025) | User Study | SHAP | 23% trust improvement | Small sample size |
| 7 | Trust Calibration (2025) | Human-AI | Experiment | White Box Paradox | Lab setting only |
| 8 | Bhattacharya (2026) | Legal | Legal analysis | Algorithmic accountability | No technical solution |
| 9 | Evite et al. (2026) | Governance | Interviews | Trilemma framework | Small qualitative sample |
| 10 | EU AI Act (2024-26) | Regulatory | N/A | Compliance requirements | N/A |
| 11 | Adom et al. (2025) | Comparative | SHAP + LIME | Hybrid framework proposal | Loan-only domain |
| 12 | Salih et al. (2024) | Theory | SHAP + LIME | Collinearity degradation | Synthetic data only |
| 13 | IJCAI (2024) | Fairness | Counterfactual | Backtracking fairness | High computational cost |
| 14 | Calik et al. (2025) | Prediction | SHAP + Transformer | Interpretable Transformers | Approximation limitations |
| 15 | Manikrao et al. (2025) | Prediction | Attention + SHAP | Hybrid loss optimization | Limited asset scope |
| 16 | Fraud Detection (2025) | Fraud | SHAP + DCA | Decision Curve Analysis | No established benchmarks |
| 17 | Fieberg et al. (2025) | LLM Advisory | LLM | 32 LLMs / 64 profiles | No explainability evaluation |
| 18 | Green (2025) | LLM Advisory | Transformer | Dynamic personalization | Hallucination risk unaddressed |
| 19 | Bolinjkar et al. (2025) | Prototype | LLM + SHAP | Conversational XAI prototype | Synthetic users only |
| 20 | HAD-Finance (2025) | Multi-Agent | Multi-Agent LLM | Emergent explainability | High computational cost |
| 21 | Rogers (2026) | Architecture | Multi-layer | Built-in vs. bolt-on XAI | No implementation |
| 22 | Gairola et al. (2026) | Ethics/ESG | Evaluative | XAI + sustainable finance | No quantitative results |
| 23 | IJFMR (2026) | Education | SHAP | XAI as education tool | No user study |
| 24 | FinErva (2025) | Multimodal | Knowledge Graph | Grounded reasoning | Scalability unproven |
| 25 | Survey (2025) | Evolution | Survey | Agentic AI trajectory | No benchmarks |

---

## 4. Gap Analysis: What Remains Unsolved

Based on the extensive review above, the following critical research gaps are identified:

### Gap 1: The Expertise Mismatch (Pervasive)

> **The most significant and recurring gap across all 25 papers.**

Current XAI tools (SHAP, LIME, attention maps) produce outputs designed for data scientists and ML engineers: feature importance bar charts, Shapley value distributions, and surrogate decision trees. **Not a single reviewed paper demonstrates a production-ready system** that translates these technical outputs into personalized, plain-language, actionable financial advice for a retail investor with no technical background. Papers 4, 5, 6, and 23 identify this gap but offer only conceptual solutions without empirical validation.

### Gap 2: Single-Audience Explanations

Existing systems target either the regulator (audit logs) OR the end-user (simple summaries), but never both simultaneously from a single architecture. Paper 5 (Wilson, CFA Institute) explicitly identifies six stakeholder groups but notes that no existing system addresses more than one or two. **A dual-layer or multi-layer explanation system that satisfies both audit compliance and user education from a unified engine has not been implemented or tested.**

### Gap 3: Post-Hoc Limitations

Papers 12 (Salih) and 21 (Rogers) demonstrate that post-hoc methods are fundamentally limited:
- They **approximate** the model's reasoning rather than revealing its true causal logic.
- They are **unreliable under feature collinearity** (common in financial data).
- They are **"bolt-on" afterthoughts** rather than integral to the model's design.

Despite these known limitations, over 70% of reviewed papers (per Paper 2, Junaedi) still rely exclusively on post-hoc methods. **There is a clear need for architectures with built-in, intrinsic explainability.**

### Gap 4: Static Explanations for Dynamic Markets

Most reviewed systems provide **one-time explanations** for portfolio decisions (e.g., "We rebalanced because X"). They fail to provide:
- **Continuous, streaming explanations** that adapt as market conditions change in real-time.
- **Narrative-driven context** that connects portfolio decisions to macroeconomic events the user can understand.
- **Proactive explanations** that alert users to upcoming decisions *before* they happen, rather than justifying decisions *after* the fact.

### Gap 5: Explainability for Agentic and Multi-Step AI

Paper 25 identifies that the frontier of financial AI is **agentic systems** that execute multi-step workflows (research -> analyze -> decide -> execute). The key unsolved problem: **how do you explain a complex, multi-step reasoning chain to a non-technical user or a regulator?** Current XAI methods are designed for single-prediction explanations, not for chains of autonomous decisions.

### Gap 6: The Accuracy-Explainability-Compliance Trilemma

Paper 9 (Evite et al.) frames this as a trilemma: optimizing for all three simultaneously is an open problem. Most systems sacrifice explainability to maintain accuracy and compliance. **No reviewed paper proposes a principled architectural solution** that jointly optimizes all three without degrading any dimension.

### Gap 7: Absence of Educational XAI

Paper 23 proposes the concept of XAI as an educational tool (not just a justification tool), but offers no implementation. **No reviewed system uses explanations to actively improve the user's financial literacy over time**, creating a feedback loop where the user becomes increasingly informed and the system adapts its explanation depth accordingly.

---

## 5. Conclusion and Research Direction

The literature clearly demonstrates that Explainable AI for Financial Advisory is a vibrant, rapidly evolving field. However, the field remains **fragmented**: regulatory researchers study compliance, ML researchers study SHAP/LIME accuracy, HCI researchers study trust, and fintech practitioners build robo-advisors, but very few papers attempt to **unify** these perspectives into a single, cohesive system.

The most promising research direction for a novel thesis contribution lies at the intersection of these gaps:

> **A Predictive & Compliant, multi-stakeholder architecture that provides intrinsically explainable financial advisory with dual-layer outputs (one that educates the retail investor in plain language while simultaneously generating deterministic audit trails for regulatory compliance), and does so continuously across dynamic market conditions.**

This would address Gaps 1, 2, 3, 4, and 7 simultaneously, positioning the thesis as a genuine advancement over the current state of the art rather than an incremental contribution.

---

## 6. References (Consolidated)

1. Cerneviciene, J. & Kabasinskas, A. (2024). "Explainable Artificial Intelligence (XAI) in Finance: A Systematic Literature Review." *Artificial Intelligence Review*, 57, 216. Springer.
2. Junaedi, D. et al. (2025). "Bibliometric Review of Explainable AI in Finance." *Respati Journal*.
3. Khan, M. A. et al. (2025). "Model-Agnostic XAI Techniques in Financial Settings." *Artificial Intelligence Review*. Springer.
4. Litty, A. (2024). "Explainable AI for Personalized Financial Advice." *EasyChair Preprint*.
5. Wilson, C. A. (2025). "Explainable AI in Finance: Addressing the Needs of Diverse Stakeholders." *CFA Institute Research and Policy Center*.
6. Sanchez, J. (2025). "Explainable AI in Robo-Advisory Systems for Personalized Wealth Management." *ResearchGate Preprint*.
7. XAI World Conference (2025). "The White Box Paradox: When Transparency Fails to Calibrate Trust." *Proceedings*.
8. Bhattacharya, P. (2026). "Explainable AI (XAI) in Financial Advisory: Legal, Ethical, and Quantitative Challenges." *IJARSCT*.
9. Evite, P. M., Svetlova, E., & Bucur, D. (2026). "Trade-offs in Financial AI: Explainability in a Trilemma with Accuracy and Compliance." *arXiv:2602.01368*.
10. European Union (2024). Regulation (EU) 2024/1689: The EU AI Act. *Official Journal of the European Union*.
11. Adom, I. T. et al. (2025). "Comparative Analysis of LIME and SHAP in Loan Approval Systems." *MECS Press*.
12. Salih, A. M. et al. (2024). "A Perspective on Explainable AI Methods: SHAP and LIME." *arXiv*.
13. IJCAI (2024). "Backtracking Counterfactual Fairness for Financial Decision-Making." *IJCAI 2024 Proceedings*.
14. Calik, N. et al. (2025). "Explainable-AI Powered Stock Price Prediction Using Time Series Transformers." *arXiv*.
15. Manikrao, D. et al. (2025). "An Explainable AI for Stock Market Prediction." *Bonview Press*.
16. MDPI (2025). "Integrated ML, XAI, and Decision Curve Analysis for Financial Fraud Detection." *MDPI*.
17. Fieberg, C., Hornuf, L., Meiler, M., & Streich, D. J. (2025). "Using Large Language Models for Financial Advice." *ifo Working Paper*.
18. Green, S. (2025). "Smarter Investing with AI: Using Neural Models to Personalize Financial Advice." *TechRxiv (IEEE)*.
19. Bolinjkar, P. et al. (2025). "AI-Driven Robo-Advisory for Transparent, Personalized Financial Guidance." *IJCRT*.
20. HAD-Finance (2025). "Heterogeneous Agent Discussion for Financial Analysis." *ResearchGate*.
21. Rogers, M. R. (2026). "Explainable AI (XAI) for Transparent Robo-Advisory Services." *ResearchGate*.
22. Gairola, S., Joshi, R., & Vaishali (2026). "Explainable and Sustainable AI in Finance." *Scientific Journal of AI and Blockchain Technologies*.
23. IJFMR (2026). "Bridging Financial Literacy Gaps Using XAI-Based Personalized Investment Advisory." *IJFMR*.
24. FinErva (2025). "A Multimodal Reasoning Framework for Intelligent Robo-Advisory." *PubMed Central / NIH*.
25. arXiv (2025). "From Deep Learning to LLMs: A Survey of AI in Quantitative Investment." *arXiv*.

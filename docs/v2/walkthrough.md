# Walkthrough: Explainable AI in Financial Advisory Thesis Research

> [!NOTE]
> **Status: research-phase summary.** This walkthrough describes the literature survey and the *proposed* architecture, written before the system was built. It is kept as a record of that phase. For the delivered system, see `docs/thesis/THESIS_Aalekh_Srivastava_2024AA05408.md`; for where the proposal and the implementation diverge, see the notes in `novel_architecture_PCA_MSE.md`.

I have completed the extensive research and formulated the required artifacts for your thesis on Explainable AI for Financial Advisory. This walkthrough summarizes what has been created and how you can use it to impress your evaluator.

## 1. Literature Survey and Gap Analysis
I synthesized the findings from recent (2024-2026) research papers into a comprehensive report. 

*   **Artifact Link**: [literature_survey_report.md](literature_survey_report.md)

**What's Inside**:
*   Thematic breakdown of ~20-25 papers covering trust deficits, the EU AI Act, and technological approaches (like SHAP and LIME).
*   A clear **Gap Analysis** that you can present to your evaluator. It highlights that current systems are over-reliant on "post-hoc" explainers that target engineers, not retail investors or regulators.

## 2. The Novel Thesis Architecture
To directly answer your evaluator's question, *"Why are you reinventing the wheel?"*, I designed a novel architecture that does not currently exist in standard robo-advisory literature.

*   **Artifact Link**: [novel_architecture_PCA_MSE.md](novel_architecture_PCA_MSE.md)

**The Concept (PCA-MSE)**:
The **Predictive & Compliant Agent with Multi-Stakeholder Explainability**.
Instead of relying on a single opaque model, this architecture uses a *Predictive & Compliant* approach: a learned statistical predictor is cascaded into a strict, rule-based symbolic engine that enforces regulatory compliance. The proposal document specifies a Transformer for the predictor; the delivered system uses a gradient-boosted tree ensemble (`src/gradient_boosting/`), for the reasons set out in Section 3.3 of the thesis. 

Crucially, it features **Dual-Layer Explainability**:
1.  **Layer 1 (The Educator)**: Uses an LLM to generate plain-text, educational advice for the retail investor to improve financial literacy.
2.  **Layer 2 (The Auditor)**: Generates a deterministic mathematical log for compliance officers, satisfying strict laws like the EU AI Act.

## 3. Architecture Diagram
The `novel_architecture_PCA_MSE.md` file embeds the architecture diagram (`pca_mse_architecture.png`), showing all five modules, the Reject & Recalibrate feedback loop and the dual-layer explainability branch. You can drop the image straight into your thesis presentation.

> [!TIP]
> Use the Gap Analysis from the literature survey to set up the problem during your presentation, and then immediately present the PCA-MSE architecture diagram as your novel, targeted solution. This will demonstrate deep research and original thinking.

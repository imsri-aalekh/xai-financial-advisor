# PCA-MSE: Explainable AI for Financial Advisory

**Predictive & Compliant Agent with Multi-Stakeholder Explainability**

> BITS Pilani WILP, M.Tech AI & ML Dissertation  
> Aalekh Srivastava (2024AA05408)  
> Supervisor: Jared Sneesby, Director, Software Engineering, Edelman Financial Engines  
> Additional Examiner: MohammedAnwar Shaikh, Staff Software Engineer, Edelman Financial Engines

## 🎯 What is PCA-MSE?

PCA-MSE is a novel architecture that provides **intrinsically explainable financial advisory** through a dual-layer output system:

- **Layer 1 (The Educator)**: Personalized natural language explanations for retail investors, adaptive to their financial literacy level (1–5 scale).
- **Layer 2 (The Auditor)**: Deterministic, machine-readable compliance audit trails for regulators, with bias detection and SHA-256 integrity hashing.

Unlike traditional "bolt-on" approaches (where SHAP/LIME is applied after a black-box model), PCA-MSE uses a **Symbolic Rule Engine** that is intrinsically explainable: the explanation IS the decision logic itself.

### Core Innovation: Reject & Recalibrate Loop

The system cascades a **Gradient Boosting Prediction Engine** into a **Symbolic Logic Engine** (11 compliance rules). If the ML model proposes a non-compliant portfolio, the system **autonomously corrects** it through a feedback loop, achieving **100% recalibration success rate** in evaluation.

## 📊 Evaluation Results

| Metric | Result | Significance |
|--------|--------|-------------|
| **Compliance Interception Rate** | 18.8% (94/500) | 1 in 5 ML portfolios caught as non-compliant |
| **Recalibration Success Rate** | **100.0%** (94/94) | Every violation autonomously corrected |
| **SHAP Faithfulness Score** | 60.0% | Top SHAP features genuinely impact predictions |
| **FinQA Benchmark** | **9/9 profiles + 5/5 events** | All benchmark tests pass |
| **Test Suite** | **147/147 passing** | Comprehensive coverage |

### Ablation Study

| Configuration | Compliance Rate | Avg Explanation | Avg Time |
|---|---|---|---|
| **Full PCA-MSE** | 72.0% | 603 chars | 10.74ms |
| ML Only | 100.0%* | 0 chars | 0.77ms |
| Rules Only | 74.0% | 0 chars | 0.03ms |
| No Educator | 72.0% | 0 chars | 0.78ms |

> *ML Only shows 100% because compliance checking is disabled.

## 🏗 Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                     MODULE 1: DATA INGESTION                        │
│  5,000 Synthetic Profiles  ·  12 Financial Indicators               │
└───────────────────────────┬─────────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────────────┐
│         MODULE 2: GRADIENT BOOSTING PREDICTION ENGINE               │
│  Risk Model (R²: 0.9976) + Allocation Model (R²: >0.97)            │
│  SHAP TreeExplainer for feature attribution                         │
└───────────────────────────┬─────────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────────────┐
│                MODULE 3: SYMBOLIC LOGIC ENGINE                      │
│  11 codified rules (EU AI Act Art.13, MiFID II, SEBI)              │
│  Reject & Recalibrate ↻ feedback loop (max 3 iterations)           │
│  Output: Approved Portfolio + Deterministic Symbolic Trace          │
└───────────┬─────────────────────────────────────┬───────────────────┘
            ▼                                     ▼
┌──────────────────────────┐    ┌──────────────────────────────────────┐
│  MODULE 4a: EDUCATOR     │    │  MODULE 4b: AUDITOR                  │
│  Layer 1: Ollama/Llama 3 │    │  Layer 2: JSON Audit Trail           │
│  Adaptive literacy (1-5) │    │  Bias detection, SHA-256 integrity   │
│  → Retail Investor UI    │    │  → Compliance Officer API            │
└──────────────────────────┘    └──────────────────────────────────────┘

Invoked on demand from the interface, not a stage in the graph above:

┌─────────────────────────────────────────────────────────────────────┐
│        MODULE 5: MARKET EVENT SIMULATOR (on demand)                 │
│  5 scripted scenarios → portfolio exposure → proactive explanation  │
│  Reads a generated portfolio; writes nothing back to the graph      │
└─────────────────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

```bash
# Setup
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run CLI demo (all clients: shows all 5 PCA-MSE modules)
python demo.py

# Run for a specific client
python demo.py --client CLIENT_001

# Launch Streamlit dashboard
streamlit run src/app/main.py
```

> The dashboard entry point is `src/app/main.py`. The previous single-file app,
> `src/app/streamlit_app.py`, is kept as a fallback but is no longer maintained.

## 📁 Project Structure

```
xai-financial-advisor/
├── src/
│   ├── agent/                # LangGraph agent (state, nodes, graph)
│   │   ├── state.py          # AgentState with recalibration fields
│   │   ├── nodes.py          # 8 nodes + recalibration corrections
│   │   └── graph.py          # Graph with Reject & Recalibrate loop
│   ├── tools/                # Financial computation tools
│   │   ├── risk_profiler.py  # 6-factor weighted risk scoring
│   │   ├── asset_allocator.py# Portfolio allocation with glide-path
│   │   ├── retirement_calculator.py  # Monte Carlo projection (1,000 sim)
│   │   └── tax_estimator.py  # Federal tax + tax-advantaged analysis
│   ├── symbolic/             # PCA-MSE Module 3
│   │   ├── compliance_rules.py   # 11 codified regulatory rules
│   │   └── rule_engine.py        # Constraint checker + decision logger
│   ├── gradient_boosting/    # PCA-MSE Module 2
│   │   ├── model.py          # Gradient boosting risk + allocation models
│   │   ├── data_generator.py # Synthetic data generation
│   │   └── train.py          # Model training pipeline
│   ├── xai/                  # Explainability modules
│   │   ├── shap_explainer.py # SHAP feature attribution
│   │   ├── counterfactual_explainer.py  # DiCE-style counterfactuals
│   │   ├── educator.py       # Layer 1: The Educator (LLM + template)
│   │   └── auditor.py        # Layer 2: The Auditor (audit trail)
│   ├── monitoring/           # PCA-MSE Module 5 (on-demand, not a graph node)
│   │   └── event_simulator.py# Market event simulation
│   ├── evaluation/           # Evaluation framework
│   │   ├── metrics.py        # Compliance, recalibration, SHAP metrics
│   │   ├── ablation.py       # 4-configuration ablation study
│   │   ├── benchmark.py      # FinQA-style benchmark suite
│   │   └── run_evaluation.py # CLI evaluation runner
│   └── app/                  # Streamlit front end
│       ├── main.py           # Entry point: page config, CSS, navigation
│       ├── theme.py          # Design tokens (colour, type, chart layout)
│       ├── session.py        # Field schema, state, browser persistence
│       ├── ui.py             # Reusable components
│       ├── charts.py         # Plotly builders
│       ├── sidebar.py        # Accordion input editor
│       ├── runner.py         # Agent invocation
│       ├── text_parser.py    # Free-text field extraction (regex)
│       ├── llm_extractor.py  # LLM extraction, regex fallback
│       ├── views/            # One module per page / tab
│       └── streamlit_app.py  # Superseded single-file app (fallback only)
├── tests/                    # 147 tests across 6 files
├── models/                   # Trained ML models (joblib)
├── data/synthetic/           # Client personas + training data
├── data/evaluation_results/  # Saved evaluation outputs
├── presentation/             # Academic PPT generator
└── docs/                     # Literature survey, architecture docs
```

## 🧪 Testing & Evaluation

```bash
# Run all tests (147 tests)
python -m pytest tests/ -v

# FinQA-style benchmark (9 profiles + 5 market events)
python -m src.evaluation.benchmark

# Full evaluation (500 profiles, 3 metrics + ablation)
python -m src.evaluation.run_evaluation

# Quick evaluation (100 profiles)
python -m src.evaluation.run_evaluation --quick
```

## ⚖️ Compliance Rules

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
| R-11 | No demographic-based variation (counterfactual bias audit) | Hard | EU AI Act / ECOA |

## 📚 References

See [`docs/v2/literature_survey_report.md`](docs/v2/literature_survey_report.md), a systematic review of 25 papers (2024–2026) identifying 7 research gaps addressed by PCA-MSE.

## 🌐 Live Demo

Deployed on Streamlit Cloud: *[Link will be added after deployment]*

## 📝 License

This project is part of an M.Tech dissertation at BITS Pilani. All rights reserved.

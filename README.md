# NSARA-Dx: Explainable AI for Financial Advisory

**Neuro-Symbolic Agentic Robo-Advisor with Dual-Layer Explainability**

> BITS Pilani WILP — M.Tech AI & ML Dissertation  
> Aalekh Srivastava (2024AA05408)

## What is NSARA-Dx?

NSARA-Dx is a novel architecture that provides **intrinsically explainable financial advisory** through a dual-layer output system:

- **Layer 1 (The Educator)**: Personalized natural language explanations for retail investors, adaptive to their financial literacy level (beginner → expert).
- **Layer 2 (The Auditor)**: Deterministic, machine-readable compliance audit trails for regulators, with bias detection and integrity hashing.

Unlike traditional "bolt-on" approaches (where SHAP/LIME is applied after a black-box model), NSARA-Dx uses a **Symbolic Rule Engine** that is intrinsically explainable — the explanation IS the decision logic itself.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                     MODULE 1: DATA INGESTION                        │
│  [Market Data]  [News/Sentiment]  [User Profile]  [Regulatory Rules]│
└───────────────────────────┬─────────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────────────┐
│                MODULE 2: NEURAL PREDICTION ENGINE                   │
│  Transformer/LSTM Market Predictor + Sentiment Scorer               │
│  Output: Candidate Asset Weights                                    │
└───────────────────────────┬─────────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────────────┐
│                MODULE 3: SYMBOLIC LOGIC ENGINE                      │
│  Rule-Based Constraint Checker → Compliance Validator → Logger      │
│  11 codified rules (EU AI Act, MiFID II, SEBI)                     │
│  Reject & Recalibrate ↻ feedback loop                              │
│  Output: Approved Portfolio Actions + Symbolic Trace               │
└───────────┬─────────────────────────────────────┬───────────────────┘
            ▼                                     ▼
┌──────────────────────────┐    ┌──────────────────────────────────────┐
│  MODULE 4a: EDUCATOR     │    │  MODULE 4b: AUDITOR                  │
│  Layer 1 — LLM/Template  │    │  Layer 2 — JSON Audit Trail          │
│  Adaptive literacy (1-5) │    │  Bias detection, SHA-256 integrity   │
│  → Retail Investor UI    │    │  → Compliance Officer API            │
└──────────────────────────┘    └──────────────────────────────────────┘
            │                                     │
            └──────────────┬──────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────────────┐
│              MODULE 5: CONTINUOUS MONITORING AGENT                   │
│  Real-time event detection → Proactive explanations                 │
│  (Simulated for thesis demo; production-ready architecture)         │
└─────────────────────────────────────────────────────────────────────┘
```

## Quick Start

```bash
# Setup
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run CLI demo (all clients — shows all 5 NSARA-Dx modules)
python demo.py

# Run for a specific client
python demo.py --client CLIENT_001

# Launch Streamlit dashboard (with dual-layer toggle)
streamlit run src/app/streamlit_app.py
```

## Project Structure

```
xai-financial-advisor/
├── src/
│   ├── agent/                # LangGraph agent (state, nodes, graph)
│   │   ├── state.py          # Extended with NSARA-Dx fields
│   │   ├── nodes.py          # 8 nodes (6 original + 2 NSARA-Dx)
│   │   └── graph.py          # Graph with symbolic + explanation nodes
│   ├── tools/                # Financial tools
│   │   ├── risk_profiler.py  # 6-factor risk scoring
│   │   ├── asset_allocator.py# Portfolio allocation with glide-path
│   │   ├── retirement_calculator.py  # Monte Carlo projection
│   │   └── tax_estimator.py  # Federal tax + tax-advantaged analysis
│   ├── symbolic/             # 🆕 NSARA-Dx Module 3
│   │   ├── compliance_rules.py   # 11 codified regulatory rules
│   │   └── rule_engine.py        # Constraint checker + decision logger
│   ├── xai/                  # Explainability modules
│   │   ├── shap_explainer.py # SHAP feature attribution
│   │   ├── counterfactual_explainer.py  # DiCE counterfactuals
│   │   ├── educator.py       # 🆕 Layer 1: The Educator (LLM + template)
│   │   └── auditor.py        # 🆕 Layer 2: The Auditor (audit trail)
│   ├── monitoring/           # 🆕 NSARA-Dx Module 5
│   │   └── event_simulator.py    # Market event simulation
│   └── app/
│       └── streamlit_app.py  # Dashboard with dual-layer toggle
├── data/synthetic/           # Client personas (with literacy_level)
├── docs/v2/                  # Literature survey + architecture docs
├── demo.py                   # CLI demo (all 5 modules)
└── requirements.txt
```

## NSARA-Dx Modules

| Module | Component | Purpose |
|--------|-----------|---------|
| **Module 1** | Data Ingestion | Market data, sentiment, user profile, regulatory rules |
| **Module 2** | Neural Prediction | Risk profiler + asset allocator (rule-based for thesis) |
| **Module 3** | Symbolic Rule Engine | 11 compliance rules (EU AI Act, MiFID II, SEBI) |
| **Module 4a** | Layer 1: Educator | LLM-powered adaptive natural language explanations |
| **Module 4b** | Layer 2: Auditor | Deterministic JSON audit trail with bias detection |
| **Module 5** | Monitoring Agent | Proactive market event explanations |

## Financial Tools

| Tool | Function | Key Method |
|:-----|:---------|:-----------|
| Risk Profiler | Multi-factor weighted risk scoring | 6-factor model (age, income, experience, tolerance, time horizon, debt) |
| Asset Allocator | Portfolio allocation with glide-path | Risk-based base allocation + time-to-retirement adjustment |
| Retirement Calculator | Monte Carlo projection | 1,000 simulations with 4% SWR |
| Tax Estimator | Federal tax + tax-advantaged analysis | Progressive bracket computation |

## XAI Framework (NSARA-Dx)

1. **SHAP** — Feature attribution for risk assessment (Lundberg & Lee, 2017)
2. **DiCE** — Diverse counterfactual explanations (Mothilal et al., 2020)
3. **Symbolic Rule Engine** — 11 codified compliance rules with deterministic traces
4. **Layer 1: The Educator** — Adaptive LLM-powered explanations (5 literacy levels)
5. **Layer 2: The Auditor** — Structured audit trail with SHA-256 integrity + bias detection
6. **Proactive Monitoring** — Market event simulation with pre-action explanations

## Compliance Rules

| Rule | Description | Regulatory Reference |
|------|-------------|---------------------|
| R-01 | Age 55+ / low risk → equity ≤ 40% | MiFID II Art. 25 |
| R-02 | Age 60+ → equity ≤ 50% | MiFID II Art. 25 |
| R-03 | No single asset > 60% | MiFID II / SEBI |
| R-04 | Minimum 3 asset classes | Best Practice |
| R-05 | Conservative (score < 30) → equity ≤ 35% | MiFID II / EU AI Act Art. 13 |
| R-06 | Aggressive (score > 75) → equity ≥ 50% | Best Practice |
| R-07 | Debt-to-income > 40% → equity ≤ 45% | SEBI |
| R-08 | < 5 years to retirement → equity ≤ 35% | MiFID II / Fiduciary Duty |
| R-09 | > 25 years to retirement → equity ≥ 40% | Best Practice |
| R-10 | All recommendations must include rationale | EU AI Act Art. 13 / GDPR Art. 22 |
| R-11 | No demographic-based variation (bias check) | EU AI Act / ECOA |

## Literature Survey

See [`docs/v2/literature_survey_report.md`](docs/v2/literature_survey_report.md) — a systematic review of 25 papers (2024–2026) identifying 7 research gaps that NSARA-Dx addresses.

## Novel Architecture

See [`docs/v2/novel_architecture_NSARA.md`](docs/v2/novel_architecture_NSARA.md) — detailed NSARA-Dx design with gap-to-solution mapping, evaluation strategy, and architecture diagram.

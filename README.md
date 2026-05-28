# XAI Financial Advisor

**Explainable AI for Financial Advisory: An Autonomous Agent for Wealth and Retirement Planning with ReAct, Reflexion, and Multi-Layer Interpretability**

> BITS Pilani WILP — M.Tech AI & ML Dissertation  
> Aalekh Srivastava (2024AA05408)

## Architecture

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│   Client     │───▶│    Risk      │───▶│   Asset     │
│   Analysis   │    │   Profiler   │    │  Allocator  │
└─────────────┘    └─────────────┘    └─────────────┘
                                            │
┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│    Plan      │◀───│    Tax       │◀───│ Retirement  │
│  Synthesis   │    │  Estimator   │    │ Calculator  │
└─────────────┘    └─────────────┘    └─────────────┘
```

## Quick Start

```bash
# Setup
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run CLI demo (all clients)
python demo.py

# Run for a specific client
python demo.py --client CLIENT_001

# Launch Streamlit dashboard
streamlit run src/app/streamlit_app.py

# Open viva presentation
open presentation/viva_presentation.html
```

## Project Structure

```
xai-financial-advisor/
├── src/
│   ├── agent/              # LangGraph agent (state, nodes, graph)
│   ├── tools/              # Financial tools (risk, allocation, retirement, tax)
│   ├── xai/                # Explainability modules (SHAP, DiCE, AgentSHAP)
│   └── app/                # Streamlit advisor dashboard
├── data/synthetic/          # Client personas
├── presentation/            # Viva HTML presentation
├── demo.py                  # CLI demo script
└── requirements.txt
```

## Financial Tools

| Tool | Function | Key Method |
|:-----|:---------|:-----------|
| Risk Profiler | Multi-factor weighted risk scoring | 6-factor model (age, income, experience, tolerance, time horizon, debt) |
| Asset Allocator | Portfolio allocation with glide-path | Risk-based base allocation + time-to-retirement adjustment |
| Retirement Calculator | Monte Carlo projection | 1,000 simulations with 4% SWR |
| Tax Estimator | Federal tax + tax-advantaged analysis | Progressive bracket computation |

## XAI Framework

1. **SHAP** — Feature attribution for risk assessment (Lundberg & Lee, 2017)
2. **DiCE** — Diverse counterfactual explanations (Mothilal et al., 2020) *(in progress)*
3. **AgentSHAP** — Tool-level importance scoring *(planned)*

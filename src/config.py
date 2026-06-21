"""
Configuration module for the XAI Financial Advisor system.
Loads environment variables and provides centralized configuration.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ─── Paths ────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SYNTHETIC_DATA_DIR = DATA_DIR / "synthetic"

# ─── LLM Configuration ───────────────────────────────────────────────────────
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# ─── Agent Configuration ─────────────────────────────────────────────────────
MAX_ITERATIONS = int(os.getenv("MAX_ITERATIONS", "10"))
VERBOSE = os.getenv("VERBOSE", "true").lower() == "true"

# ─── Financial Constants ──────────────────────────────────────────────────────
INFLATION_RATE = 0.03          # 3% annual inflation
RISK_FREE_RATE = 0.045         # 4.5% (current Treasury rate approx.)
SOCIAL_SECURITY_MAX = 4873     # Max monthly SS benefit (2024)
MONTE_CARLO_SIMULATIONS = 1000 # Number of MC simulations

# ─── Asset Class Parameters ──────────────────────────────────────────────────
# Historical average returns and standard deviations (annualized)
ASSET_PARAMS = {
    "us_stocks": {"expected_return": 0.10, "std_dev": 0.16, "label": "US Equities"},
    "intl_stocks": {"expected_return": 0.08, "std_dev": 0.18, "label": "International Equities"},
    "bonds": {"expected_return": 0.05, "std_dev": 0.06, "label": "Fixed Income (Bonds)"},
    "reits": {"expected_return": 0.09, "std_dev": 0.20, "label": "REITs"},
    "cash": {"expected_return": 0.04, "std_dev": 0.01, "label": "Cash & Equivalents"},
}

# ─── Tax Brackets (2024 Federal, Single Filer) ───────────────────────────────
FEDERAL_TAX_BRACKETS_SINGLE = [
    (11600, 0.10),
    (47150, 0.12),
    (100525, 0.22),
    (191950, 0.24),
    (243725, 0.32),
    (609350, 0.35),
    (float("inf"), 0.37),
]

FEDERAL_TAX_BRACKETS_MARRIED = [
    (23200, 0.10),
    (94300, 0.12),
    (201050, 0.22),
    (383900, 0.24),
    (487450, 0.32),
    (731200, 0.35),
    (float("inf"), 0.37),
]

# ─── Risk Profile Thresholds ─────────────────────────────────────────────────
RISK_CATEGORIES = {
    (0, 20): "Conservative",
    (20, 40): "Moderately Conservative",
    (40, 60): "Moderate",
    (60, 80): "Moderately Aggressive",
    (80, 101): "Aggressive",
}

# ─── NSARA-Dx Configuration ─────────────────────────────────────────────
EDUCATOR_LLM_PROVIDER = os.getenv("EDUCATOR_LLM_PROVIDER", "ollama")  # "ollama", "openai", or "template"
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

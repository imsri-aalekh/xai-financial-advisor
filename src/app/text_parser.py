"""
Text Parser for Natural Language Client Input
================================================
Validates that free-text input is financially relevant and extracts
structured fields (age, income, savings, etc.) via regex patterns.

Used by the Streamlit sidebar to let users describe their situation
in plain English instead of filling out every form field manually.
"""

import re
from typing import Any


# ── Financial Topic Keywords ──────────────────────────────────────────────────
# Each category has keywords that indicate the text is on-topic.

TOPIC_KEYWORDS = {
    "personal_info": {
        "age", "old", "year", "years", "born", "name", "married", "single",
        "divorced", "widowed", "spouse", "wife", "husband", "partner",
        "children", "kids", "child", "dependents", "family", "male", "female",
        "man", "woman", "engineer", "doctor", "teacher", "manager", "professional",
        "job", "work", "career", "occupation", "employed", "self-employed",
    },
    "income_savings": {
        "income", "salary", "earn", "earning", "make", "making", "pay",
        "savings", "saved", "save", "saving", "invest", "invested", "investing",
        "investment", "portfolio", "debt", "loan", "loans", "owe", "mortgage",
        "credit", "expenses", "expense", "spend", "spending", "monthly",
        "annual", "yearly", "contribute", "contribution", "emergency", "fund",
    },
    "retirement_risk": {
        "retire", "retirement", "risk", "conservative", "aggressive", "moderate",
        "tolerance", "comfortable", "growth", "stable", "safe", "safety",
        "horizon", "long-term", "short-term", "years", "goal", "goals",
        "financial", "plan", "planning", "wealth", "freedom", "independence",
    },
    "tax_accounts": {
        "401k", "401(k)", "ira", "roth", "tax", "taxes", "filing",
        "employer", "match", "matching", "deduction", "deductions",
        "bracket", "capital", "gains", "account", "accounts", "brokerage",
        "traditional", "contribution",
    },
    "goals": {
        "goal", "goals", "house", "home", "buy", "purchase", "education",
        "college", "travel", "legacy", "estate", "donate", "philanthropy",
        "early", "dream", "want", "hope", "plan", "planning", "build",
        "grow", "protect", "secure", "security", "future",
    },
}

# Stopwords to ignore when calculating relevance ratio
STOPWORDS = {
    "i", "me", "my", "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall", "should",
    "can", "could", "may", "might", "must", "a", "an", "the", "and", "but", "or",
    "nor", "not", "so", "yet", "for", "of", "in", "on", "at", "to", "from", "by",
    "with", "about", "as", "into", "through", "during", "before", "after", "above",
    "below", "between", "out", "up", "down", "then", "than", "too", "very", "just",
    "also", "now", "here", "there", "this", "that", "these", "those", "it", "its",
    "what", "which", "who", "whom", "when", "where", "why", "how", "all", "each",
    "every", "both", "few", "more", "most", "other", "some", "such", "no", "only",
    "own", "same", "if", "because", "until", "while", "around", "per", "like",
    "really", "quite", "pretty", "currently", "right", "basically", "actually",
    "think", "know", "feel", "get", "got", "still", "much", "many", "well",
}

# All financial keywords flattened
ALL_FINANCIAL_KEYWORDS = set()
for keywords in TOPIC_KEYWORDS.values():
    ALL_FINANCIAL_KEYWORDS.update(keywords)


def validate_financial_input(text: str) -> tuple[bool, str]:
    """
    Validate that the free-text input is financially relevant.

    Returns:
        (is_valid, message) — True if text is on-topic, with a feedback message.
    """
    if not text or not text.strip():
        return True, ""  # Empty is fine (optional field)

    # Tokenize and clean
    words = re.findall(r'[a-zA-Z]+', text.lower())

    if len(words) < 3:
        return False, "Please write at least a few sentences about your financial situation."

    # Filter out stopwords
    meaningful_words = [w for w in words if w not in STOPWORDS and len(w) > 1]

    if not meaningful_words:
        return False, "Please describe your financial situation — age, income, savings, retirement goals, etc."

    # Count matches against financial keywords
    matched = sum(1 for w in meaningful_words if w in ALL_FINANCIAL_KEYWORDS)
    relevance_ratio = matched / len(meaningful_words)

    # Check which categories were mentioned
    categories_hit = set()
    for cat, keywords in TOPIC_KEYWORDS.items():
        if any(w in keywords for w in meaningful_words):
            categories_hit.add(cat)

    # Decision logic
    if relevance_ratio >= 0.15 or len(categories_hit) >= 2:
        return True, f"✅ Detected topics: {', '.join(cat.replace('_', ' ').title() for cat in sorted(categories_hit))}"

    if relevance_ratio >= 0.08 or len(categories_hit) >= 1:
        return True, (
            f"⚠️ Partially relevant. Try adding details about: "
            f"age, income, savings, retirement goals, or risk tolerance."
        )

    return False, (
        "❌ This doesn't seem to be about your financial situation. "
        "Please describe your: age, income, savings, retirement goals, "
        "risk tolerance, debts, or investment experience."
    )


def extract_fields_from_text(text: str) -> dict[str, Any]:
    """
    Extract structured financial fields from free-text input using regex.

    Returns a dict with only the fields that were detected.
    """
    extracted = {}
    # Normalize smart quotes to straight quotes
    text_lower = text.lower().replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')

    # ── Age ────────────────────────────────────────────────────────────────
    age_patterns = [
        r"(?:i(?:'m| am)|i'm)\s+(\d{2})\s*(?:years?\s*old|yo|y/o)?",
        r"(\d{2})\s*(?:years?\s*old|yo|y/o)",
        r"age\s*(?:is|:)?\s*(\d{2})",
    ]
    for pattern in age_patterns:
        match = re.search(pattern, text_lower)
        if match:
            age = int(match.group(1))
            if 18 <= age <= 85:
                extracted["age"] = age
                break

    # ── Income ─────────────────────────────────────────────────────────────
    income_patterns = [
        r"(?:income|salary|earn|making|make)\s*(?:is|of|about|around|:)?\s*\$?([\d,]+)\s*k?\b",
        r"\$?([\d,]+)\s*k?\s*(?:per year|annually|a year|/year|yearly|annual|income|salary)",
        r"(?:earn|make|making)\s+\$?([\d,]+)\s*k?\b",
    ]
    for pattern in income_patterns:
        match = re.search(pattern, text_lower)
        if match:
            raw = match.group(1).replace(",", "")
            income = int(raw)
            if income < 1000:  # Probably in thousands (e.g., "150k")
                income *= 1000
            if 10000 <= income <= 10000000:
                extracted["income"] = income
                break

    # ── Savings ────────────────────────────────────────────────────────────
    savings_patterns = [
        r"(?:savings?|saved|have)\s*(?:is|of|about|around|:)?\s*\$?([\d,]+)\s*k?\b",
        r"\$?([\d,]+)\s*k?\s*(?:in\s+)?(?:savings?|saved|saved\s+up)",
    ]
    for pattern in savings_patterns:
        match = re.search(pattern, text_lower)
        if match:
            raw = match.group(1).replace(",", "")
            savings = int(raw)
            if savings < 1000:
                savings *= 1000
            if savings > 0:
                extracted["current_savings"] = savings
                break

    # ── Retirement Age ─────────────────────────────────────────────────────
    ret_patterns = [
        r"retire\s*(?:by|at|around|when\s+i(?:'m| am))\s*(\d{2})",
        r"retirement\s*(?:age|at|by)?\s*(?:is|:)?\s*(\d{2})",
    ]
    for pattern in ret_patterns:
        match = re.search(pattern, text_lower)
        if match:
            ret_age = int(match.group(1))
            if 40 <= ret_age <= 80:
                extracted["retirement_age"] = ret_age
                break

    # ── Risk Tolerance ─────────────────────────────────────────────────────
    if any(w in text_lower for w in ["very conservative", "very risk averse", "no risk", "very safe"]):
        extracted["risk_tolerance_score"] = 15
    elif any(w in text_lower for w in ["conservative", "risk averse", "safe", "cautious", "low risk"]):
        extracted["risk_tolerance_score"] = 30
    elif any(w in text_lower for w in ["moderate", "balanced", "medium risk", "some risk"]):
        extracted["risk_tolerance_score"] = 50
    elif any(w in text_lower for w in ["aggressive", "high risk", "growth", "growth-oriented"]):
        extracted["risk_tolerance_score"] = 75
    elif any(w in text_lower for w in ["very aggressive", "maximum growth", "all in"]):
        extracted["risk_tolerance_score"] = 90

    # ── Debt ───────────────────────────────────────────────────────────────
    debt_patterns = [
        r"(?:debt|owe|loan|loans|mortgage)\s*(?:is|of|about|around|:)?\s*\$?([\d,]+)\s*k?\b",
        r"\$?([\d,]+)\s*k?\s*(?:in\s+)?(?:debt|loans?|mortgage)",
    ]
    for pattern in debt_patterns:
        match = re.search(pattern, text_lower)
        if match:
            raw = match.group(1).replace(",", "")
            debt = int(raw)
            if debt < 1000:
                debt *= 1000
            if debt > 0:
                extracted["debt_total"] = debt
                break

    # ── Monthly Expenses ───────────────────────────────────────────────────
    exp_patterns = [
        r"(?:spend|expenses?|spending)\s*(?:is|of|about|around|:)?\s*\$?([\d,]+)\s*(?:per month|monthly|/month|a month)?\b",
        r"\$?([\d,]+)\s*(?:per month|monthly|/month|a month)\s*(?:in\s+)?(?:expenses?|spending)?",
    ]
    for pattern in exp_patterns:
        match = re.search(pattern, text_lower)
        if match:
            raw = match.group(1).replace(",", "")
            expenses = int(raw)
            if 500 <= expenses <= 50000:
                extracted["monthly_expenses"] = expenses
                break

    # ── Monthly Contribution ───────────────────────────────────────────────
    contrib_patterns = [
        r"(?:contribute|contributing|save|saving)\s*\$?([\d,]+)\s*(?:per month|monthly|/month|a month)",
        r"\$?([\d,]+)\s*(?:per month|monthly)\s*(?:contribution|towards)",
    ]
    for pattern in contrib_patterns:
        match = re.search(pattern, text_lower)
        if match:
            raw = match.group(1).replace(",", "")
            contrib = int(raw)
            if 50 <= contrib <= 50000:
                extracted["monthly_contribution"] = contrib
                break

    # ── Investment Experience ──────────────────────────────────────────────
    exp_invest_patterns = [
        r"(\d{1,2})\s*years?\s*(?:of\s+)?(?:investing|investment|experience)",
        r"(?:investing|investment\s+experience)\s*(?:of|for)?\s*(\d{1,2})\s*years?",
        r"(?:been investing|started investing)\s*(?:for)?\s*(\d{1,2})\s*years?",
    ]
    for pattern in exp_invest_patterns:
        match = re.search(pattern, text_lower)
        if match:
            yrs = int(match.group(1))
            if 0 <= yrs <= 50:
                extracted["investment_experience_years"] = yrs
                break
    if "investment_experience_years" not in extracted:
        if any(w in text_lower for w in ["new to investing", "beginner", "never invested", "first time", "no experience"]):
            extracted["investment_experience_years"] = 0

    # ── Filing Status ──────────────────────────────────────────────────────
    if any(w in text_lower for w in ["married", "spouse", "wife", "husband", "partner"]):
        extracted["filing_status"] = "married"
    elif any(w in text_lower for w in ["single", "unmarried", "divorced", "widowed"]):
        extracted["filing_status"] = "single"

    # ── Gender ─────────────────────────────────────────────────────────────
    # Be careful — only extract if explicitly stated
    if any(phrase in text_lower for phrase in ["i am a man", "i'm a man", "i am male", "i'm male"]):
        extracted["gender"] = "Male"
    elif any(phrase in text_lower for phrase in ["i am a woman", "i'm a woman", "i am female", "i'm female"]):
        extracted["gender"] = "Female"

    # ── 401(k) / IRA ──────────────────────────────────────────────────────
    if any(w in text_lower for w in ["401k", "401(k)"]):
        extracted["has_401k"] = True
    if any(w in text_lower for w in ["ira", "roth"]):
        extracted["has_ira"] = True

    # ── Dependents ─────────────────────────────────────────────────────────
    dep_patterns = [
        r"(\d)\s*(?:children|kids|dependents|child)",
    ]
    for pattern in dep_patterns:
        match = re.search(pattern, text_lower)
        if match:
            extracted["dependents"] = int(match.group(1))
            break

    return extracted

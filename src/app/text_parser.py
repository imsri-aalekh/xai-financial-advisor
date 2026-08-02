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
        (is_valid, message). True if text is on-topic, with a feedback message.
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
        return False, "Please describe your financial situation: age, income, savings, retirement goals, etc."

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
        topics = ", ".join(
            cat.replace("_", " ").title() for cat in sorted(categories_hit)
        )
        return True, f"Recognised: {topics}"

    if relevance_ratio >= 0.08 or len(categories_hit) >= 1:
        return True, (
            "Partially recognised. Adding your age, income, savings, target "
            "retirement age or risk tolerance will give a better plan."
        )

    return False, (
        "This does not look like a description of your finances. Try mentioning "
        "your age, income, savings, target retirement age, risk tolerance, "
        "debts or investment experience."
    )


# Connective words that may sit between a noun and its amount. Repeating is
# allowed so "expenses are about $3,200" parses as well as "expenses: $3,200";
# a single optional alternative only ever consumed one of the two words.
_FILL = r"(?:\s*(?:are|is|of|at|about|around|roughly|approximately|~|:))*\s*"


def _amount(match: re.Match) -> int | None:
    """Convert a captured money amount into whole dollars.

    Expects a named group `amt` and an optional named group `k`. The multiplier
    is applied only when a literal "k" suffix was captured, rather than being
    guessed from magnitude. The previous logic multiplied any value under
    1,000, so a literal "$500 a month" silently became $500,000.
    """
    try:
        value = int(match.group("amt").replace(",", ""))
    except (ValueError, AttributeError, IndexError):
        return None
    try:
        if match.group("k"):
            value *= 1000
    except IndexError:
        pass  # pattern has no k group
    return value


def extract_fields_from_text(text: str) -> dict[str, Any]:
    """
    Extract structured financial fields from free-text input using regex.

    Returns a dict with only the fields that were detected. The extractor errs
    towards missing a field rather than guessing one: the intake checklist
    shows the client exactly which fields were picked up, so an omission is
    visible and correctable, whereas a confident mis-read is not.
    """
    extracted = {}
    # Normalize smart quotes to straight quotes
    text_lower = text.lower().replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')

    # ── Name ───────────────────────────────────────────────────────────────
    # Matched against the original text, not the lower-cased copy, so the
    # capitalisation is preserved. Requires an alphabetic token so that
    # "I'm 34" cannot be read as a name.
    # The (?i:...) group makes only the lead-in case-insensitive; the captured
    # name stays case-sensitive so it must start with a capital.
    name_patterns = [
        r"(?i:my name(?:'s| is)|i(?:'m| am) called|this is)\s+([A-Z][a-z]{1,19}(?:\s+[A-Z][a-z]{1,19})?)",
        r"(?i:^\s*(?:hi|hello|hey)[,!]?\s*i(?:'m| am))\s+([A-Z][a-z]{1,19})",
    ]
    for pattern in name_patterns:
        match = re.search(pattern, text)
        if match:
            extracted["name"] = match.group(1).strip()
            break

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
        r"(?:income|salary|earn|earning|making|make)" + _FILL + r"\$?(?P<amt>[\d,]+)\s*(?P<k>k)?\b",
        r"\$?(?P<amt>[\d,]+)\s*(?P<k>k)?\s*(?:per year|annually|a year|/year|yearly|annual|income|salary)",
    ]
    for pattern in income_patterns:
        match = re.search(pattern, text_lower)
        if match:
            income = _amount(match)
            if income is not None and 10000 <= income <= 10000000:
                extracted["income"] = income
                break

    # ── Savings ────────────────────────────────────────────────────────────
    # "have" on its own used to anchor this pattern, so "I have 2 kids and
    # $3,000 of debt" registered as $2,000 of savings. A savings-specific noun
    # is now required on one side of the amount or the other.
    savings_patterns = [
        r"(?:savings?|saved\s*up|nest\s*egg|portfolio)" + _FILL + r"\$?(?P<amt>[\d,]+)\s*(?P<k>k)?\b",
        r"(?:have|hold|got|with)\s*(?:about|around|roughly)?\s*\$?(?P<amt>[\d,]+)\s*(?P<k>k)?\s*(?:in\s+)?(?:savings?|saved|invested|investments?|nest\s*egg|the\s+bank)",
        r"\$?(?P<amt>[\d,]+)\s*(?P<k>k)?\s*(?:in\s+)?(?:savings?|saved\s*up|nest\s*egg)\b",
    ]
    for pattern in savings_patterns:
        match = re.search(pattern, text_lower)
        if match:
            savings = _amount(match)
            if savings is not None and 0 < savings <= 10000000:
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
    # Order matters: the intensified phrases must be tested before the plain
    # ones they contain. Previously "aggressive" was checked first, so "very
    # aggressive" scored 75 instead of 90 and the 90 branch was unreachable.
    # Bare "growth" is also gone: "I want steady growth" is not a 75.
    if any(w in text_lower for w in ["very conservative", "very risk averse", "no risk", "very safe"]):
        extracted["risk_tolerance_score"] = 15
    elif any(w in text_lower for w in ["very aggressive", "maximum growth", "max growth", "all in"]):
        extracted["risk_tolerance_score"] = 90
    elif any(w in text_lower for w in ["conservative", "risk averse", "risk-averse", "cautious", "low risk", "play it safe"]):
        extracted["risk_tolerance_score"] = 30
    elif any(w in text_lower for w in ["aggressive", "high risk", "high-risk", "growth-oriented", "growth oriented", "growth focused"]):
        extracted["risk_tolerance_score"] = 75
    elif any(w in text_lower for w in ["moderate", "balanced", "medium risk", "some risk"]):
        extracted["risk_tolerance_score"] = 50

    # ── Debt ───────────────────────────────────────────────────────────────
    debt_patterns = [
        r"(?:debt|owe|owing|loan|loans|mortgage)" + _FILL + r"\$?(?P<amt>[\d,]+)\s*(?P<k>k)?\b",
        r"\$?(?P<amt>[\d,]+)\s*(?P<k>k)?\s*(?:in\s+|of\s+)?(?:debt|loans?|mortgage)",
    ]
    for pattern in debt_patterns:
        match = re.search(pattern, text_lower)
        if match:
            debt = _amount(match)
            if debt is not None and debt > 0:
                extracted["debt_total"] = debt
                break

    # ── Monthly Expenses ───────────────────────────────────────────────────
    # The trailing noun is required in the second pattern. It used to be
    # optional, so any "$2,000 a month", including a contribution, was read
    # as spending.
    exp_patterns = [
        r"(?:spend|spending|expenses?|outgoings|bills)" + _FILL + r"\$?([\d,]+)\s*(?:per month|monthly|/month|a month)?\b",
        r"\$?([\d,]+)\s*(?:per month|monthly|/month|a month)\s*(?:in\s+|on\s+|of\s+)?(?:expenses?|spending|costs|bills)",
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
        r"(?:contribute|contributing|contribution\s+of|put\s+away|putting\s+away|set\s+aside|save|saving|invest|investing)\s*(?:about|around|roughly)?\s*\$?([\d,]+)\s*(?:per month|monthly|/month|a month|each month|every month)",
        r"\$?([\d,]+)\s*(?:per month|monthly|a month|each month)\s*(?:in\s+)?(?:contribution|contributions|towards|into)",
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
    # Be careful: only extract if explicitly stated
    if any(phrase in text_lower for phrase in ["i am a man", "i'm a man", "i am male", "i'm male"]):
        extracted["gender"] = "Male"
    elif any(phrase in text_lower for phrase in ["i am a woman", "i'm a woman", "i am female", "i'm female"]):
        extracted["gender"] = "Female"

    # ── 401(k) / IRA ──────────────────────────────────────────────────────
    if any(w in text_lower for w in ["401k", "401(k)"]):
        extracted["has_401k"] = True
    # Word-bounded: a bare `"ira" in text` substring test also fires on
    # "spiral", "admiral" and "Iran".
    if re.search(r"\b(?:ira|iras|roth)\b", text_lower):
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

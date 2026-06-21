"""
Market Event Simulator & Proactive Explainer
==============================================
NSARA-Dx Module 5. Simulates market events and generates proactive
explanations — notifying users BEFORE portfolio actions rather
than justifying them AFTER the fact.

This directly addresses Gap 4 (Static Explanations for Dynamic Markets)
from the Literature Survey. No reviewed paper provides continuous,
streaming explanations tied to real-world events.

For thesis demo purposes, events are simulated rather than sourced
from a live feed. The explanation logic is identical to what would
power a production system.

References:
    - Gap 4 from Literature Survey (2024–2026)
    - Green (2025) — Dynamic personalization (Paper 18)
"""

from typing import Any
import random


# ── Predefined Market Event Scenarios ─────────────────────────────────────────

MARKET_EVENTS = [
    {
        "event_id": "EVT-001",
        "headline": "ECB Raises Interest Rates by 25 Basis Points",
        "category": "monetary_policy",
        "severity": "moderate",
        "affected_assets": ["bonds", "reits"],
        "impact_direction": {"bonds": "positive", "reits": "negative"},
        "description": (
            "The European Central Bank has raised its benchmark interest rate "
            "by 25 basis points to combat persistent inflation. Bond yields "
            "are expected to rise, benefiting new fixed-income investments "
            "but reducing the value of existing bond holdings."
        ),
    },
    {
        "event_id": "EVT-002",
        "headline": "US Tech Sector Drops 5% on AI Regulation Fears",
        "category": "sector_shock",
        "severity": "high",
        "affected_assets": ["us_stocks"],
        "impact_direction": {"us_stocks": "negative"},
        "description": (
            "Major US tech indices fell sharply after proposed legislation "
            "to regulate AI development. Companies like NVIDIA and Microsoft "
            "led the decline. The broader S&P 500 was down 2.1%."
        ),
    },
    {
        "event_id": "EVT-003",
        "headline": "Emerging Markets Rally on Strong GDP Data",
        "category": "macro_positive",
        "severity": "low",
        "affected_assets": ["intl_stocks"],
        "impact_direction": {"intl_stocks": "positive"},
        "description": (
            "Emerging market indices rose 3.2% after better-than-expected "
            "GDP growth data from India and Brazil. International equity "
            "funds are seeing renewed investor interest."
        ),
    },
    {
        "event_id": "EVT-004",
        "headline": "Federal Reserve Signals Potential Rate Cuts in Q3",
        "category": "monetary_policy",
        "severity": "moderate",
        "affected_assets": ["bonds", "us_stocks", "reits"],
        "impact_direction": {
            "bonds": "negative_yield",
            "us_stocks": "positive",
            "reits": "positive",
        },
        "description": (
            "The Federal Reserve chair indicated that rate cuts may be "
            "appropriate later this year if inflation continues to moderate. "
            "Equity markets responded positively, while bond yields dipped."
        ),
    },
    {
        "event_id": "EVT-005",
        "headline": "Global Inflation Exceeds Expectations at 4.2%",
        "category": "inflation_shock",
        "severity": "high",
        "affected_assets": ["bonds", "cash"],
        "impact_direction": {"bonds": "negative", "cash": "eroded"},
        "description": (
            "Global consumer price inflation came in at 4.2%, exceeding "
            "the 3.8% consensus forecast. This raises concerns about the "
            "real purchasing power of fixed-income and cash-heavy portfolios."
        ),
    },
]


def simulate_market_event(event_id: str | None = None) -> dict[str, Any]:
    """
    Simulate a market event for demo purposes.

    Args:
        event_id: Specific event to simulate. If None, selects randomly.

    Returns:
        Market event dictionary.
    """
    if event_id:
        for event in MARKET_EVENTS:
            if event["event_id"] == event_id:
                return event
        # Not found, return random
    return random.choice(MARKET_EVENTS)


def generate_proactive_explanation(
    event: dict[str, Any],
    client: dict[str, Any],
    portfolio: dict[str, Any],
) -> dict[str, Any]:
    """
    Generate a proactive explanation for a market event.

    Instead of explaining AFTER a portfolio change, this module
    explains BEFORE — telling the user what's happening in the
    market and what the system might do about it.

    Args:
        event: Market event data.
        client: Client profile.
        portfolio: Current portfolio allocation.

    Returns:
        Proactive explanation with event context and portfolio impact.
    """
    literacy = client.get("literacy_level", 3)
    allocation = portfolio.get("allocation", {})

    # Calculate portfolio exposure to affected assets
    affected_exposure = {}
    total_affected = 0.0
    for asset in event.get("affected_assets", []):
        weight = allocation.get(asset, 0.0)
        affected_exposure[asset] = round(weight * 100, 1)
        total_affected += weight

    # Generate explanation based on literacy level
    if literacy <= 2:
        explanation = _generate_simple_explanation(event, client, affected_exposure, total_affected)
    elif literacy >= 4:
        explanation = _generate_technical_explanation(event, client, affected_exposure, total_affected)
    else:
        explanation = _generate_standard_explanation(event, client, affected_exposure, total_affected)

    return {
        "event": event,
        "portfolio_exposure": affected_exposure,
        "total_affected_pct": round(total_affected * 100, 1),
        "explanation": explanation,
        "action_required": total_affected > 0.20,  # Flag if >20% of portfolio affected
    }


def _generate_simple_explanation(
    event: dict, client: dict, exposure: dict, total: float
) -> str:
    """Generate beginner-friendly proactive explanation."""
    name = client.get("name", "there").split()[0]
    lines = [
        f"📢 Hey {name}! Here's something happening in the markets:",
        f"",
        f"📰 {event['headline']}",
        f"",
        f"What does this mean for you?",
    ]

    if total < 0.05:
        lines.append(f"Good news — this barely affects your investments! 😊")
        lines.append(f"Only about {total*100:.0f}% of your portfolio is in the affected area.")
    elif total < 0.20:
        lines.append(f"This affects a small part of your investments ({total*100:.0f}%).")
        lines.append(f"We're keeping an eye on it, but no changes needed right now.")
    else:
        lines.append(f"This does affect a significant chunk of your investments ({total*100:.0f}%).")
        lines.append(f"We may need to make some adjustments to keep your plan on track.")
        lines.append(f"We'll let you know before making any changes.")

    lines.append(f"\nYour goals ({', '.join(client.get('goals', []))}) remain our top priority. 🎯")
    return "\n".join(lines)


def _generate_standard_explanation(
    event: dict, client: dict, exposure: dict, total: float
) -> str:
    """Generate intermediate-level proactive explanation."""
    lines = [
        f"📢 Market Alert for {client.get('name', 'Client')}",
        f"",
        f"📰 {event['headline']}",
        f"   {event['description']}",
        f"",
        f"Portfolio Impact:",
    ]

    for asset, pct in exposure.items():
        direction = event.get("impact_direction", {}).get(asset, "unknown")
        emoji = "📈" if "positive" in direction else "📉" if "negative" in direction else "➡️"
        lines.append(f"   {emoji} {asset}: {pct}% of your portfolio ({direction})")

    lines.append(f"\n   Total exposure to affected assets: {total*100:.1f}%")

    if total > 0.20:
        lines.append(f"\n⚠️  Significant exposure detected. Monitoring for potential rebalancing.")
    else:
        lines.append(f"\n✅ Limited exposure. No immediate action recommended.")

    return "\n".join(lines)


def _generate_technical_explanation(
    event: dict, client: dict, exposure: dict, total: float
) -> str:
    """Generate expert-level proactive explanation."""
    lines = [
        f"📢 MARKET EVENT ALERT — {event['event_id']}",
        f"   Category: {event['category']} | Severity: {event['severity']}",
        f"   {event['headline']}",
        f"",
        f"Portfolio Exposure Analysis:",
    ]

    for asset, pct in exposure.items():
        direction = event.get("impact_direction", {}).get(asset, "unknown")
        lines.append(f"   • {asset}: {pct}% allocation (impact: {direction})")

    lines.append(f"   Total affected: {total*100:.1f}% of portfolio")
    lines.append(f"")

    if total > 0.20:
        lines.append(f"   Action: REVIEW_RECOMMENDED — exposure exceeds 20% threshold")
        lines.append(f"   Potential trigger for Rule R-03 (diversification) if sustained")
    else:
        lines.append(f"   Action: MONITOR — below rebalancing threshold")

    return "\n".join(lines)

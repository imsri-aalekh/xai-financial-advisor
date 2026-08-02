"""
Plotly chart builders
======================
Every chart in the app is constructed here so the palette and light-theme
layout stay consistent. The previous implementation inlined `font=dict(
color='white')` and dark gridlines in each chart against a light page, which
made all labels invisible; routing everything through `theme.plotly_layout()`
prevents that from recurring.

Colour language, from the dashboard mockup: navy and emerald with greys, no
third accent. Emerald reads positive, navy reads negative or structural.
"""

from __future__ import annotations

import plotly.graph_objects as go

from src.app import theme
from src.config import ASSET_PARAMS


def allocation_donut(allocation: dict[str, float], equity_pct: float) -> go.Figure:
    """Portfolio donut with total equity called out in the hole."""
    labels = [ASSET_PARAMS.get(key, {}).get("label", key) for key in allocation]
    values = [weight * 100 for weight in allocation.values()]

    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.62,
            sort=False,
            marker={
                "colors": theme.CHART_COLORS[: len(values)],
                "line": {"color": theme.SURFACE, "width": 2},
            },
            textinfo="percent",
            textposition="outside",
            textfont={"size": 12, "color": theme.NAVY},
            hovertemplate="<b>%{label}</b><br>%{value:.1f}% of portfolio<extra></extra>",
        )
    )
    fig.update_layout(
        **theme.plotly_layout(
            height=320,
            margin={"t": 20, "b": 20, "l": 10, "r": 10},
            showlegend=True,
            legend={
                "orientation": "h",
                "yanchor": "top",
                "y": -0.02,
                "x": 0.5,
                "xanchor": "center",
                "font": {"size": 11},
            },
            annotations=[
                {
                    "text": f"<b>{equity_pct:.0f}%</b><br>"
                            f"<span style='font-size:11px'>equity</span>",
                    "x": 0.5,
                    "y": 0.5,
                    "font": {"size": 22, "color": theme.NAVY},
                    "showarrow": False,
                }
            ],
        )
    )
    return fig


def shap_bars(sorted_features: list[dict]) -> go.Figure:
    """Diverging attribution bars: emerald raises risk capacity, navy lowers it."""
    features = [item["feature"] for item in sorted_features]
    values = [item["shap_value"] for item in sorted_features]
    colors = [theme.CHART_POS if v > 0 else theme.CHART_NEG for v in values]
    span = max((abs(v) for v in values), default=1.0) * 1.35

    fig = go.Figure(
        go.Bar(
            x=values,
            y=features,
            orientation="h",
            marker={"color": colors},
            text=[f"{v:+.2f}" for v in values],
            textposition="outside",
            textfont={"size": 11, "color": theme.MUTED},
            hovertemplate="<b>%{y}</b><br>Contribution: %{x:+.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        **theme.plotly_layout(
            height=300,
            margin={"t": 10, "b": 40, "l": 10, "r": 40},
            xaxis={
                "title": {"text": "Effect on risk score", "font": {"size": 11}},
                "range": [-span, span],
                "zerolinecolor": theme.GREY_MID,
                "zerolinewidth": 1,
            },
            yaxis={"autorange": "reversed", "gridcolor": "rgba(0,0,0,0)"},
            showlegend=False,
        )
    )
    return fig


def monte_carlo_bars(percentiles: dict, target: float) -> go.Figure:
    """Terminal-wealth percentiles with the target portfolio marked."""
    # Plain-language axis. "P10" is meaningless to anyone outside finance; the
    # useful reading is "if markets treat you badly, you land here".
    labels = [
        "Bad markets<br><span style='font-size:10px'>worst 1 in 10</span>",
        "Poor markets<br><span style='font-size:10px'>worst 1 in 4</span>",
        "Typical<br><span style='font-size:10px'>middle outcome</span>",
        "Good markets<br><span style='font-size:10px'>best 1 in 4</span>",
        "Great markets<br><span style='font-size:10px'>best 1 in 10</span>",
    ]
    values = [
        percentiles.get("p10", 0),
        percentiles.get("p25", 0),
        percentiles.get("p50_median", 0),
        percentiles.get("p75", 0),
        percentiles.get("p90", 0),
    ]
    # Shade by whether the scenario clears the target rather than by rank.
    colors = [theme.GREEN if v >= target else theme.NAVY_SOFT for v in values]

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker={"color": colors},
            text=[f"${v:,.0f}" for v in values],
            textposition="outside",
            textfont={"size": 10, "color": theme.MUTED},
            hovertemplate="<b>%{x}</b><br>$%{y:,.0f}<extra></extra>",
        )
    )
    if target:
        fig.add_hline(
            y=target,
            line_dash="dash",
            line_color=theme.AMBER,
            line_width=2,
            annotation_text=f"Target ${target:,.0f}",
            annotation_position="top left",
            annotation_font={"color": theme.AMBER_TEXT, "size": 11},
        )
    fig.update_layout(
        **theme.plotly_layout(
            height=340,
            margin={"t": 40, "b": 40},
            yaxis={"title": {"text": "Portfolio at retirement", "font": {"size": 11}}},
            xaxis={"gridcolor": "rgba(0,0,0,0)"},
            showlegend=False,
        )
    )
    return fig


def readiness_gauge(success_pct: float) -> go.Figure:
    """Headline retirement-readiness dial: the single number that leads the plan."""
    if success_pct >= 75:
        colour = theme.GREEN
    elif success_pct >= 50:
        colour = theme.AMBER
    else:
        colour = theme.RED

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=success_pct,
            number={"suffix": "%", "font": {"size": 40, "color": theme.NAVY}},
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                    "tickcolor": theme.BORDER,
                    "tickfont": {"size": 10, "color": theme.MUTED},
                },
                "bar": {"color": colour, "thickness": 0.72},
                "bgcolor": theme.SUBTLE,
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 50], "color": theme.RED_TINT},
                    {"range": [50, 75], "color": theme.AMBER_TINT},
                    {"range": [75, 100], "color": theme.GREEN_BG},
                ],
                # No `threshold` marker. It drew an unlabelled black tick at 75
                # which, on a dial reading 0%, looked like a stray artefact or a
                # second needle. The 75% line is stated in words underneath
                # instead, where it can actually be explained.
            },
        )
    )
    fig.update_layout(**theme.plotly_layout(height=210, margin={"t": 20, "b": 10, "l": 30, "r": 30}))
    return fig


def whatif_comparison(baseline: float, adjusted: float) -> go.Figure:
    """Two-bar before/after for the live what-if sliders.

    Near-zero values are drawn with a visible stub. At 0.1% a true-to-scale bar
    is a hairline against a 0-100 axis and reads as a rendering fault rather
    than as "this plan almost never works"; the label carries the real number.
    """
    floor = 1.2
    heights = [max(baseline, floor), max(adjusted, floor)]
    fig = go.Figure(
        go.Bar(
            x=["Current plan", "With your changes"],
            y=heights,
            marker={"color": [theme.GREY_MID, theme.GREEN if adjusted >= baseline else theme.RED]},
            text=[f"{baseline:.1f}%", f"{adjusted:.1f}%"],
            textposition="outside",
            textfont={"size": 13, "color": theme.NAVY},
            width=[0.45, 0.45],
            customdata=[baseline, adjusted],
            hovertemplate="<b>%{x}</b><br>%{customdata:.1f}% chance of success<extra></extra>",
        )
    )
    fig.update_layout(
        **theme.plotly_layout(
            height=260,
            # Headroom for the outside labels. At [0, 105] a bar near 100%
            # pushed its own label off the top of the plot area.
            margin={"t": 42, "b": 30},
            yaxis={
                "range": [0, 122],
                "tick0": 0,
                "dtick": 25,
                "title": {"text": "Chance of success", "font": {"size": 11}},
            },
            xaxis={"gridcolor": "rgba(0,0,0,0)"},
            showlegend=False,
        )
    )
    return fig

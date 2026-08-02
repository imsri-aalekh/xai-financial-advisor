"""
Reusable UI components
=======================
Presentation helpers shared by every page, so the visual language lives in one
place. Anything that renders a repeated shape (a KPI tile, a titled panel, a
compliance row) belongs here rather than as inline HTML in a page.

The form renderer is schema-driven: it walks `session.FIELDS` and emits the
right widget for each `kind`. Widgets are bound with `key=` only and never
receive `value=`, which is what keeps the +/- steppers stable.
"""

from __future__ import annotations

import html
import re
from contextlib import contextmanager
from typing import Any, Iterable

import streamlit as st

from src.app import session, theme


# Passed to every st.plotly_chart. The Plotly modebar (zoom/pan/camera) floats
# over the top-right of the plot, overlapping bar labels, and nothing on these
# charts benefits from panning.
CHART_CONFIG = {"displayModeBar": False, "staticPlot": False}


def _esc(value: Any) -> str:
    """Escape untrusted text before it goes into an HTML string."""
    return html.escape(str(value), quote=True)


# Emoji and pictographs. The agent's tool layer decorates strings ("STRONG ✅",
# "📌 Consider opening a Roth IRA") which collides with this UI's own status
# marks and reads as clutter next to them.
_GLYPHS = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF"
    "\U00002B00-\U00002BFF\U0000FE0F\U000020E3\U00002190-\U000021FF]+"
)


def no_math(text: Any) -> str:
    """Escape dollar signs for plain-text Markdown.

    Streamlit reads `$…$` as LaTeX, so two money amounts in one caption render
    the span between them as italic serif maths. Only needed outside HTML;
    inside a tag the pairing does not apply.
    """
    return str(text).replace("$", r"\$")


def plain(text: Any) -> str:
    """Strip decorative glyphs from backend text, then escape it."""
    return _esc(_GLYPHS.sub("", str(text)).strip(" :-—"))


def _markup(html_string: str) -> None:
    """Render an HTML fragment.

    Collapses the fragment to a single line first. Markdown treats any line
    indented four or more spaces after a blank line as a code block, so an
    indented multi-line f-string whose interpolation happens to be empty
    (`{badge}` with no icon, say) silently renders as literal source. Emitting
    one unindented line makes that impossible.
    """
    st.markdown(
        " ".join(part.strip() for part in html_string.split("\n") if part.strip()),
        unsafe_allow_html=True,
    )


# ── Layout chrome ─────────────────────────────────────────────────────────────
def app_header(brand: str = "PCA-MSE Retirement Advisor") -> None:
    """White header bar: product name left, dissertation attribution right."""
    _markup(
        f"""
        <div class="apphead">
            <div class="brand">{_esc(brand)}</div>
            <div class="attrib">
                Aalekh Srivastava<span class="sep">|</span>BITS Pilani WILP<span class="sep">|</span>M.Tech AI &amp; ML Dissertation
            </div>
        </div>
        """)


def hero(headline: str, brushed: str, sub: str) -> None:
    """Centred hero with a green brush stroke under `brushed`."""
    _markup(
        f"""
        <div class="hero">
            <h1>{_esc(headline)} <span class="brush">{_esc(brushed)}</span></h1>
            <p class="sub">{sub}</p>
        </div>
        """)


def hero_stats(stats: Iterable[tuple[str, str]]) -> None:
    """Row of headline figures under the hero. Each item is (value, label)."""
    items = "".join(
        f'<div class="hstat"><div class="v">{value}</div>'
        f'<div class="l">{_esc(label)}</div></div>'
        for value, label in stats
    )
    st.markdown(f'<div class="hstats">{items}</div>', unsafe_allow_html=True)


def section(title: str, eyebrow: str = "", desc: str = "") -> None:
    """Section heading with optional eyebrow label and description."""
    parts = ['<div class="sect">']
    if eyebrow:
        parts.append(f'<div class="eyebrow">{_esc(eyebrow)}</div>')
    parts.append(f"<h2>{_esc(title)}</h2>")
    if desc:
        parts.append(f"<p>{desc}</p>")
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


@contextmanager
def panel(title: str = "", note: str = ""):
    """Bordered card that can hold real Streamlit widgets and charts.

    Uses `st.container(border=True)` rather than a markdown `<div>`, because
    charts cannot be nested inside injected HTML.
    """
    box = st.container(border=True)
    with box:
        if title:
            note_html = f'<span class="note">{_esc(note)}</span>' if note else ""
            st.markdown(
                f'<div class="panel-title">{_esc(title)}{note_html}</div>',
                unsafe_allow_html=True,
            )
        yield box


def kpi(
    label: str,
    value: str,
    sub: str = "",
    tone: str = "navy",
    icon: str = "",
    small: bool = False,
    hint: str = "",
) -> None:
    """KPI tile with an accent bar and optional icon badge.

    tone: navy | green | amber | red
    hint: a plain-English sentence shown under the figure, in its own colour.
          Anything a reader outside finance would not understand at a glance
          should carry one. Explaining the term where it appears beats a
          glossary the reader has to go looking for.
    """
    tone_class = "" if tone == "navy" else f" {tone}"
    badge = f'<div class="badge">{icon}</div>' if icon else ""
    sub_html = f'<div class="s">{_esc(sub)}</div>' if sub else ""
    hint_html = f'<div class="hint">{_esc(hint)}</div>' if hint else ""
    size = " sm" if small else ""
    _markup(
        f"""
        <div class="kpi{tone_class}">
            {badge}
            <div class="l">{_esc(label)}</div>
            <div class="v{size}">{_esc(value)}</div>
            {sub_html}
            {hint_html}
        </div>
        """)


def stat_strip(stats: Iterable[tuple]) -> None:
    """Flat row of supporting figures: one card, no accents, no colour.

    For descriptive numbers that qualify a headline rather than compete with
    it. Each item is (label, value, note) or (label, value, note, hint), where
    `hint` is a plain-English explanation rendered in its own colour beneath.
    """
    cells = []
    for item in stats:
        label, value, note = item[0], item[1], item[2]
        hint = item[3] if len(item) > 3 else ""
        hint_html = f'<div class="hint">{_esc(hint)}</div>' if hint else ""
        cells.append(
            f'<div class="stat"><div class="l">{_esc(label)}</div>'
            f'<div class="v">{_esc(value)}</div>'
            f'<div class="n">{_esc(note)}</div>{hint_html}</div>'
        )
    st.markdown(f'<div class="strip">{"".join(cells)}</div>', unsafe_allow_html=True)


def pill(text: str, tone: str = "info") -> str:
    """Inline status pill. Returns HTML for embedding, does not render."""
    return f'<span class="pill pill-{tone}">{_esc(text)}</span>'


def or_divider(text: str = "or") -> None:
    st.markdown(f'<div class="ordiv">{_esc(text)}</div>', unsafe_allow_html=True)


def disclaimer() -> None:
    """Research-prototype notice. Shown wherever advice is presented."""
    _markup(
        """
        <div class="disclaim">
            <strong>Research prototype, not financial advice.</strong>
            This tool accompanies an M.Tech dissertation on explainable, compliant
            AI advice. Figures come from a Gradient Boosting model trained on
            5,000 <em>synthetic</em> profiles and a 1,000-path Monte Carlo
            simulation. Nothing here is a recommendation to buy or sell, and no
            output has been reviewed by a licensed adviser. Consult a regulated
            professional before acting on any retirement decision.
        </div>
        """)


# ── Schema-driven inputs ──────────────────────────────────────────────────────
def render_field(field: dict, *, on_change=None) -> None:
    """Emit the widget for one schema field.

    Bound with `key=` only. Passing `value=` alongside `key=` gives the widget
    two sources of truth, which is one of the two causes of the stepper
    flicker this rewrite fixes.
    """
    kind = field["kind"]
    label = session.label_for(field)   # appends " *" when required
    ss = field["ss"]
    common = {"key": ss, "on_change": on_change}
    if field.get("help"):
        common["help"] = field["help"]

    if kind == "text":
        st.text_input(label, placeholder=field.get("placeholder", ""), **common)
    elif kind == "select":
        st.selectbox(label, field["options"], **common)
    elif kind == "bool":
        st.checkbox(label, **common)
    elif kind == "slider":
        st.slider(label, field["min"], field["max"], step=field["step"], **common)
    elif kind == "money":
        st.number_input(
            f"{label} ($)",
            min_value=field["min"],
            max_value=field["max"],
            step=field["step"],
            format="%d",
            **common,
        )
    elif kind == "int":
        st.number_input(
            label,
            min_value=field["min"],
            max_value=field["max"],
            step=field["step"],
            format="%d",
            **common,
        )
    elif kind == "float":
        suffix = field.get("suffix", "")
        st.number_input(
            f"{label} ({suffix})" if suffix else label,
            min_value=field["min"],
            max_value=field["max"],
            step=field["step"],
            **common,
        )


def render_group(group: str, *, columns: int = 1, on_change=None) -> None:
    """Render every field in a schema group, optionally across columns."""
    fields = [f for f in session.FIELDS if f["group"] == group]
    if columns <= 1:
        for field in fields:
            render_field(field, on_change=on_change)
        return
    cols = st.columns(columns)
    for index, field in enumerate(fields):
        with cols[index % columns]:
            render_field(field, on_change=on_change)


# ── The persistent field checklist ────────────────────────────────────────────
def render_checklist(detected: dict[str, Any], *, title: str = "What we picked up") -> None:
    """Field checklist that stays visible while the client types.

    A placeholder cannot do this job. It disappears on the first keystroke,
    taking the client's context with it. This panel sits beside the text box
    instead, listing every field and ticking each one off with its parsed
    value, so the context is always on screen and the client can see the
    parser working.
    """
    tracked = session.TRACKED
    found = sum(1 for f in tracked if f["key"] in detected)

    rows: list[str] = []
    for group in session.GROUPS:
        group_fields = [f for f in tracked if f["group"] == group]
        if not group_fields:
            continue
        rows.append(f'<div class="chk-group">{_esc(group)}</div>')
        for field in group_fields:
            is_on = field["key"] in detected
            value = session.format_value(field, detected[field["key"]]) if is_on else "n/a"
            state = "chk-on" if is_on else "chk-off"
            mark = "✓ " if is_on else ""
            rows.append(
                f'<div class="chk-row {state}">'
                f'<span class="k">{_esc(field["label"])}</span>'
                f'<span class="chk-val">{mark}{_esc(value)}</span>'
                f"</div>"
            )

    _markup(
        f"""
        <div class="chk">
            <div class="chk-head">
                <span class="t">{_esc(title)}</span>
                <span class="c">{found} / {len(tracked)}</span>
            </div>
            {''.join(rows)}
        </div>
        """)


# ── Compliance ────────────────────────────────────────────────────────────────
_VERDICT_STYLE = {
    "PASS": ("rule-pass", "✓", "ok"),
    "FAIL": ("rule-fail", "✕", "bad"),
    "WARNING": ("rule-warn", "!", "warn"),
}


def rule_row(entry: dict) -> None:
    """Full compliance row: verdict, rule id, description, citation, remedy."""
    verdict = entry.get("verdict", "WARNING")
    css, icon, _ = _VERDICT_STYLE.get(verdict, _VERDICT_STYLE["WARNING"])
    remedy = entry.get("remediation")
    remedy_html = f'<span class="fix">Remedy: {_esc(remedy)}</span>' if remedy else ""
    ref = entry.get("regulatory_ref", "")
    ref_html = f'<span class="ref">({_esc(ref)})</span>' if ref else ""
    _markup(
        f"""
        <div class="rule {css}">
            <span class="id">{icon} [{_esc(entry.get('rule_id', '?'))}]</span>
            <span class="desc">{_esc(entry.get('description', ''))}</span>
            {ref_html}
            {remedy_html}
        </div>
        """)


def check_list(entries: list[dict], limit: int | None = None) -> None:
    """Compact green-tick compliance list, as in the goal-based mockup."""
    shown = entries if limit is None else entries[:limit]
    rows = []
    for entry in shown:
        verdict = entry.get("verdict", "WARNING")
        _, icon, tone = _VERDICT_STYLE.get(verdict, _VERDICT_STYLE["WARNING"])
        rows.append(
            f'<div class="ckrow {tone}"><span class="mark">{icon}</span>'
            f'<span class="txt">{_esc(entry.get("description", ""))} '
            f'<span class="ref">{_esc(entry.get("rule_id", ""))}</span></span></div>'
        )
    st.markdown(f'<div class="cklist">{"".join(rows)}</div>', unsafe_allow_html=True)


# ── Glossary ──────────────────────────────────────────────────────────────────
# Every term the interface uses that a non-finance reader would not know.
# Definitions lead with the plain meaning and only then give the mechanism.
GLOSSARY: list[tuple[str, str]] = [
    (
        "Success probability",
        "The share of simulated futures in which your money lasts through "
        "retirement without running out. 98% means that in 980 of 1,000 "
        "simulated futures you were fine, and in 20 you fell short. It is not a "
        "promise; it is how often this plan worked across many runs of luck.",
    ),
    (
        "1,000 possible futures (Monte Carlo)",
        "Nobody knows what markets will do, so instead of guessing one number we "
        "run the plan 1,000 times, each time drawing a different random sequence "
        "of yearly returns from a realistic range. That gives a spread of "
        "outcomes rather than a single false-precision figure. Named after the "
        "casino, because it relies on repeated random sampling.",
    ),
    (
        "Median (the typical outcome)",
        "Line all 1,000 futures up from worst to best and take the middle one. "
        "Half turned out better, half worse. Preferred over the average because "
        "a handful of extreme runs would drag an average upward and flatter the "
        "plan.",
    ),
    (
        "Target portfolio",
        "How much you need saved on the day you retire. We set it so you could "
        "live on 80% of your current pay, drawing out 4% of your savings each "
        "year. Both figures are standard planning assumptions, not laws. See "
        "the Projections tab, where they are spelled out.",
    ),
    (
        "Income replacement",
        "Your projected retirement income as a percentage of what you earn now. "
        "100% means you could maintain your current standard of living; 180% "
        "means the plan projects considerably more than you live on today. "
        "Below about 70% usually means a real drop in lifestyle.",
    ),
    (
        "Glide path",
        "Shifting money out of shares and into bonds as retirement approaches. "
        "At 30 a market crash has decades to recover; at 64 it does not. The "
        "allocation therefore gets more cautious automatically with age, rather "
        "than staying fixed.",
    ),
    (
        "Volatility",
        "How much the portfolio's value swings up and down year to year. Higher "
        "volatility means a bumpier ride for the same average return.",
    ),
    (
        "Sharpe ratio",
        "Return earned per unit of risk taken. It lets you compare two "
        "portfolios fairly: a higher Sharpe ratio means you were paid more for "
        "the bumpiness you endured. Above roughly 0.3 is respectable.",
    ),
    (
        "Effective vs marginal tax rate",
        "The marginal rate is what you pay on your next dollar earned; the "
        "effective rate is what you actually pay across all your income. They "
        "differ because earnings are taxed in bands: only the top slice is "
        "taxed at the marginal rate, so the effective rate is always lower.",
    ),
    (
        "Percentage point",
        "The plain difference between two percentages. Going from 90% to 92% is "
        "a rise of 2 percentage points, not 2 percent. Used to avoid the "
        "ambiguity of 'a 2% increase'.",
    ),
    (
        "Counterfactual",
        "An answer to 'what would have had to be different?'. Rather than only "
        "stating your result, the system finds the smallest single change "
        "(£X more per month, retiring a year later) that would alter the "
        "outcome, so the advice is actionable rather than descriptive.",
    ),
    (
        "Risk score attribution",
        "A breakdown of how the risk score was reached. Start from a neutral 50 "
        "and every factor adds or subtracts points until you reach the final "
        "figure, so no part of the score is unexplained.",
    ),
]


def glossary(expanded: bool = False) -> None:
    """Plain-English definitions of every term the interface uses."""
    with st.expander("Plain English: what these terms mean", expanded=expanded):
        rows = "".join(
            f'<div style="margin-bottom:0.9rem">'
            f'<div style="font-weight:700;color:{theme.NAVY};font-size:0.92rem">{_esc(term)}</div>'
            f'<div style="color:{theme.MUTED};font-size:0.87rem;line-height:1.6">{_esc(text)}</div>'
            f"</div>"
            for term, text in GLOSSARY
        )
        st.markdown(rows, unsafe_allow_html=True)


# ── Page bootstrap ────────────────────────────────────────────────────────────
def bootstrap() -> None:
    """Inject the stylesheet and seed state. First call on every page."""
    theme.inject()
    session.init()

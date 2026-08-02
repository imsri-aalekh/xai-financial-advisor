"""
Design System — PCA-MSE Retirement Advisor
============================================
Single source of truth for colour, type, spacing and chart styling.

Direction follows the two approved mockups:

  * goal_based_design  — light centred hero, "Plan for your Retirement" with a
    green brush stroke under the keyword, then one white card carrying the
    "Describe in Text | Enter Manually" either/or intake.
  * dashboard_design   — white app header with the dissertation attribution
    right-aligned, accordion input groups in the sidebar, an underlined tab
    bar (Overview | Explainability | Compliance | Projections), a KPI row with
    alternating navy/emerald accent bars, and restrained navy+emerald+grey
    charts.

Navy carries structure and hierarchy; emerald carries every action and every
positive signal. There is deliberately no third accent hue.

Usage:
    from src.app import theme
    theme.inject()                      # once per page, after set_page_config
    fig.update_layout(**theme.plotly_layout(height=340))
"""

from __future__ import annotations


# ── Palette ───────────────────────────────────────────────────────────────────
NAVY = "#0F295B"        # brand, headings, structure  (hex taken from the mockup)
NAVY_DEEP = "#0A1D42"   # hover / darkest surface
NAVY_SOFT = "#1B4079"   # secondary navy for charts

GREEN = "#2BB07F"       # primary action + positive (mockup CTA colour)
GREEN_DARK = "#1E9068"  # hover state
GREEN_TEXT = "#178059"  # accessible green for text on white
GREEN_LIGHT = "#A8D9C3" # tints, secondary chart band

AMBER = "#E39A18"       # caution
RED = "#E04F4F"         # negative, failure
VIOLET = "#7C5CE0"      # PCA-MSE extension markers (modules 3 & 4)

CANVAS = "#F4F7FA"      # page background
SURFACE = "#FFFFFF"     # cards
SUBTLE = "#F8FAFC"      # inset panels
BORDER = "#E3E9F0"      # hairlines
MUTED = "#6B7A90"       # secondary text
FAINT = "#9AA8B8"       # tertiary text

GREY_MID = "#8E9AA8"    # chart grey
GREY_LIGHT = "#C4CCD6"  # chart grey, lighter

# Tinted status backgrounds
GREEN_BG = "#E9F8F1"
AMBER_BG = "#FDF4E3"
RED_BG = "#FDEDED"
NAVY_BG = "#EDF1F8"
VIOLET_BG = "#F1EDFC"

# Accessible status text on white, and the flatter tints used for chart bands
AMBER_TEXT = "#A56A00"
RED_TEXT = "#B32B2B"
RED_TINT = "#FBEAEA"
AMBER_TINT = "#FCF3E3"

RADIUS = "14px"
RADIUS_SM = "10px"

# Ordered to match ALLOCATION_TARGETS:
# us_stocks, intl_stocks, bonds, reits, cash — navy + emerald + greys, as the
# mockup donut shows. Not the five-colour rainbow the old charts used.
CHART_COLORS = [NAVY, GREEN, NAVY_SOFT, GREEN_LIGHT, GREY_LIGHT]

# Diverging pair for SHAP bars: emerald increases, navy decreases.
CHART_POS = GREEN
CHART_NEG = NAVY

FONT_STACK = "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
MONO_STACK = "'SFMono-Regular', 'JetBrains Mono', Menlo, Consolas, monospace"


# ── Plotly ────────────────────────────────────────────────────────────────────
def plotly_layout(**overrides) -> dict:
    """Light-theme Plotly layout. Spread into `fig.update_layout()`.

    The previous charts hardcoded `font=dict(color='white')` and dark
    gridlines against a light page, which made every label invisible. Always
    theme charts through here so that cannot recur.
    """
    base = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"color": NAVY, "family": FONT_STACK, "size": 12},
        "margin": {"t": 30, "b": 30, "l": 20, "r": 20},
        "hoverlabel": {
            "bgcolor": SURFACE,
            "bordercolor": BORDER,
            "font": {"color": NAVY, "family": FONT_STACK, "size": 12},
        },
        "xaxis": {"gridcolor": BORDER, "zerolinecolor": BORDER, "linecolor": BORDER},
        "yaxis": {"gridcolor": BORDER, "zerolinecolor": BORDER, "linecolor": BORDER},
    }
    for key, value in overrides.items():
        # Merge one level deep so callers can override just `xaxis.title`
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = {**base[key], **value}
        else:
            base[key] = value
    return base


# ── CSS ───────────────────────────────────────────────────────────────────────
_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

/* ── Base ── */
.stApp {{
    font-family: {FONT_STACK};
    background: {CANVAS};
    color: {NAVY};
}}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {{
    font-family: {FONT_STACK};
    color: {NAVY};
    letter-spacing: -0.02em;
    font-weight: 700;
}}
#MainMenu, footer, header[data-testid="stHeader"] {{ visibility: hidden; }}
.block-container {{ padding-top: 1.5rem; padding-bottom: 4rem; max-width: 1300px; }}

/* Numbers must not jitter as they update */
.num, .kpi .v, .hstat .v, .chk-val, .po-v,
[data-testid="stMetricValue"] {{
    font-variant-numeric: tabular-nums;
    font-feature-settings: 'tnum';
}}

/* ── App header (dashboard mockup) ── */
.apphead {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.75rem;
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: {RADIUS};
    padding: 1.15rem 1.6rem;
    margin-bottom: 1.35rem;
}}
.apphead .brand {{ font-size: 1.24rem; font-weight: 800; color: {NAVY}; letter-spacing: -0.025em; }}
.apphead .attrib {{ font-size: 0.8rem; color: {MUTED}; font-weight: 500; }}
.apphead .attrib .sep {{ color: {BORDER}; margin: 0 0.45rem; }}

/* ── Hero (goal-based mockup): light, centred, brush-stroked keyword ── */
.hero {{ text-align: center; padding: 2.75rem 1rem 0.5rem; }}
.hero h1 {{
    font-size: clamp(2.4rem, 5.4vw, 4rem);
    font-weight: 900;
    line-height: 1.06;
    letter-spacing: -0.04em;
    color: {NAVY};
    margin: 0 0 1.1rem;
}}
.brush {{ position: relative; display: inline-block; z-index: 0; }}
.brush::after {{
    content: '';
    position: absolute;
    left: -1.5%;
    right: -1.5%;
    bottom: 0.04em;
    height: 0.2em;
    background: {GREEN};
    border-radius: 3px 10px 4px 12px / 10px 4px 12px 3px;
    transform: rotate(-0.5deg);
    z-index: -1;
}}
.hero .sub {{
    color: {MUTED};
    font-size: 1.06rem;
    line-height: 1.7;
    max-width: 58ch;
    margin: 0 auto;
}}
.hstats {{
    display: flex;
    justify-content: center;
    flex-wrap: wrap;
    gap: 2.75rem;
    margin: 2.25rem auto 0;
}}
.hstat .v {{ font-size: 1.5rem; font-weight: 800; color: {NAVY}; line-height: 1.1; }}
.hstat .v em {{ font-style: normal; color: {GREEN_TEXT}; }}
.hstat .l {{
    font-size: 0.7rem;
    color: {MUTED};
    text-transform: uppercase;
    letter-spacing: 0.09em;
    font-weight: 700;
    margin-top: 0.35rem;
}}

/* ── Cards ── */
.card {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: {RADIUS};
    padding: 1.5rem 1.65rem;
    box-shadow: 0 1px 3px rgba(15, 41, 91, 0.04);
}}

/* Panel = titled card holding real widgets, as in the dashboard mockup's
   Portfolio / SHAP boxes. Backed by st.container(border=True), because charts
   cannot live inside injected HTML. */
div[data-testid="stVerticalBlockBorderWrapper"] {{
    background: {SURFACE};
    border-radius: {RADIUS};
    border-color: {BORDER} !important;
    box-shadow: 0 1px 3px rgba(15, 41, 91, 0.04);
}}
.panel-title {{
    font-size: 1rem;
    font-weight: 700;
    color: {NAVY};
    padding-bottom: 0.7rem;
    margin-bottom: 0.9rem;
    border-bottom: 1px solid {BORDER};
}}
.panel-title .note {{ float: right; font-size: 0.76rem; font-weight: 500; color: {MUTED}; }}

/* ── KPI cards: accent bar + icon badge, alternating navy/emerald ── */
.kpi {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-bottom: 3px solid {NAVY};
    border-radius: {RADIUS_SM};
    padding: 1.2rem 1.3rem;
    height: 100%;
    position: relative;
    transition: box-shadow 0.18s ease, transform 0.18s ease;
}}
.kpi:hover {{ transform: translateY(-2px); box-shadow: 0 8px 22px rgba(15, 41, 91, 0.09); }}
.kpi.green {{ border-bottom-color: {GREEN}; }}
.kpi.amber {{ border-bottom-color: {AMBER}; }}
.kpi.red {{ border-bottom-color: {RED}; }}
.kpi .l {{
    color: {MUTED};
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    margin-bottom: 0.45rem;
    padding-right: 2rem;
}}
.kpi .v {{ color: {NAVY}; font-size: 1.7rem; font-weight: 800; line-height: 1.12; }}
.kpi .v.sm {{ font-size: 1.12rem; }}
.kpi .s {{ color: {MUTED}; font-size: 0.77rem; margin-top: 0.35rem; font-weight: 500; }}
.kpi .badge {{
    position: absolute;
    top: 1rem;
    right: 1rem;
    width: 1.65rem;
    height: 1.65rem;
    border-radius: 50%;
    background: {NAVY_BG};
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.8rem;
}}
.kpi.green .badge {{ background: {GREEN_BG}; }}
.kpi.amber .badge {{ background: {AMBER_BG}; }}
.kpi.red .badge {{ background: {RED_BG}; }}

/* ── Stat strip: supporting figures, deliberately flat and uncoloured ── */
.strip {{
    display: flex;
    flex-wrap: wrap;
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: {RADIUS};
    padding: 0.35rem 0.5rem;
}}
.strip .stat {{
    flex: 1 1 150px;
    padding: 0.9rem 1.15rem;
    border-right: 1px solid {BORDER};
}}
.strip .stat:last-child {{ border-right: none; }}
.strip .stat .l {{
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    font-weight: 700;
    color: {MUTED};
}}
.strip .stat .v {{
    font-size: 1.22rem;
    font-weight: 700;
    color: {NAVY};
    margin-top: 0.3rem;
    font-variant-numeric: tabular-nums;
}}
.strip .stat .n {{ font-size: 0.75rem; color: {FAINT}; margin-top: 0.15rem; }}

/* ── Inline plain-English explanations ──
   Every jargon term explains itself where it appears. A distinct colour and a
   left rule mark this as "what this means", not more data. A glossary the
   reader has to go and find is a glossary they will not read. */
.hint {{
    margin-top: 0.5rem;
    padding-left: 0.55rem;
    border-left: 2px solid {GREEN_LIGHT};
    font-size: 0.75rem;
    line-height: 1.5;
    color: {GREEN_TEXT};
    font-weight: 500;
}}
.strip .stat .hint {{ margin-top: 0.45rem; }}

/* ── Section headers ── */
.sect {{ margin: 2.35rem 0 1.1rem; }}
.sect .eyebrow {{
    text-transform: uppercase;
    letter-spacing: 0.1em;
    font-size: 0.67rem;
    font-weight: 700;
    color: {GREEN_TEXT};
    margin-bottom: 0.35rem;
}}
.sect h2 {{ font-size: 1.36rem; margin: 0; font-weight: 700; }}
.sect p {{ color: {MUTED}; font-size: 0.89rem; margin: 0.4rem 0 0; max-width: 80ch; line-height: 1.6; }}

/* ── Pills ── */
.pill {{
    display: inline-block;
    padding: 0.26rem 0.68rem;
    border-radius: 999px;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}}
.pill-ok {{ background: {GREEN_BG}; color: {GREEN_TEXT}; border: 1px solid {GREEN_LIGHT}; }}
.pill-warn {{ background: {AMBER_BG}; color: #A56A00; border: 1px solid #F3D79A; }}
.pill-bad {{ background: {RED_BG}; color: #B32B2B; border: 1px solid #F5BFBF; }}
.pill-info {{ background: {NAVY_BG}; color: {NAVY}; border: 1px solid #C6D3E8; }}
.pill-pca {{ background: {VIOLET_BG}; color: #5B3FC4; border: 1px solid #CFC1F5; }}

/* ── The OR divider between intake modes ── */
.ordiv {{
    display: flex;
    align-items: center;
    text-align: center;
    color: {FAINT};
    margin: 1.4rem 0;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.13em;
    text-transform: uppercase;
}}
.ordiv::before, .ordiv::after {{ content: ''; flex: 1; border-bottom: 1px solid {BORDER}; }}
.ordiv::before {{ margin-right: 1.1em; }}
.ordiv::after {{ margin-left: 1.1em; }}

/* ── Field checklist — stays visible while the client types ── */
.chk {{
    background: {SUBTLE};
    border: 1px solid {BORDER};
    border-radius: {RADIUS};
    padding: 1.1rem 1.2rem;
}}
.chk-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 0.8rem;
    padding-bottom: 0.65rem;
    border-bottom: 1px solid {BORDER};
}}
.chk-head .t {{
    font-size: 0.75rem;
    font-weight: 700;
    color: {NAVY};
    text-transform: uppercase;
    letter-spacing: 0.07em;
}}
.chk-head .c {{ font-size: 0.78rem; font-weight: 800; color: {GREEN_TEXT}; }}
.chk-group {{
    font-size: 0.62rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: {FAINT};
    font-weight: 700;
    margin: 0.85rem 0 0.35rem;
}}
.chk-group:first-of-type {{ margin-top: 0; }}
.chk-row {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.6rem;
    padding: 0.26rem 0;
    font-size: 0.83rem;
    line-height: 1.4;
}}
.chk-row .k {{ color: {MUTED}; }}
.chk-val {{ font-weight: 700; white-space: nowrap; }}
.chk-on .k {{ color: {NAVY}; }}
.chk-on .chk-val {{ color: {GREEN_TEXT}; }}
.chk-off .k {{ color: {FAINT}; }}
.chk-off .chk-val {{ color: {GREY_LIGHT}; }}

/* ── Compliance: compact check list (goal-based mockup) + full rule rows ── */
.cklist {{ display: flex; flex-direction: column; gap: 0.5rem; }}
.ckrow {{ display: flex; align-items: flex-start; gap: 0.6rem; font-size: 0.88rem; line-height: 1.5; }}
.ckrow .mark {{
    flex: 0 0 1.05rem;
    height: 1.05rem;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.62rem;
    font-weight: 800;
    color: #fff;
    margin-top: 0.12rem;
}}
.ckrow.ok .mark {{ background: {GREEN}; }}
.ckrow.bad .mark {{ background: {RED}; }}
.ckrow.warn .mark {{ background: {AMBER}; }}
.ckrow .txt {{ color: {NAVY}; }}
.ckrow .ref {{ color: {MUTED}; font-size: 0.78rem; }}

.rule {{
    border-radius: {RADIUS_SM};
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.55rem;
    font-size: 0.89rem;
    border: 1px solid;
    line-height: 1.55;
}}
.rule .id {{ font-weight: 800; font-variant-numeric: tabular-nums; }}
.rule .desc {{ color: {NAVY}; }}
.rule .ref {{ font-size: 0.77rem; color: {MUTED}; }}
.rule .fix {{ font-size: 0.79rem; display: block; margin-top: 0.35rem; font-weight: 500; }}
.rule-pass {{ background: {GREEN_BG}; border-color: {GREEN_LIGHT}; }}
.rule-pass .id {{ color: {GREEN_TEXT}; }}
.rule-fail {{ background: {RED_BG}; border-color: #F5BFBF; }}
.rule-fail .id, .rule-fail .fix {{ color: #B32B2B; }}
.rule-warn {{ background: {AMBER_BG}; border-color: #F3D79A; }}
.rule-warn .id, .rule-warn .fix {{ color: #A56A00; }}

/* ── Dual-layer explanation surfaces ── */
.educator {{
    background: linear-gradient(180deg, {GREEN_BG} 0%, {SURFACE} 58%);
    border: 1px solid {GREEN_LIGHT};
    border-radius: {RADIUS};
    padding: 1.7rem 1.95rem;
    font-size: 1rem;
    line-height: 1.78;
    color: #16344B;
}}
.auditor {{
    background: {NAVY_DEEP};
    border: 1px solid #17304F;
    border-radius: {RADIUS};
    padding: 1.45rem 1.7rem;
    font-family: {MONO_STACK};
    font-size: 0.81rem;
    line-height: 1.7;
    color: #C3D3E6;
    overflow-x: auto;
}}

/* ── Reasoning trace ── */
.step {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-left: 3px solid {NAVY};
    border-radius: 0 {RADIUS_SM} {RADIUS_SM} 0;
    padding: 1.05rem 1.3rem;
    margin-bottom: 0.65rem;
    font-size: 0.89rem;
}}
.step.pca {{ border-left-color: {VIOLET}; }}
.step .hd {{
    font-weight: 700;
    font-size: 0.79rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: {NAVY};
    margin-bottom: 0.45rem;
}}
.step.pca .hd {{ color: {VIOLET}; }}
.step p {{ margin: 0.28rem 0; line-height: 1.6; }}
.step .th {{ color: #3F5670; }}
.step .ac {{ color: #A56A00; }}
.step .ob {{ color: {GREEN_TEXT}; }}

/* ── Counterfactual + event cards ── */
.cf {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-top: 3px solid {GREEN};
    border-radius: {RADIUS_SM};
    padding: 1.2rem 1.3rem;
    height: 100%;
}}
.cf.partial {{ border-top-color: {AMBER}; }}
.cf.idea {{ border-top-color: {NAVY}; }}
.cf .tag {{
    font-size: 0.65rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-weight: 700;
    color: {MUTED};
}}
.cf .strat {{ font-size: 1rem; color: {NAVY}; font-weight: 700; margin: 0.4rem 0 0.55rem; line-height: 1.35; }}
.cf .body {{ font-size: 0.85rem; color: {MUTED}; line-height: 1.6; }}
.cf .body strong {{ color: {NAVY}; }}
.cf .delta {{ color: {GREEN_TEXT}; font-weight: 700; }}

.event {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: {RADIUS};
    padding: 1.35rem 1.5rem;
    box-shadow: 0 1px 3px rgba(15, 41, 91, 0.04);
}}
.event .head {{ font-size: 1.08rem; font-weight: 700; color: {NAVY}; margin: 0.6rem 0 0.35rem; }}
.event .desc {{ color: {MUTED}; font-size: 0.88rem; line-height: 1.6; margin: 0; }}

/* ── Recalibration replay ── */
.recal {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-left: 3px solid {RED};
    border-radius: 0 {RADIUS_SM} {RADIUS_SM} 0;
    padding: 0.95rem 1.2rem;
    margin-bottom: 0.55rem;
    font-size: 0.87rem;
}}
.recal.ok {{ border-left-color: {GREEN}; }}
.recal .at {{ font-weight: 700; color: {NAVY}; }}
.recal .vi {{ color: {MUTED}; }}
.recal .vd {{ font-size: 0.81rem; color: #A56A00; display: block; margin-top: 0.3rem; }}

/* ── Architecture graph ── */
.gnode {{
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 999px;
    padding: 0.42rem 0.85rem;
    font-size: 0.76rem;
    font-weight: 600;
    color: {NAVY};
}}
.gnode.core {{ border-color: {GREEN_LIGHT}; background: {GREEN_BG}; color: {GREEN_TEXT}; }}
.gnode.pca {{ border-color: #CFC1F5; background: {VIOLET_BG}; color: #5B3FC4; }}
.gnode.term {{ background: {SUBTLE}; color: {MUTED}; }}
.garrow {{ color: {FAINT}; font-size: 0.92rem; margin: 0 0.12rem; }}

/* ── Plan-overview block (goal-based mockup: 2x2 big numbers) ── */
.pogrid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1.35rem 1.5rem; }}
.po-v {{ font-size: 1.55rem; font-weight: 800; color: {NAVY}; line-height: 1.1; }}
.po-l {{ font-size: 0.78rem; color: {MUTED}; margin-top: 0.2rem; font-weight: 500; }}

/* ── Disclaimer ── */
.disclaim {{
    background: {SUBTLE};
    border: 1px solid {BORDER};
    border-radius: {RADIUS_SM};
    padding: 0.9rem 1.1rem;
    font-size: 0.78rem;
    color: {MUTED};
    line-height: 1.6;
}}
.disclaim strong {{ color: {NAVY}; }}

/* ── Streamlit widget polish ── */
/* Emerald primary button, per both mockups */
.stButton > button {{
    border-radius: {RADIUS_SM};
    font-weight: 600;
    font-family: {FONT_STACK};
    border: 1px solid {BORDER};
    padding: 0.6rem 1.1rem;
    transition: all 0.16s ease;
}}
.stButton > button[kind="primary"] {{
    background: {GREEN};
    border-color: {GREEN};
    color: #fff;
    box-shadow: 0 2px 8px rgba(43, 176, 127, 0.3);
}}
.stButton > button[kind="primary"]:hover {{
    background: {GREEN_DARK};
    border-color: {GREEN_DARK};
    transform: translateY(-1px);
    box-shadow: 0 5px 14px rgba(43, 176, 127, 0.36);
}}
.stButton > button[kind="secondary"]:hover {{ border-color: {GREEN}; color: {GREEN_TEXT}; }}

div[data-testid="stTextInput"] input,
div[data-testid="stNumberInput"] input,
div[data-testid="stTextArea"] textarea,
div[data-baseweb="select"] > div {{
    border-radius: {RADIUS_SM} !important;
    border-color: {BORDER} !important;
    font-family: {FONT_STACK} !important;
}}
div[data-testid="stTextArea"] textarea {{ font-size: 0.94rem; line-height: 1.7; }}
/* Keep the worked example legible rather than nearly invisible */
div[data-testid="stTextArea"] textarea::placeholder {{ color: #A9B6C7; opacity: 1; }}

/* Sliders in emerald, matching the mockup's Retirement & Risk group */
div[data-testid="stSlider"] div[role="slider"] {{ background-color: {GREEN} !important; }}

/* Underlined tab bar: navy label, emerald active underline */
.stTabs [data-baseweb="tab-list"] {{
    gap: 1.6rem;
    border-bottom: 1px solid {BORDER};
    background: transparent;
}}
.stTabs [data-baseweb="tab"] {{
    font-family: {FONT_STACK};
    font-weight: 600;
    font-size: 0.93rem;
    color: {MUTED};
    background: transparent;
    padding: 0.7rem 0.15rem;
}}
.stTabs [aria-selected="true"] {{ color: {NAVY} !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background-color: {GREEN}; height: 3px; }}

/* ── Sidebar: who is currently loaded ── */
.who {{
    background: {NAVY_BG};
    border: 1px solid #C6D3E8;
    border-radius: {RADIUS_SM};
    padding: 0.85rem 1rem;
    margin-bottom: 1rem;
}}
.who-name {{
    font-size: 1.02rem;
    font-weight: 700;
    color: {NAVY};
    line-height: 1.2;
    word-break: break-word;
}}
.who-sub {{ font-size: 0.78rem; color: {MUTED}; margin-top: 0.15rem; }}
.who-status {{ margin-top: 0.55rem; }}

/* Saved-client list inside the Saved data panel */
.saved-list {{ margin: 0.5rem 0 0.75rem; }}
.saved-row {{
    display: flex;
    justify-content: space-between;
    gap: 0.5rem;
    font-size: 0.8rem;
    color: {NAVY};
    padding: 0.3rem 0;
    border-bottom: 1px solid {BORDER};
}}
.saved-row:last-child {{ border-bottom: none; }}
.saved-when {{ color: {FAINT}; font-variant-numeric: tabular-nums; }}

/* Accordion input groups in the sidebar */
section[data-testid="stSidebar"] {{ background: {SURFACE}; border-right: 1px solid {BORDER}; }}
section[data-testid="stSidebar"] .block-container {{ padding-top: 1.4rem; }}
section[data-testid="stSidebar"] div[data-testid="stExpander"] {{
    border: 1px solid {BORDER};
    border-radius: {RADIUS_SM};
    background: {SURFACE};
    margin-bottom: 0.55rem;
}}
section[data-testid="stSidebar"] div[data-testid="stExpander"] summary {{
    font-weight: 600;
    font-size: 0.9rem;
    color: {NAVY};
}}

div[data-testid="stMetric"] {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: {RADIUS_SM};
    padding: 0.85rem 1.05rem;
}}
div[data-testid="stMetricLabel"] p {{
    font-size: 0.71rem !important;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    font-weight: 700;
    color: {MUTED};
}}
div[data-testid="stMetricValue"] {{ font-size: 1.36rem; font-weight: 700; color: {NAVY}; }}

div[data-testid="stExpander"] {{
    border: 1px solid {BORDER};
    border-radius: {RADIUS_SM};
    background: {SURFACE};
}}
hr {{ border-color: {BORDER}; margin: 1.9rem 0; }}
</style>
"""


def inject() -> None:
    """Inject the stylesheet. Call once per page, after `st.set_page_config`."""
    import streamlit as st

    st.markdown(_CSS, unsafe_allow_html=True)

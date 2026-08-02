"""
PCA-MSE Retirement Advisor: application entry point
=====================================================
Run with:
    streamlit run src/app/main.py

Structure
---------
    main.py          this file: page config, CSS, navigation
    theme.py         colour, type and chart tokens
    session.py       field schema, state, browser persistence
    ui.py            reusable components
    charts.py        Plotly builders
    sidebar.py       accordion input editor
    runner.py        agent invocation
    views/           one module per page

The entrypoint re-executes on every rerun, so injecting the stylesheet and
seeding state here covers all pages.
"""

from __future__ import annotations

import os
import sys

import streamlit as st

# Project root on the path so `src.*` imports resolve when Streamlit runs this
# file directly.
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

st.set_page_config(
    page_title="PCA-MSE Retirement Advisor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.app import ui  # noqa: E402  (must follow set_page_config)
from src.app.views import dashboard, details, methodology  # noqa: E402

ui.bootstrap()

# Page objects are stashed so views can call st.switch_page() on each other.
# They must be constructed inside the script run, hence not module-level state.
# url_path is explicit because every page's entry point is a function named
# `render`, and Streamlit would otherwise infer the same pathname for all three.
pages = {
    "details": st.Page(
        details.render,
        title="Client profile",
        icon=":material/edit_note:",
        url_path="profile",
        default=True,
    ),
    "dashboard": st.Page(
        dashboard.render, title="Retirement plan", icon=":material/insights:", url_path="plan"
    ),
    "methodology": st.Page(
        methodology.render,
        title="Methodology",
        icon=":material/science:",
        url_path="methodology",
    ),
}
st.session_state._pages = pages

st.navigation(list(pages.values())).run()

"""
Sidebar: who you are working on, and everything that changes it
================================================================
Ordered by how often it is touched, and grouped so the panel reads as one
thing rather than three loose controls:

    Who is loaded   a summary card, so context is visible on every page
    Load a client   personas and previously saved clients, together
    Client inputs   the accordion editor (dashboard only)
    Saved data      what is stored in this browser, and how to erase it

The saved-client picker used to sit on the intake page's main canvas, above
the hero. It belongs here: loading a client and clearing stored clients are
the same job, and the intake page should lead with the form, not with
administration.

Every write into widget-bound state happens in an `on_change` / `on_click`
callback. That is deliberate and load-bearing; see the note in `session.py`.
Applying a persona from the page body is exactly what made the +/- steppers
flicker before.
"""

from __future__ import annotations

import json
from typing import Any

import streamlit as st

from src.app import runner, session, ui
from src.config import SYNTHETIC_DATA_DIR

_NONE = "None"


# ── Personas ──────────────────────────────────────────────────────────────────
@st.cache_data
def load_personas() -> list[dict[str, Any]]:
    with open(SYNTHETIC_DATA_DIR / "client_personas.json") as handle:
        return json.load(handle)


def persona_names() -> list[str]:
    return ["Custom Input"] + [p["name"] for p in load_personas()]


def apply_persona() -> None:
    """on_change callback for the persona picker."""
    name = st.session_state.get("ss_persona", "Custom Input")
    if name == "Custom Input":
        return
    persona = next((p for p in load_personas() if p["name"] == name), None)
    if persona is None:
        return
    session.apply_values({k: v for k, v in persona.items() if k in session.BY_KEY})
    if persona.get("goals"):
        st.session_state.ss_goals = persona["goals"]
    st.session_state.applied_note = f"Loaded the {name} persona."
    session.save()


# ── Saved clients ─────────────────────────────────────────────────────────────
def client_label(client: dict) -> str:
    """Label in the picker. Must match between render and callback."""
    success = client.get("success")
    outcome = f" · {success:.0f}% success" if isinstance(success, (int, float)) else ""
    return f"{client['name']}, {client['age']} · {client['saved_at'][:10]}{outcome}"


def load_client() -> None:
    """on_change for the saved-client picker. Callback only."""
    choice = st.session_state.get("ss_client_pick", _NONE)
    if choice == _NONE:
        return
    clients = session.list_clients()
    labels = [client_label(c) for c in clients]
    if choice not in labels:
        return
    entry = clients[labels.index(choice)]
    count = session.load_client(entry)
    st.session_state.ss_persona = "Custom Input"
    st.session_state.applied_note = f"Loaded {entry['name']}: {count} fields restored."
    session.save()


def _on_field_change() -> None:
    """Any manual edit means the profile is no longer a stock persona."""
    st.session_state.ss_persona = "Custom Input"
    session.save()


# ── Panel ─────────────────────────────────────────────────────────────────────
def render(*, show_generate: bool = True, show_fields: bool = True) -> None:
    """Draw the sidebar. Call from inside a page's render().

    `show_fields=False` on the intake page: the form already lives on the main
    canvas there, and rendering the same `key=` twice in one run raises
    StreamlitDuplicateElementKey.
    """
    with st.sidebar:
        _current_client()
        _load_section()

        if show_fields:
            st.markdown("###### Client inputs")
            for index, group in enumerate(session.GROUPS):
                with st.expander(group, expanded=(index == 0)):
                    ui.render_group(group, on_change=_on_field_change)

            with st.expander("Explanation depth"):
                for field in session.FIELDS:
                    if field["group"] == "Explanation":
                        ui.render_field(field, on_change=session.save)
                level = session.current("literacy_level")
                st.caption(f"Level {level}: {session.LITERACY_LABELS[level]}")

        if show_generate:
            if st.button("Regenerate plan", type="primary", width="stretch"):
                runner.generate()
                st.rerun()

        _saved_data()


def _current_client() -> None:
    """Who is loaded, and whether they have a plan yet.

    Worth the space: with personas, saved clients and compliance scenarios all
    able to swap the profile out, "whose numbers am I looking at" stops being
    obvious.

    The name and ages come from the live form, because the card's job is to say
    who you are editing. The probability comes from the last generated plan, so
    the two can fall out of step: edit the age and the card would keep asserting
    a success rate belonging to inputs that no longer exist. So the pill is only
    allowed to show a figure while the plan still matches the form; once they
    diverge it says so instead.
    """
    name = str(session.current("name") or "").strip() or "No one yet"
    age = session.current("age")
    retirement_age = session.current("retirement_age")

    result = st.session_state.get("last_result")
    if not (result and result.get("final_plan")):
        status = ui.pill("no plan yet", "info")
    elif session.plan_is_stale():
        status = ui.pill("inputs changed, plan out of date", "warn")
    else:
        success = result["final_plan"].get("retirement", {}).get("success_probability", 0)
        tone = "ok" if success >= 75 else ("warn" if success >= 50 else "bad")
        status = ui.pill(f"{success:.0f}% chance of lasting", tone)

    st.markdown(
        f'<div class="who">'
        f'<div class="who-name">{ui._esc(name)}</div>'
        f'<div class="who-sub">Age {ui._esc(age)}, retiring at {ui._esc(retirement_age)}</div>'
        f'<div class="who-status">{status}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def _load_section() -> None:
    """Both ways of loading an existing client, side by side."""
    saved = session.list_clients()

    st.selectbox(
        "Start from a persona",
        persona_names(),
        key="ss_persona",
        on_change=apply_persona,
        help="Five pre-built profiles from the evaluation set. Editing any "
             "field switches back to custom input.",
    )

    if saved:
        st.selectbox(
            f"Or reload a saved client ({len(saved)})",
            [_NONE] + [client_label(c) for c in saved],
            key="ss_client_pick",
            on_change=load_client,
            help="Everyone you have generated a plan for in this browser. "
                 "Choosing one fills the form with their details.",
        )


def _saved_data() -> None:
    """What this browser is holding, and the control to erase it."""
    saved = session.list_clients()
    label = f"Saved data ({len(saved)})" if saved else "Saved data"

    with st.expander(label):
        st.caption(
            "Your inputs are kept in this browser so nothing is lost if you "
            "refresh or come back later. They are not sent anywhere."
        )
        if saved:
            rows = "".join(
                f'<div class="saved-row"><span>{ui._esc(c["name"])}, '
                f'{ui._esc(c["age"])}</span>'
                f'<span class="saved-when">{ui._esc(c["saved_at"][:10])}</span></div>'
                for c in saved
            )
            st.markdown(f'<div class="saved-list">{rows}</div>', unsafe_allow_html=True)
        if st.button("Clear my data", width="stretch"):
            session.clear()
            st.rerun()

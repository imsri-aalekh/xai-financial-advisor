"""
Your details: landing and intake
=================================
Follows the goal-based mockup: a centred hero with a brush-stroked keyword,
then a single card offering two ways in: describe your situation in your own
words, or fill in the form. Either one is sufficient; that is the "or".

Two deliberate choices here:

* **The checklist, not a placeholder.** A placeholder cannot keep the field
  list on screen. It vanishes on the first keystroke, taking the client's
  context with it. So the example prompt lives in the placeholder *and* a
  checklist sits beside the box permanently, listing every field and ticking
  each one off with the value it read. The context stays visible and the client
  can watch the parser work.

* **Writes happen in callbacks only.** `_apply_text` and the field `on_change`
  handlers are the only things that touch widget-bound state. See `session.py`
  for why that is what stops the +/- steppers flickering.
"""

from __future__ import annotations

import streamlit as st

from src.app import llm_extractor, runner, session, sidebar, ui
from src.app.text_parser import extract_fields_from_text, validate_financial_input

# Covers every field the parser understands, so the client can see the full
# range of what is worth mentioning.
EXAMPLE = (
    "My name is Alex. I'm 34, earn about $120k a year and spend around $3,500 a month.\n"
    "I have $85,000 saved and put away $2,000 a month.\n"
    "I want to retire at 60 and I'm fairly aggressive with risk.\n"
    "I'm married with 2 kids, I have a 401(k) with a 5% match and a Roth IRA, "
    "and about $15,000 of debt. I've been investing for 6 years."
)


def render() -> None:
    ui.app_header()
    sidebar.render(show_generate=False, show_fields=False)

    ui.hero(
        "Plan for your",
        "Retirement",
        "Answer in your own words or fill in the form. You will get a portfolio, "
        "a probability that your savings last, and a full account of "
        "why each number came out the way it did.",
    )

    if st.session_state.get("restored"):
        st.success(
            "Welcome back. We restored the details you entered last time from this browser.",
            icon=":material/history:",
        )

    note = st.session_state.get("applied_note")
    if note:
        st.info(note, icon=":material/check:")
        st.session_state.applied_note = ""

    _intake()
    _generate()
    _trust()
    ui.disclaimer()


# ── Intake ────────────────────────────────────────────────────────────────────
def _intake() -> None:
    st.caption("Two ways to give us your details. Either one is enough.")

    with st.container(border=True):
        # Enter Manually leads: reloading a saved client fills the form, so
        # opening on an empty description box showed a blank tab over
        # populated data.
        form_tab, text_tab = st.tabs(["Enter Manually", "Describe in Text"])
        with form_tab:
            _manual_intake()
        with text_tab:
            _text_intake()


def _text_intake() -> None:
    box, side = st.columns([1.45, 1], gap="medium")

    with box:
        st.text_area(
            "Describe your situation",
            key="ss_freetext",
            height=232,
            placeholder=EXAMPLE,
            label_visibility="collapsed",
            on_change=_apply_text,
            help="Write it however you like. We read the numbers out of it and "
                 "fill in the form for you.",
        )

        text = st.session_state.get("ss_freetext", "")
        if text.strip():
            is_valid, message = validate_financial_input(text)
            if not is_valid:
                st.warning(message, icon=":material/info:")
            elif message:
                st.caption(message)

        st.button(
            "Read my description",
            on_click=_apply_text,
            width="stretch",
            help="Also happens automatically when you click out of the box.",
        )

    with side:
        text = st.session_state.get("ss_freetext", "")
        # Regex only, deliberately. This runs on every keystroke to keep the
        # live checklist in step with the box, so it has to be instant and
        # local. The language model belongs on the explicit commit (the
        # `on_change` / button callback below), never on this path.
        detected = extract_fields_from_text(text) if text.strip() else {}
        ui.render_checklist(detected)

        # Which reader last committed, stated plainly. Gated on there still
        # being a description, so a cleared box does not leave a claim about
        # text that is no longer there.
        source = st.session_state.get("applied_source")
        if source and text.strip():
            st.caption(llm_extractor.source_label(source))
        if not detected:
            st.caption(
                "Anything we cannot find, you can set on the **Enter Manually** "
                "tab. Nothing is left blank."
            )


def _manual_intake() -> None:
    st.caption("Fields marked \\* are required. Everything else has a sensible default.")
    for group in session.GROUPS:
        st.markdown(f"**{group}**")
        ui.render_group(group, columns=2, on_change=_on_field_change)
        st.markdown("")


def _apply_text() -> None:
    """Parse the description into the form. Callback only, never call inline.

    This is the one place the language model is allowed to run: an explicit
    commit, once, with a hard timeout. `llm_extractor.extract` degrades to the
    same regex reader the live checklist uses, so with no LLM installed this
    behaves exactly as it did before.
    """
    text = st.session_state.get("ss_freetext", "").strip()
    if not text:
        return

    is_valid, message = validate_financial_input(text)
    if not is_valid:
        st.session_state.applied_note = message
        return

    detected, source = llm_extractor.extract(text)
    st.session_state.applied_source = source
    if not detected:
        st.session_state.applied_note = (
            "We could not find any figures in that. Try mentioning your age, "
            "income and savings, or use the Enter Manually tab."
        )
        return

    count = session.apply_values(detected)
    missing = len(session.TRACKED) - len(detected)
    st.session_state.applied_note = (
        f"Filled in {count} "
        f"{'field' if count == 1 else 'fields'} from your description."
        + (f" {missing} still on their defaults; check the form if that matters."
           if missing else "")
        # Say which reader produced this. The model is not always the one that
        # answered, and claiming otherwise would be a lie about provenance.
        + f" {llm_extractor.source_label(source)}."
    )
    session.save()


def _on_field_change() -> None:
    st.session_state.ss_persona = "Custom Input"
    session.save()


# ── Generate ──────────────────────────────────────────────────────────────────
def _generate() -> None:
    st.markdown("")
    problems = session.validation_errors()
    if problems:
        st.warning(
            "Before we can build your plan:\n\n"
            + "\n\n".join(f"- {p}" for p in problems),
            icon=":material/edit:",
        )

    left, middle, right = st.columns([1, 1.4, 1])
    with middle:
        if st.button(
            "Generate Plan",
            type="primary",
            width="stretch",
            disabled=bool(problems),
            help="Fill in the required fields first." if problems else None,
        ):
            runner.generate()
            pages = st.session_state.get("_pages", {})
            if "dashboard" in pages:
                st.switch_page(pages["dashboard"])
            else:
                st.rerun()
        if session.has_result():
            st.caption("You already have a plan. See **Your plan** in the sidebar.")


def _trust() -> None:
    """Headline figures. Every one of these is verifiable in the repo."""
    ui.hero_stats(
        [
            ("11", "compliance rules checked"),
            ("1,000", "Monte Carlo paths"),
            ("2", "explanation layers"),
            ("5,000", "training profiles"),
        ]
    )

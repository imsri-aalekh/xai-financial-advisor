"""
End-to-end app tests via Streamlit's AppTest harness
=====================================================
These drive the real app script, so they catch the class of bug that unit tests
miss: rerun-ordering problems, undefined names inside a render branch, and
state being clobbered between runs.

The stepper test is the important one. It reproduces the exact reported
symptom: setting Age to 30 and watching it flicker back to 28/29: and would
fail against the previous implementation.
"""

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = "src/app/main.py"
# The agent graph runs a 1,000-path Monte Carlo, so generation is not instant.
TIMEOUT = 120


@pytest.fixture
def app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    return at


def _widget(at: AppTest, kind: str, key: str):
    """Fetch a widget by key, failing with a useful message if absent."""
    for widget in getattr(at, kind):
        if widget.key == key:
            return widget
    raise AssertionError(f"no {kind} with key {key!r}; found {[w.key for w in getattr(at, kind)]}")


# ── Boot ──────────────────────────────────────────────────────────────────────
def test_app_starts_clean(app):
    assert not app.exception, [str(e.value) for e in app.exception]


def test_intake_offers_both_routes(app):
    """The text box OR the manual form: both must be reachable."""
    _widget(app, "text_area", "ss_freetext")
    _widget(app, "number_input", "ss_age")
    _widget(app, "number_input", "ss_savings")
    _widget(app, "number_input", "ss_contribution")


# ── The reported flicker ──────────────────────────────────────────────────────
def test_stepper_holds_value_across_reruns(app):
    """A +/- click must survive later reruns.

    Regression: selecting a persona rewrote widget-bound state on *every*
    rerun (old streamlit_app.py:446-463). Incrementing Age produced the new
    value, then the next script run overwrote it with the persona's: which is
    what the user saw as flickering between 28, 29 and 31.
    """
    at = app
    persona = _widget(at, "selectbox", "ss_persona")
    assert len(persona.options) > 1, "expected personas to load"
    at = persona.set_value(persona.options[1]).run()

    loaded_age = at.session_state.ss_age

    at = _widget(at, "number_input", "ss_age").increment().run()
    assert at.session_state.ss_age == loaded_age + 1, "increment did not take effect"

    # An unrelated rerun must not reset it. This is the actual bug.
    at = at.run()
    assert at.session_state.ss_age == loaded_age + 1, (
        "age was reset by a later rerun: the persona apply is running outside "
        "a callback again"
    )

    # And repeated increments must accumulate rather than fight each other.
    at = _widget(at, "number_input", "ss_age").increment().run()
    at = _widget(at, "number_input", "ss_age").increment().run()
    assert at.session_state.ss_age == loaded_age + 3


def test_manual_edit_survives_reruns(app):
    """Same guarantee without a persona involved."""
    at = _widget(app, "number_input", "ss_savings").set_value(275000).run()
    assert at.session_state.ss_savings == 275000
    at = at.run()
    assert at.session_state.ss_savings == 275000


def test_editing_a_field_drops_the_persona_label(app):
    at = app
    persona = _widget(at, "selectbox", "ss_persona")
    at = persona.set_value(persona.options[1]).run()
    at = _widget(at, "number_input", "ss_age").increment().run()
    assert at.session_state.ss_persona == "Custom Input"


# ── Free-text intake ──────────────────────────────────────────────────────────
def test_description_populates_the_form(app):
    """Committing the text box should fill the structured fields."""
    at = _widget(app, "text_area", "ss_freetext").set_value(
        "I'm 41, earn $145k, have $310,000 saved, put away $2,750 a month, "
        "and want to retire at 62. I'm conservative."
    ).run()

    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.session_state.ss_age == 41
    assert at.session_state.ss_income == 145000
    assert at.session_state.ss_savings == 310000
    assert at.session_state.ss_contribution == 2750
    assert at.session_state.ss_ret_age == 62
    assert at.session_state.ss_risk == 30


def test_parsed_values_are_clamped_to_field_ranges(app):
    """A description can name a figure beyond a widget's max without crashing."""
    at = _widget(app, "text_area", "ss_freetext").set_value(
        "I am 41 and contribute $45,000 monthly"
    ).run()
    assert not at.exception
    field_max = 20000
    assert at.session_state.ss_contribution == field_max


def test_gibberish_is_rejected_without_touching_the_form(app):
    at = app
    age_before = at.session_state.ss_age
    at = _widget(at, "text_area", "ss_freetext").set_value(
        "my favourite colour is blue and I like cats"
    ).run()
    assert not at.exception
    assert at.session_state.ss_age == age_before


# ── Generating a plan ─────────────────────────────────────────────────────────
@pytest.mark.slow
def test_generate_produces_a_plan_that_survives_reruns(app):
    """The old app rendered results only inside `if run_button:`, so any later
    interaction wiped the report. The result must live in session state."""
    at = app
    generate = next(b for b in at.button if b.label == "Generate Plan")
    at = generate.click().run()

    assert not at.exception, [str(e.value) for e in at.exception]
    result = at.session_state.last_result
    assert result is not None
    assert result.get("final_plan"), "agent returned no plan"

    at = at.run()
    assert at.session_state.last_result is not None, "result lost on rerun"


# ── Missing widget keys ───────────────────────────────────────────────────────
def test_editing_a_field_when_a_widget_is_unrendered(app):
    """Reproduces a reported KeyError on `ss_literacy`.

    Streamlit garbage-collects widget-bound keys whose widget was not rendered
    on the previous run. The literacy slider only exists when the sidebar shows
    its Explanation group, which the intake page hides: and callbacks run
    before init() re-seeds state, so `save()` indexed a key that was gone.
    """
    at = _widget(app, "number_input", "ss_age").increment().run()
    assert not at.exception, [str(e.value) for e in at.exception]


def test_every_field_is_readable_even_when_unrendered(app):
    """values() must return the full schema regardless of what was rendered."""
    from src.app.session import FIELDS

    at = app
    values = at.session_state[_SHADOW_KEY]
    for field in FIELDS:
        assert field["key"] in values, f"{field['key']} missing from the value store"


def test_a_purged_widget_key_is_restored_from_the_store(app):
    """The exact failure mode behind the reported KeyError.

    Streamlit drops `ss_literacy` when the sidebar group holding it is not
    rendered. Deleting the key here simulates that; `init()` must put it back
    from the shadow store rather than leaving it missing for the next callback.
    """
    at = app
    at.session_state._profile_values["literacy_level"] = 5
    del at.session_state["ss_literacy"]

    at = at.run()

    assert at.session_state["ss_literacy"] == 5, "value not restored after a purge"
    assert at.session_state._profile_values["literacy_level"] == 5
    assert not at.exception


_SHADOW_KEY = "_profile_values"


# ── Persistence ───────────────────────────────────────────────────────────────
def test_inputs_survive_a_refresh(app):
    """Entered data must not be lost when the client reloads the page."""
    at = app
    token = at.session_state._token
    assert token, "no session token was minted"

    at = _widget(at, "number_input", "ss_savings").set_value(432100).run()
    at = _widget(at, "number_input", "ss_age").set_value(47).run()
    at = _widget(at, "text_area", "ss_freetext").set_value("I am 47 with $432,100 saved").run()

    # A refresh is a fresh script run that still carries the URL token.
    reloaded = AppTest.from_file(APP, default_timeout=TIMEOUT)
    reloaded.query_params["s"] = token
    reloaded.run()

    assert reloaded.session_state.restored is True
    assert reloaded.session_state.ss_savings == 432100
    assert reloaded.session_state.ss_age == 47
    assert "432,100" in reloaded.session_state.ss_freetext


def test_a_fresh_browser_does_not_inherit_another_clients_data():
    """Without a token, the app must start from defaults."""
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    default = next(f for f in _fields() if f["key"] == "current_savings")["default"]
    assert at.session_state.ss_savings == default
    assert at.session_state.restored is False


def test_clear_my_data_forgets_everything(app):
    at = _widget(app, "number_input", "ss_savings").set_value(555000).run()
    token = at.session_state._token

    at = next(b for b in at.button if b.label == "Clear my data").click().run()
    default = next(f for f in _fields() if f["key"] == "current_savings")["default"]
    assert at.session_state.ss_savings == default

    reloaded = AppTest.from_file(APP, default_timeout=TIMEOUT)
    reloaded.query_params["s"] = token
    reloaded.run()
    assert reloaded.session_state.ss_savings == default, "cleared data came back"


def _fields():
    from src.app.session import FIELDS

    return FIELDS


# ── Stale plans and saved clients ─────────────────────────────────────────────
def _dashboard_script(plan_path: Path) -> str:
    root = str(Path(__file__).resolve().parents[1])
    return (
        f"import sys, json\nsys.path.insert(0, {root!r})\n"
        f"import streamlit as st\n"
        f"st.set_page_config(page_title='test', layout='wide')\n"
        f"from src.app import ui\nfrom src.app.views import dashboard\n"
        f"ui.bootstrap()\n"
        f"if not st.session_state.get('last_result'):\n"
        f"    _d = json.load(open({str(plan_path)!r}))\n"
        f"    st.session_state['last_result'] = _d['result']\n"
        f"    st.session_state['last_profile'] = _d['profile']\n"
        f"dashboard.render()\n"
    )


@pytest.mark.slow
def test_editing_inputs_marks_the_displayed_plan_stale(plan_file):
    """A plan for one person must not be shown silently beside another's inputs."""
    at = AppTest.from_string(_dashboard_script(plan_file), default_timeout=TIMEOUT)
    at.run()

    at = _widget(at, "number_input", "ss_age").set_value(58).run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.session_state.ss_age == 58
    assert at.warning, "no stale-plan warning after the inputs changed"
    assert "out of date" in at.warning[0].value
    assert any("Regenerate for" in b.label for b in at.button)


@pytest.mark.slow
def test_generating_snapshots_the_client(app):
    """Each generated plan is retained so the person can be reloaded later."""
    at = app
    at = _widget(at, "text_area", "ss_freetext").set_value(
        "My name is Alex. I am 34, earn $120k, have $85k saved, "
        "put away $2,000 a month, retire at 60"
    ).run()
    at = next(b for b in at.button if b.label == "Generate Plan").click().run()
    assert not at.exception, [str(e.value) for e in at.exception]

    reloaded = AppTest.from_file(APP, default_timeout=TIMEOUT)
    reloaded.query_params["s"] = at.session_state._token
    reloaded.run()
    picker = [s for s in reloaded.selectbox if s.key == "ss_client_pick"]
    assert picker, "no saved-client picker after generating a plan"
    assert any("Alex" in option for option in picker[0].options), picker[0].options


# ── Every page, with real plan data ───────────────────────────────────────────
@pytest.fixture(scope="session")
def plan_file(tmp_path_factory) -> Path:
    """Run the agent once and cache the result for the page-render tests.

    `st.navigation` routes by URL, which AppTest cannot drive for
    function-based pages, so each page is exercised by rendering it directly in
    a generated script instead.
    """
    from src.agent.graph import run_agent
    from src.app.session import pronouns_for

    profile = {
        "id": "TEST_001",
        "name": "Test Client",
        "age": 29,
        "gender": "Prefer not to say",
        "pronouns": pronouns_for("Prefer not to say"),
        "income": 85000,
        "monthly_expenses": 3500,
        "current_savings": 40000,
        "monthly_contribution": 900,
        "retirement_age": 60,
        "risk_tolerance_score": 85,
        "investment_experience_years": 2,
        "filing_status": "single",
        "has_401k": True,
        "employer_match_pct": 4.0,
        "has_ira": False,
        "debt_total": 25000,
        "dependents": 0,
        "goals": ["Retirement planning"],
        "literacy_level": 2,
    }
    path = tmp_path_factory.mktemp("plan") / "plan.json"
    path.write_text(json.dumps({"result": run_agent(profile), "profile": profile}, default=str))
    return path


def _page_script(page: str, plan_path: Path) -> str:
    root = str(Path(__file__).resolve().parents[1])
    return (
        f"import sys, json\n"
        f"sys.path.insert(0, {root!r})\n"
        f"import streamlit as st\n"
        f"st.set_page_config(page_title='test', layout='wide')\n"
        f"from src.app import ui\n"
        f"from src.app.views import {page}\n"
        f"ui.bootstrap()\n"
        f"_d = json.load(open({str(plan_path)!r}))\n"
        f"st.session_state.last_result = _d['result']\n"
        f"st.session_state.last_profile = _d['profile']\n"
        f"{page}.render()\n"
    )


@pytest.mark.slow
@pytest.mark.parametrize("page", ["details", "dashboard", "methodology"])
def test_page_renders_with_real_plan(page, plan_file):
    """Catches undefined names in any render branch: the class of bug behind
    the old `literacy_level` NameError, which only fired deep inside the
    results block after the charts had already drawn."""
    at = AppTest.from_string(_page_script(page, plan_file), default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, f"{page}: {[str(e.value) for e in at.exception]}"


@pytest.mark.slow
@pytest.mark.parametrize("page", ["details", "dashboard"])
def test_page_renders_with_no_plan(page):
    """Empty state must explain itself rather than crash or show a blank pane."""
    root = str(Path(__file__).resolve().parents[1])
    script = (
        f"import sys\nsys.path.insert(0, {root!r})\n"
        f"import streamlit as st\n"
        f"st.set_page_config(page_title='test', layout='wide')\n"
        f"from src.app import ui\nfrom src.app.views import {page}\n"
        f"ui.bootstrap()\n{page}.render()\n"
    )
    at = AppTest.from_string(script, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, f"{page}: {[str(e.value) for e in at.exception]}"


# ── Suggested moves on Overview ───────────────────────────────────────────────
def _overview_script(plan_path: Path) -> str:
    root = str(Path(__file__).resolve().parents[1])
    return (
        f"import sys, json\nsys.path.insert(0, {root!r})\n"
        f"import streamlit as st\n"
        f"st.set_page_config(page_title='test', layout='wide')\n"
        f"from src.app import ui\nfrom src.app.views import tab_overview\n"
        f"ui.bootstrap()\n"
        f"_d = json.load(open({str(plan_path)!r}))\n"
        f"tab_overview.render(_d['result'], _d['profile'])\n"
    )


def _run_overview(tmp_path, profile) -> tuple[str, float]:
    from src.agent.graph import run_agent
    from src.app.session import pronouns_for

    profile = {**profile, "pronouns": pronouns_for(profile.get("gender", "")),
               "goals": ["Retirement planning"]}
    result = run_agent(profile)
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"result": result, "profile": profile}, default=str))

    at = AppTest.from_string(_overview_script(path), default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return "\n".join(m.value for m in at.markdown), result["final_plan"]["retirement"][
        "success_probability"
    ]


_BASE = {
    "id": "T", "gender": "Prefer not to say", "income": 100000,
    "monthly_expenses": 3000, "investment_experience_years": 5,
    "filing_status": "single", "has_401k": True, "employer_match_pct": 4.0,
    "has_ira": False, "debt_total": 0, "dependents": 0, "literacy_level": 3,
}


@pytest.mark.slow
def test_overview_offers_a_remedy_when_the_plan_is_failing(tmp_path):
    """Bad news and its remedy belong on the same screen."""
    blob, success = _run_overview(tmp_path, {
        **_BASE, "name": "Failing", "age": 45, "retirement_age": 60,
        "risk_tolerance_score": 50, "current_savings": 5000,
        "monthly_contribution": 100,
    })
    assert success < 75, "fixture stopped failing; pick harsher inputs"
    assert "What would fix this" in blob


@pytest.mark.slow
def test_overview_stays_quiet_when_the_plan_is_healthy(tmp_path):
    """Offering to rescue a plan we just called safe would contradict the page."""
    blob, success = _run_overview(tmp_path, {
        **_BASE, "name": "Healthy", "age": 35, "retirement_age": 65,
        "risk_tolerance_score": 55, "current_savings": 200000,
        "monthly_contribution": 2500,
    })
    assert success >= 75, "fixture stopped passing; pick kinder inputs"
    assert "What would fix this" not in blob


def test_the_remedy_threshold_matches_the_counterfactual_target():
    """One threshold, used everywhere. Two would let the page contradict itself."""
    from src.app.views import tab_projections

    assert tab_projections.TARGET_SUCCESS_PCT == 75.0


# ── Sidebar client card ───────────────────────────────────────────────────────
@pytest.mark.slow
def test_client_card_never_claims_a_stale_probability(plan_file):
    """The card mixes two sources and must not let them contradict.

    Name and ages come from the live form; the success figure comes from the
    last generated plan. Edit an input and the card would otherwise keep
    asserting a probability belonging to inputs that no longer exist.
    """
    root = str(Path(__file__).resolve().parents[1])
    script = (
        f"import sys, json\nsys.path.insert(0, {root!r})\n"
        f"import streamlit as st\n"
        f"st.set_page_config(page_title='test', layout='wide')\n"
        f"from src.app import ui, session\nfrom src.app.views import dashboard\n"
        f"ui.bootstrap()\n"
        f"if not st.session_state.get('last_result'):\n"
        f"    _d = json.load(open({str(plan_file)!r}))\n"
        f"    st.session_state['last_result'] = _d['result']\n"
        f"    st.session_state['last_profile'] = _d['profile']\n"
        f"    session.apply_values({{k: v for k, v in _d['profile'].items() "
        f"if k in session.BY_KEY}})\n"
        f"dashboard.render()\n"
        f"st.session_state['_probe_stale'] = session.plan_is_stale()\n"
    )
    at = AppTest.from_string(script, default_timeout=TIMEOUT)
    at.run()

    def card(app):
        blob = "\n".join(m.value for m in app.markdown if 'class="who"' in m.value)
        assert blob, "client summary card did not render"
        return blob

    assert at.session_state["_probe_stale"] is False
    assert "chance of lasting" in card(at)

    at = _widget(at, "number_input", "ss_age").set_value(58).run()
    assert at.session_state["_probe_stale"] is True
    assert "chance of lasting" not in card(at), (
        "card still shows a success figure for inputs that did not produce it"
    )
    assert "out of date" in card(at)

    at = _widget(at, "number_input", "ss_age").set_value(29).run()
    assert at.session_state["_probe_stale"] is False, "reverting did not clear staleness"
    assert "chance of lasting" in card(at)

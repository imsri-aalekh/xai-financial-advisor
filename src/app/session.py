"""
Session state, field schema and browser persistence
====================================================

Three jobs:

1. **One field schema** (`FIELDS`) that drives the manual form, the intake
   checklist and the profile handed to the agent. Adding a field in one place
   makes it appear everywhere.

2. **The +/- flicker fix.** The old app rewrote widget-bound state on *every*
   rerun whenever a persona was selected (streamlit_app.py:446-463), so
   clicking `+` on Age produced 36 and the next rerun snapped it back to 35.
   The rule enforced here: values are only ever written from a *callback*
   (`on_change` / `on_click`) or during hydration before any widget exists.
   Streamlit runs callbacks before it instantiates widgets, so a callback
   write can never fight a widget's own value. Never call `apply_values()`
   from the body of a page.

3. **Persistence.** The profile is written server-side against an opaque token
   carried in the URL, so a refresh does not lose what the client typed. See
   the note above `_TOKEN_PARAM`.

4. **One value store.** `_SHADOW` holds every field's value in a plain dict, so
   a field stays readable even when its widget was not rendered this run and
   Streamlit has dropped the widget key. Read via `values()` / `current()`.
"""

from __future__ import annotations

import json
import re
import secrets
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st


# ── Field schema ──────────────────────────────────────────────────────────────
# kind: text | select | int | money | float | bool | slider
# `key` is the profile/parser name, `ss` is the session-state + widget key.
FIELDS: list[dict[str, Any]] = [
    # Basic Information
    {"required": True, "key": "name", "ss": "ss_name", "label": "Name", "group": "Basic Information",
     "kind": "text", "default": "", "placeholder": "John Doe",
     "help": "Used to address you in the written explanation."},
    {"required": True, "key": "age", "ss": "ss_age", "label": "Age", "group": "Basic Information",
     "kind": "int", "default": 35, "min": 18, "max": 85, "step": 1},
    {"key": "gender", "ss": "ss_gender", "label": "Gender", "group": "Basic Information",
     "kind": "select", "default": "Prefer not to say",
     "options": ["Male", "Female", "Non-binary", "Prefer not to say"],
     "help": "Used only for pronouns in the written explanation. It is never a "
             "model input; rule R-11 checks for exactly this kind of bias."},
    {"required": True, "key": "income", "ss": "ss_income", "label": "Annual Income", "group": "Basic Information",
     "kind": "money", "default": 100000, "min": 0, "max": 1000000, "step": 5000},
    {"key": "monthly_expenses", "ss": "ss_expenses", "label": "Monthly Expenses",
     "group": "Basic Information", "kind": "money", "default": 5000,
     "min": 0, "max": 50000, "step": 500},

    # Savings & Investment
    {"required": True, "key": "current_savings", "ss": "ss_savings", "label": "Current Savings",
     "group": "Savings & Investment", "kind": "money", "default": 100000,
     "min": 0, "max": 10000000, "step": 10000},
    {"required": True, "key": "monthly_contribution", "ss": "ss_contribution", "label": "Monthly Contribution",
     "group": "Savings & Investment", "kind": "money", "default": 2000,
     "min": 0, "max": 20000, "step": 250},

    # Retirement & Risk
    {"required": True, "key": "retirement_age", "ss": "ss_ret_age", "label": "Target Retirement Age",
     "group": "Retirement & Risk", "kind": "int", "default": 65, "min": 40, "max": 80, "step": 1},
    {"key": "risk_tolerance_score", "ss": "ss_risk", "label": "Risk Tolerance",
     "group": "Retirement & Risk", "kind": "slider", "default": 50, "min": 0, "max": 100,
     "step": 1, "help": "0 = very conservative, 100 = very aggressive"},
    {"key": "investment_experience_years", "ss": "ss_experience",
     "label": "Investment Experience (years)", "group": "Retirement & Risk",
     "kind": "int", "default": 5, "min": 0, "max": 50, "step": 1},

    # Tax & Accounts
    {"key": "filing_status", "ss": "ss_filing", "label": "Filing Status",
     "group": "Tax & Accounts", "kind": "select", "default": "single",
     "options": ["single", "married"]},
    {"key": "has_401k", "ss": "ss_401k", "label": "Has 401(k)", "group": "Tax & Accounts",
     "kind": "bool", "default": True},
    {"key": "employer_match_pct", "ss": "ss_match", "label": "Employer Match",
     "group": "Tax & Accounts", "kind": "float", "default": 4.0,
     "min": 0.0, "max": 10.0, "step": 0.5, "suffix": "%"},
    {"key": "has_ira", "ss": "ss_ira", "label": "Has IRA", "group": "Tax & Accounts",
     "kind": "bool", "default": False},
    {"key": "debt_total", "ss": "ss_debt", "label": "Total Debt", "group": "Tax & Accounts",
     "kind": "money", "default": 0, "min": 0, "max": 1000000, "step": 5000},
    {"key": "dependents", "ss": "ss_dependents", "label": "Dependents",
     "group": "Tax & Accounts", "kind": "int", "default": 0, "min": 0, "max": 10, "step": 1},

    # Explanation depth
    {"key": "literacy_level", "ss": "ss_literacy", "label": "Financial Literacy",
     "group": "Explanation", "kind": "slider", "default": 3, "min": 1, "max": 5, "step": 1,
     "help": "1 = plain language, 5 = full technical detail"},
]

GROUPS = ["Basic Information", "Savings & Investment", "Retirement & Risk", "Tax & Accounts"]

BY_KEY = {f["key"]: f for f in FIELDS}
BY_SS = {f["ss"]: f for f in FIELDS}

LITERACY_LABELS = {1: "Beginner", 2: "Basic", 3: "Intermediate", 4: "Advanced", 5: "Expert"}

# Fields the client is expected to supply: the checklist denominator.
# `literacy_level` is excluded: it is a display preference, not client data.
TRACKED = [f for f in FIELDS if f["key"] != "literacy_level"]

# Fields that actually change the plan. `literacy_level` is excluded: it only
# selects how the explanation is worded, and the Explainability tab rewrites
# that in place without touching the model. Marking a plan out of date because
# the reading level moved would invite a pointless re-run, and because the
# Monte Carlo is stochastic, that re-run would shift every figure on the page.
PLAN_INPUTS = [f for f in FIELDS if f["key"] != "literacy_level"]

_APP_DEFAULTS: dict[str, Any] = {
    "ss_freetext": "",
    "ss_persona": "Custom Input",
    "last_result": None,
    "last_profile": None,
    "intake_mode": "text",       # "text" | "manual"
    "applied_note": "",          # transient confirmation shown after an apply
    "restored": False,           # True once a saved profile has been restored
    "_hydrated": False,
    "_last_saved": None,
}


# ── Formatting ────────────────────────────────────────────────────────────────
def format_value(field: dict, value: Any) -> str:
    """Render a field value for display in the checklist and summaries."""
    if value is None or value == "":
        return "n/a"
    kind = field["kind"]
    if kind == "money":
        return f"${value:,.0f}"
    if kind == "float":
        return f"{value:,.1f}{field.get('suffix', '')}"
    if kind == "bool":
        return "Yes" if value else "No"
    if kind == "slider" and field["key"] == "risk_tolerance_score":
        return f"{value}/100"
    if kind == "slider" and field["key"] == "literacy_level":
        return f"{value} · {LITERACY_LABELS.get(value, '')}"
    if kind == "int":
        return f"{value:,}"
    return str(value).title() if kind == "select" else str(value)


def _coerce(field: dict, value: Any) -> Any:
    """Force an incoming value into the field's type and range."""
    kind = field["kind"]
    try:
        if kind in ("int", "slider", "money"):
            value = int(round(float(value)))
        elif kind == "float":
            value = float(value)
        elif kind == "bool":
            value = bool(value)
        elif kind == "select":
            value = str(value)
            options = field.get("options", [])
            if options and value not in options:
                match = next((o for o in options if o.lower() == value.lower()), None)
                if match is None:
                    raise ValueError(f"{value!r} not in {options}")
                value = match
        else:
            value = str(value)
    except (TypeError, ValueError):
        raise ValueError(f"cannot coerce {value!r} for {field['key']}")

    if "min" in field:
        value = max(field["min"], value)
    if "max" in field:
        value = min(field["max"], value)
    return value


# ── The value store ───────────────────────────────────────────────────────────
# `_SHADOW` holds the authoritative `{profile_key: value}` mapping. It is a
# plain dict under a non-widget key, and that is the whole point.
#
# Streamlit garbage-collects widget-bound state keys whenever the widget is not
# rendered on a given run. `ss_literacy` only exists while the sidebar renders
# its Explanation group, which the intake page switches off, so the key
# disappears, and because callbacks run *before* the script body, `init()` has
# not re-seeded it by the time an `on_change` handler fires. Indexing
# `st.session_state[...]` directly there raised KeyError.
#
# Nothing outside this module should index a widget key. Read through
# `values()` / `current()`, write through `apply_values()`.
_SHADOW = "_profile_values"


def _shadow() -> dict[str, Any]:
    store = st.session_state.get(_SHADOW)
    if not isinstance(store, dict):
        store = {f["key"]: f["default"] for f in FIELDS}
        st.session_state[_SHADOW] = store
    return store


_FREETEXT = "_freetext"


def sync() -> None:
    """Fold any rendered widget values back into the shadow store."""
    store = _shadow()
    for field in FIELDS:
        if field["ss"] in st.session_state:
            store[field["key"]] = st.session_state[field["ss"]]
    # The description box lives only on the intake page. Without this it would
    # read as empty from any other page and be saved over with "".
    if "ss_freetext" in st.session_state:
        store[_FREETEXT] = st.session_state.ss_freetext


def freetext() -> str:
    """The client's description, readable from any page."""
    if "ss_freetext" in st.session_state:
        return st.session_state.ss_freetext
    return _shadow().get(_FREETEXT, "")


def values() -> dict[str, Any]:
    """Every field's current value. Never raises, never omits a field."""
    sync()
    store = _shadow()
    return {f["key"]: store.get(f["key"], f["default"]) for f in FIELDS}


def current(key: str) -> Any:
    """One field's current value, widget-rendered or not."""
    field = BY_KEY[key]
    if field["ss"] in st.session_state:
        return st.session_state[field["ss"]]
    return _shadow().get(key, field["default"])


# ── Initialisation ────────────────────────────────────────────────────────────
def init() -> None:
    """Seed session state and restore any saved profile. Call first on every page."""
    for key, default in _APP_DEFAULTS.items():
        st.session_state.setdefault(key, default)

    store = _shadow()
    for field in FIELDS:
        store.setdefault(field["key"], field["default"])
        # Re-seed the widget key from the shadow. This is what restores a value
        # Streamlit dropped because its widget was absent from the last run.
        st.session_state.setdefault(field["ss"], store[field["key"]])
    _hydrate()


def apply_values(incoming: dict[str, Any]) -> int:
    """Write `{profile_key: value}` into state. Returns the number applied.

    Call this **only** from a widget callback, or before any widget is created.
    Calling it from a page body reintroduces the +/- flicker: the widget would
    render, the client would click `+`, and the next rerun would overwrite the
    incremented value with the old one.
    """
    store = _shadow()
    applied = 0
    for key, raw in incoming.items():
        field = BY_KEY.get(key)
        if field is None:
            continue
        try:
            value = _coerce(field, raw)
        except ValueError:
            continue  # skip anything the parser mis-read rather than crash
        store[key] = value
        st.session_state[field["ss"]] = value
        applied += 1
    return applied


def build_profile() -> dict[str, Any]:
    """Assemble the client profile the agent consumes, from current state."""
    profile = values()
    profile["name"] = profile["name"] or "Client"
    persona = st.session_state.get("ss_persona", "Custom Input")
    profile["id"] = "CUSTOM" if persona == "Custom Input" else persona
    profile["pronouns"] = pronouns_for(profile["gender"])
    profile["goals"] = st.session_state.get("ss_goals") or ["Retirement planning"]
    return profile


def pronouns_for(gender: str) -> dict[str, str]:
    """Pronoun set for the written explanation. Neutral unless stated."""
    if gender == "Male":
        return {"subject": "He", "object": "him", "possessive": "his",
                "subject_lower": "he", "reflexive": "himself"}
    if gender == "Female":
        return {"subject": "She", "object": "her", "possessive": "her",
                "subject_lower": "she", "reflexive": "herself"}
    return {"subject": "They", "object": "them", "possessive": "their",
            "subject_lower": "they", "reflexive": "themselves"}


def has_result() -> bool:
    return st.session_state.get("last_result") is not None


# ── Persistence ───────────────────────────────────────────────────────────────
# The client's inputs survive a refresh so nothing typed is lost.
#
# Deliberately NOT using `streamlit-local-storage`: its `LocalStorage.__init__`
# runs `while st.session_state[key] is None: time.sleep(0.1)` with no timeout,
# waiting on a browser component round trip. If the component never answers
# (blocked iframe, slow client, any error) the script thread hangs forever. That
# is not an acceptable failure mode in the request path.
#
# Instead: an opaque token in the URL identifies the browser, and the profile
# lives in a JSON file server-side. A refresh keeps the URL, so the profile is
# restored. No financial data goes into the URL, only the token.

_TOKEN_PARAM = "s"
_TOKEN_PATTERN = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


def _state_dir() -> Path:
    path = Path(__file__).resolve().parents[2] / "data" / "user_sessions" / "state"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _state_file(token: str) -> Path | None:
    """Path for a token, or None if the token is not well-formed.

    The pattern check is a path-traversal guard: the token reaches us from the
    URL and from a cookie, so it is untrusted input being used as a filename.
    """
    if not token or not _TOKEN_PATTERN.match(token):
        return None
    return _state_dir() / f"{token}.json"


def _token() -> str:
    """Stable token for this browser, taken from the URL or freshly minted."""
    if st.session_state.get("_token"):
        return st.session_state._token

    token = None
    try:
        token = st.query_params.get(_TOKEN_PARAM)
    except Exception:
        pass
    if not token or not _TOKEN_PATTERN.match(str(token)):
        token = secrets.token_urlsafe(12)

    token = str(token)
    st.session_state._token = token

    # Keep it in the URL so a plain refresh still finds it. Only write when it
    # differs, to avoid churning the URL on every rerun.
    try:
        if st.query_params.get(_TOKEN_PARAM) != token:
            st.query_params[_TOKEN_PARAM] = token
    except Exception:
        pass
    return token


def _hydrate() -> None:
    """Restore a saved profile. Writes state at most once, before any widget."""
    if st.session_state.get("_hydrated"):
        return
    st.session_state._hydrated = True

    path = _state_file(_token())
    if path is None or not path.exists():
        return

    try:
        saved = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(saved, dict):
        return

    text = saved.pop(_FREETEXT, None)
    if isinstance(text, str) and text:
        st.session_state.ss_freetext = text
        _shadow()[_FREETEXT] = text
    if apply_values(saved) or text:
        st.session_state.restored = True


def save() -> None:
    """Persist the current profile. Safe to call from any event handler."""
    payload = values()
    payload[_FREETEXT] = freetext()
    blob = json.dumps(payload)
    if st.session_state.get("_last_saved") == blob:
        return  # nothing changed

    path = _state_file(_token())
    if path is None:
        return
    try:
        path.write_text(blob)
        st.session_state._last_saved = blob
    except OSError:
        pass  # never let a storage failure surface to the client


# ── Validation ────────────────────────────────────────────────────────────────
def validation_errors() -> list[str]:
    """Problems that would make a generated plan meaningless or wrong.

    Deliberately short. Every numeric field has a workable default, so the only
    things worth blocking on are a genuinely absent answer and a combination
    that cannot be projected at all.
    """
    v = values()
    problems: list[str] = []

    if not str(v.get("name", "")).strip():
        problems.append("Add a **name** so the written explanation can address you.")

    if v["retirement_age"] <= v["age"]:
        problems.append(
            f"**Target retirement age** ({v['retirement_age']}) must be later than "
            f"your current age ({v['age']}), otherwise there is nothing to project."
        )

    if not v["income"]:
        problems.append(
            "Add your **annual income**. Tax, contributions and your retirement "
            "target are all worked out from it."
        )

    if not v["current_savings"] and not v["monthly_contribution"]:
        problems.append(
            "Add either **current savings** or a **monthly contribution**. With "
            "both at zero there is nothing to grow."
        )

    return problems


def label_for(field: dict) -> str:
    """Widget label, marked with an asterisk when the field is required."""
    return f"{field['label']} *" if field.get("required") else field["label"]


# ── Plan freshness ────────────────────────────────────────────────────────────
def plan_is_stale() -> bool:
    """True when the inputs have moved on since the displayed plan was built.

    Without this the app silently shows one person's plan while the form holds
    another's, and nothing on screen says so.
    """
    previous = st.session_state.get("last_profile")
    if not previous:
        return False
    now = values()
    return any(now[f["key"]] != previous.get(f["key"]) for f in PLAN_INPUTS)


def changed_fields() -> list[str]:
    """Labels of the fields that differ from the displayed plan."""
    previous = st.session_state.get("last_profile") or {}
    now = values()
    return [
        f["label"] for f in PLAN_INPUTS if now[f["key"]] != previous.get(f["key"])
    ]


# ── Saved clients ─────────────────────────────────────────────────────────────
# Every generated plan is snapshotted so earlier people can be reloaded rather
# than retyped, and so the inputs accumulate as a dataset.
_MAX_CLIENTS = 25


def _clients_file() -> Path | None:
    path = _state_file(_token())
    return None if path is None else path.with_name(f"{path.stem}_clients.json")


def list_clients() -> list[dict[str, Any]]:
    path = _clients_file()
    if path is None or not path.exists():
        return []
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def save_client(profile: dict[str, Any], result: dict[str, Any]) -> None:
    """Snapshot a generated plan's inputs. Most recent first, newest wins."""
    path = _clients_file()
    if path is None:
        return
    plan = result.get("final_plan", {}) or {}
    entry = {
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "name": profile.get("name") or "Client",
        "age": profile.get("age"),
        "rating": plan.get("plan_rating", ""),
        "success": plan.get("retirement", {}).get("success_probability"),
        "profile": {f["key"]: profile.get(f["key"], f["default"]) for f in FIELDS},
    }
    others = [c for c in list_clients() if not _same_client(c, entry)]
    try:
        path.write_text(json.dumps([entry] + others[: _MAX_CLIENTS - 1], default=str))
    except OSError:
        pass


def _same_client(a: dict, b: dict) -> bool:
    """Same name and age counts as the same person, so re-runs replace."""
    return (
        str(a.get("name", "")).strip().lower() == str(b.get("name", "")).strip().lower()
        and a.get("age") == b.get("age")
    )


def load_client(entry: dict[str, Any]) -> int:
    """Restore a saved client into the form. Callback only."""
    return apply_values(entry.get("profile", {}))


def clear() -> None:
    """Forget the client entirely: the saved copy and the current inputs."""
    path = _state_file(st.session_state.get("_token", ""))
    if path is not None:
        for target in (path, path.with_name(f"{path.stem}_clients.json")):
            try:
                target.unlink(missing_ok=True)
            except OSError:
                pass

    store = _shadow()
    for field in FIELDS:
        store[field["key"]] = field["default"]
        st.session_state[field["ss"]] = field["default"]
    store[_FREETEXT] = ""
    for key in ("ss_freetext", "last_result", "last_profile", "applied_note"):
        st.session_state[key] = _APP_DEFAULTS.get(key, "")
    st.session_state.ss_persona = "Custom Input"
    st.session_state.restored = False
    st.session_state._last_saved = None

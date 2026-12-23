"""
app.py

Streamlit entry point for the Rural AI Assistant - a single agent spanning
BOTH Government Services and Financial Services (Milestone 4).

UI design (Milestone 4, Features 6-8): a modern AI-product feel (inspired
by ChatGPT / Claude / Perplexity / Copilot) rather than an admin dashboard -
custom CSS for rounded cards/soft shadows/hover states, a large time-of-day
greeting with an at-a-glance summary, six dashboard cards (Profile,
Applications, Loans, Tasks, Notifications, Quick Actions), one-click Quick
Action buttons that "type" a message into the chat, an animated-looking
step timeline instead of a plain bullet list, avatared chat bubbles with
timestamps, retrieved-context cards instead of raw expandable text, and
colored priority badges on notifications.

Milestone 3 behavior (persistence + proactive greeting) and Milestone 4
Feature 1-5 backend (Financial Assistant tools, shared RAG, cross-domain
reasoning, proactive opportunity detection) are unchanged - this file only
changes how it's all presented.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import os
from datetime import datetime

import streamlit as st

from agents.government_agent import GovernmentAgent
from database import crud
from state.agent_state import AgentStateManager
from utils.llm import DEFAULT_MODEL_NAME
from dotenv import load_dotenv
load_dotenv(override=True)
st.set_page_config(
    page_title="Rural AI Assistant",
    page_icon="🏡",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Visual design system (Feature 8): rounded cards, soft shadows, hover
# states, badges, and a timeline component, layered on top of Streamlit's
# native widgets via a single injected stylesheet - no flashy effects, just
# a clean, consistent, modern look.
# ---------------------------------------------------------------------------
_CUSTOM_CSS = """
<style>
:root {
    --raa-primary: #2F6F4F;
    --raa-primary-light: #E9F5EE;
    --raa-accent: #C97B2E;
    --raa-danger: #C0392B;
    --raa-border: #E5E7EB;
    --raa-text-muted: #6B7280;
}

/* Bordered containers (dashboard cards, chat panel, actions panel, forms,
   trackers, context cards) all get a consistent modern card treatment. */
[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 16px !important;
    border: 1px solid var(--raa-border) !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
    transition: box-shadow 0.18s ease;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.08);
}

/* Buttons: rounded, subtle lift on hover. */
div.stButton > button {
    border-radius: 10px;
    transition: all 0.15s ease;
}
div.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 3px 10px rgba(0, 0, 0, 0.10);
    border-color: var(--raa-primary);
    color: var(--raa-primary);
}

/* Greeting header */
.raa-greeting {
    font-size: 2rem;
    font-weight: 700;
    margin-bottom: 0.1rem;
    color: #1F2937;
}
.raa-summary {
    color: var(--raa-text-muted);
    font-size: 1rem;
    margin-top: 0;
    margin-bottom: 1rem;
}

/* Priority / status badges */
.raa-badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    margin-left: 6px;
    white-space: nowrap;
}
.raa-badge-high   { background: #FDECEC; color: var(--raa-danger); }
.raa-badge-medium { background: #FFF4E5; color: var(--raa-accent); }
.raa-badge-low    { background: #EAF3EA; color: var(--raa-primary); }
.raa-badge-info   { background: #EAF1FB; color: #2255A4; }

.raa-dot-unread { color: #2F6F9F; }
.raa-dot-read   { color: #C7CCD1; }

/* Agent status timeline */
.raa-timeline {
    margin: 0;
    padding: 0;
}
.raa-timeline-step {
    position: relative;
    padding: 5px 0 5px 20px;
    margin-left: 4px;
    border-left: 2px solid var(--raa-border);
    font-size: 0.92rem;
}
.raa-timeline-step:last-child {
    border-left: 2px solid transparent;
}
.raa-timeline-step::before {
    content: "";
    position: absolute;
    left: -6px;
    top: 12px;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--raa-primary);
}

/* Retrieved-context cards */
.raa-context-card {
    border: 1px solid var(--raa-border);
    border-radius: 12px;
    padding: 10px 14px;
    margin-bottom: 10px;
}
.raa-context-card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.raa-context-source {
    font-weight: 600;
    font-size: 0.9rem;
}
.raa-context-snippet {
    color: var(--raa-text-muted);
    font-size: 0.85rem;
    margin-top: 6px;
    line-height: 1.4;
}

/* Chat message timestamp */
.raa-timestamp {
    color: var(--raa-text-muted);
    font-size: 0.72rem;
    margin-top: 2px;
}
</style>
"""
st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Visual application form + status tracker (Government)
#
# Instead of just a text confirmation ("your application is filled" / "here
# is your tracking ID"), these render an actual (mock) form with its fields,
# and a status tracker with stages, so applying for a scheme looks and feels
# like using a real government portal.
# ---------------------------------------------------------------------------
_GOV_TRACKER_STAGES = ["Submitted", "Verification Pending", "Approved"]


def _gov_tracker_stages_and_markers(status: str) -> tuple[list[str], list[str]]:
    """Map an application status to (stage labels, stage markers) for the tracker."""
    if status == "Rejected":
        return ["Submitted", "Verification Pending", "Rejected"], ["✅", "✅", "❌"]
    if status == "Approved":
        return _GOV_TRACKER_STAGES, ["✅", "✅", "✅"]
    if status == "Verification Pending":
        return _GOV_TRACKER_STAGES, ["✅", "✅", "⚪"]
    if status == "Additional Documents Required":
        return _GOV_TRACKER_STAGES, ["✅", "⚠️", "⚪"]
    if status == "Submitted":
        return _GOV_TRACKER_STAGES, ["✅", "⚪", "⚪"]
    return _GOV_TRACKER_STAGES, ["⚪", "⚪", "⚪"]  # Draft / unknown


def render_status_tracker(data: dict, key_prefix: str) -> None:
    """Render a horizontal stage tracker (Submitted → Verification → Approved) for a government application."""
    status = data.get("status", "Draft")
    stages, markers = _gov_tracker_stages_and_markers(status)

    with st.container(border=True):
        st.markdown(f"**🧾 Application Tracker** · `{data.get('application_id', '—')}`")
        if data.get("scheme_name"):
            st.caption(data["scheme_name"])

        cols = st.columns(len(stages))
        for col, label, marker in zip(cols, stages, markers):
            with col:
                st.markdown(f"<div style='text-align:center;font-size:1.4rem'>{marker}</div>", unsafe_allow_html=True)
                st.markdown(f"<div style='text-align:center;font-size:0.8rem;color:gray'>{label}</div>", unsafe_allow_html=True)

        if status == "Additional Documents Required" and data.get("missing_documents"):
            st.warning("Waiting on: " + ", ".join(data["missing_documents"]))
        if data.get("remarks"):
            st.caption(f"Remarks: {data['remarks']}")


def render_application_form_card(data: dict, submitted: bool, key_prefix: str) -> None:
    """Render an actual (read-only, mock) government application form with the applicant's details."""
    title = "✅ Application Submitted" if submitted else "📝 Application Form (Draft)"
    with st.container(border=True):
        st.markdown(f"**{title}**")
        if data.get("scheme_name"):
            st.caption(data["scheme_name"])

        field_col_1, field_col_2 = st.columns(2)
        with field_col_1:
            st.text_input(
                "Applicant Name", value=str(data.get("applicant_name") or "—"),
                disabled=True, key=f"{key_prefix}_name",
            )
            st.text_input(
                "Aadhaar Number", value=str(data.get("aadhaar_number") or "—"),
                disabled=True, key=f"{key_prefix}_aadhaar",
            )
        with field_col_2:
            land_value = data.get("land_size_acres")
            st.text_input(
                "Land Size (acres)", value=str(land_value) if land_value is not None else "—",
                disabled=True, key=f"{key_prefix}_land",
            )
            st.text_input(
                "Additional Notes", value=str(data.get("additional_details") or "—"),
                disabled=True, key=f"{key_prefix}_notes",
            )

        if submitted:
            st.success(f"Application ID: `{data.get('application_id')}` · Status: **{data.get('status')}**")
            if data.get("missing_documents"):
                st.warning("Missing documents: " + ", ".join(data["missing_documents"]))


# ---------------------------------------------------------------------------
# Visual loan form + status tracker (Financial) - Milestone 4.
#
# NOTE: the agent already emits "loan_submitted" / "loan_tracker" form
# events (see agents/government_agent.py._update_state), but until now
# nothing rendered them - submitted loans showed only a text confirmation.
# These two renderers close that gap, mirroring the government form/tracker
# pattern above for visual consistency across both domains.
# ---------------------------------------------------------------------------
_LOAN_TRACKER_STAGES = ["Submitted", "Under Review", "Approved", "Disbursed"]
_LOAN_STAGE_INDEX = {stage: i for i, stage in enumerate(_LOAN_TRACKER_STAGES)}


def _loan_tracker_stages_and_markers(status: str) -> tuple[list[str], list[str]]:
    """Map a loan status to (stage labels, stage markers) for the tracker."""
    if status == "Rejected":
        return ["Submitted", "Under Review", "Rejected"], ["✅", "✅", "❌"]
    current_index = _LOAN_STAGE_INDEX.get(status, 0)
    markers = [
        "✅" if i < current_index else ("🔵" if i == current_index else "⚪")
        for i in range(len(_LOAN_TRACKER_STAGES))
    ]
    return _LOAN_TRACKER_STAGES, markers


def render_loan_form_card(data: dict, key_prefix: str) -> None:
    """Render a read-only (mock) loan application summary form."""
    with st.container(border=True):
        st.markdown("**✅ Loan Application Submitted**")
        if data.get("loan_type"):
            st.caption(data["loan_type"])

        field_col_1, field_col_2 = st.columns(2)
        with field_col_1:
            st.text_input(
                "Requested Amount (₹)", value=f"{data.get('requested_amount', '—')}",
                disabled=True, key=f"{key_prefix}_req",
            )
            st.text_input(
                "Recommended Amount (₹)", value=f"{data.get('recommended_amount', '—')}",
                disabled=True, key=f"{key_prefix}_rec",
            )
        with field_col_2:
            st.text_input(
                "Interest Rate (% p.a.)", value=f"{data.get('interest_rate', '—')}",
                disabled=True, key=f"{key_prefix}_rate",
            )
            st.text_input(
                "Loan ID", value=str(data.get("loan_id") or "—"),
                disabled=True, key=f"{key_prefix}_id",
            )

        st.success(f"Loan ID: `{data.get('loan_id')}` · Status: **{data.get('status')}**")
        if data.get("remarks"):
            st.caption(f"Purpose: {data['remarks']}")


def render_loan_tracker(data: dict, key_prefix: str) -> None:
    """Render a horizontal stage tracker (Submitted → Under Review → Approved → Disbursed) for a loan."""
    status = data.get("status", "Submitted")
    stages, markers = _loan_tracker_stages_and_markers(status)

    with st.container(border=True):
        st.markdown(f"**💰 Loan Tracker** · `{data.get('loan_id', '—')}`")
        if data.get("loan_type"):
            st.caption(data["loan_type"])

        cols = st.columns(len(stages))
        for col, label, marker in zip(cols, stages, markers):
            with col:
                st.markdown(f"<div style='text-align:center;font-size:1.4rem'>{marker}</div>", unsafe_allow_html=True)
                st.markdown(f"<div style='text-align:center;font-size:0.8rem;color:gray'>{label}</div>", unsafe_allow_html=True)

        if data.get("remarks"):
            st.caption(f"Purpose: {data['remarks']}")


def render_form_event(event: dict, key_prefix: str) -> None:
    """Dispatch a single captured form/tracker event (government or financial) to the right renderer."""
    kind = event.get("kind")
    data = event.get("data", {})
    if kind == "draft_form":
        render_application_form_card(data, submitted=False, key_prefix=key_prefix)
    elif kind == "submitted_form":
        render_application_form_card(data, submitted=True, key_prefix=f"{key_prefix}_form")
        render_status_tracker(data, key_prefix=f"{key_prefix}_tracker")
    elif kind == "tracker":
        render_status_tracker(data, key_prefix=key_prefix)
    elif kind == "loan_submitted":
        render_loan_form_card(data, key_prefix=f"{key_prefix}_loanform")
        render_loan_tracker(data, key_prefix=f"{key_prefix}_loantracker")
    elif kind == "loan_tracker":
        render_loan_tracker(data, key_prefix=key_prefix)


# ---------------------------------------------------------------------------
# Agent status timeline (Feature 6) - a lightweight styled substitute for
# an "animated" step-by-step indicator: each step is one timeline node,
# rendered progressively as events stream in (during a live turn) or all
# at once (for past turns).
# ---------------------------------------------------------------------------
def render_timeline(steps: list[str]) -> None:
    html = "<div class='raa-timeline'>" + "".join(
        f"<div class='raa-timeline-step'>{step}</div>" for step in steps
    ) + "</div>"
    st.markdown(html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Retrieved-context cards (Feature 6) - replaces raw expandable text with a
# small card per retrieved chunk: document name, relevance, and a snippet.
# ---------------------------------------------------------------------------
def render_context_card(chunk: dict) -> None:
    score = chunk.get("score")
    relevance = f"{score * 100:.0f}%" if isinstance(score, (int, float)) else "n/a"
    snippet = chunk.get("content", "")
    if len(snippet) > 240:
        snippet = snippet[:237] + "..."
    st.markdown(
        f"""<div class="raa-context-card">
    <div class="raa-context-card-header">
        <span class="raa-context-source">📄 {chunk.get('source', 'unknown')}</span>
        <span class="raa-badge raa-badge-info">Relevance: {relevance}</span>
    </div>
    <div class="raa-context-snippet">{snippet}</div>
</div>""",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Notification badges (Feature 6) - a simple keyword heuristic assigns a
# priority label/color, since the Notification table itself has no
# priority column (kept as-is to avoid an unnecessary schema change).
# ---------------------------------------------------------------------------
def _notification_priority(message: str) -> tuple[str, str]:
    """Return (badge_css_class, label) for a notification message."""
    lowered = message.lower()
    if "additional document" in lowered or "on hold" in lowered or "needs" in lowered:
        return "raa-badge-high", "Action Needed"
    if "status changed" in lowered or "approved" in lowered or "submitted" in lowered:
        return "raa-badge-medium", "Update"
    return "raa-badge-low", "Info"


def render_notification_row(note: dict) -> None:
    dot = "🔵" if not note["is_read"] else "⚪"
    badge_class, badge_label = _notification_priority(note["message"])
    st.markdown(
        f"{dot} {note['message']} "
        f"<span class='raa-badge {badge_class}'>{badge_label}</span>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
def _seed_opening_turn() -> None:
    """
    Seed chat history with the agent's proactive opening message - shown
    immediately on load, before the user types anything. This is what
    makes onboarding / "welcome back, here's what's pending" happen
    automatically rather than waiting for a first user message.
    """
    st.session_state.chat_history = [
        {
            "role": "assistant",
            "content": st.session_state.agent.opening_message,
            "timestamp": datetime.now().strftime("%I:%M %p"),
        }
    ]
    st.session_state.turn_action_logs = [["🧠 Checking your profile, applications, tasks, and notifications..."]]
    st.session_state.turn_retrieved_contexts = [[]]
    st.session_state.turn_form_events = [[]]


def _init_session_state() -> None:
    """Initialize the Streamlit session state on first load."""
    if "agent" not in st.session_state:
        st.session_state.agent = GovernmentAgent()
        _seed_opening_turn()
    if "active_domain" not in st.session_state:
        st.session_state.active_domain = "government"


def _reset_session() -> None:
    st.session_state.agent = GovernmentAgent()
    _seed_opening_turn()


_init_session_state()


# ---------------------------------------------------------------------------
# Sidebar - Rural AI Assistant nav (Government / Financial), history,
# notifications, and settings.
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🏡 Rural AI Assistant")
    st.caption("Government + Financial Services, together")
    st.markdown("---")

    st.markdown("#### Services")
    if st.button(
        "🏛️ Government Services", use_container_width=True,
        type="primary" if st.session_state.active_domain == "government" else "secondary",
    ):
        st.session_state.active_domain = "government"
        st.rerun()
    if st.button(
        "💰 Financial Services", use_container_width=True,
        type="primary" if st.session_state.active_domain == "financial" else "secondary",
    ):
        st.session_state.active_domain = "financial"
        st.rerun()
    st.caption("_One assistant, both domains - it reasons across whichever you need._")

    st.markdown("---")
    with st.expander("🗂️ History", expanded=False):
        user_turns = [m["content"] for m in st.session_state.chat_history if m["role"] == "user"]
        if user_turns:
            for i, turn_text in enumerate(user_turns, start=1):
                preview = turn_text if len(turn_text) <= 40 else turn_text[:37] + "..."
                st.caption(f"{i}. {preview}")
        else:
            st.caption("_No messages yet this session._")

    with st.expander("🔔 Notifications", expanded=False):
        _sidebar_user = crud.get_current_user()
        _sidebar_notes = crud.list_notifications_for_user(_sidebar_user["id"], limit=10) if _sidebar_user else []
        if _sidebar_notes:
            for note in _sidebar_notes:
                render_notification_row(note)
        else:
            st.caption("_No notifications yet._")

    with st.expander("⚙️ Settings", expanded=False):
        st.caption(f"**Model:** `{os.getenv('MODEL_NAME', DEFAULT_MODEL_NAME)}`")
        st.caption("Profile, applications, loans, tasks & notifications persist in a local SQLite database (`rural_assistant.db`).")
        if st.button("🔄 Reset conversation", use_container_width=True):
            _reset_session()
            st.rerun()
        st.caption("_(Reset conversation clears the chat only - your saved profile, applications, and loans are untouched.)_")

        st.markdown("---")
        st.caption("⚠️ Danger zone")
        confirm_wipe = st.checkbox("I understand this deletes all local data", key="confirm_wipe")
        if st.button("🗑️ Erase ALL local data", use_container_width=True, disabled=not confirm_wipe):
            from database.db import DB_PATH

            if DB_PATH.exists():
                DB_PATH.unlink()
            _reset_session()
            st.rerun()


# ---------------------------------------------------------------------------
# Top area - time-of-day greeting + at-a-glance summary (Feature 6)
# ---------------------------------------------------------------------------
_dashboard_snapshot = AgentStateManager().load_snapshot()

_hour = datetime.now().hour
_time_greeting = "Good Morning" if _hour < 12 else ("Good Afternoon" if _hour < 17 else "Good Evening")
_display_name = _dashboard_snapshot.user["name"] if _dashboard_snapshot.user else "there"

st.markdown(f"<div class='raa-greeting'>{_time_greeting}, {_display_name}.</div>", unsafe_allow_html=True)

if _dashboard_snapshot.needs_onboarding:
    _summary_text = "Let's get your profile set up so I can start helping."
else:
    _summary_bits = []
    if _dashboard_snapshot.active_applications:
        n = len(_dashboard_snapshot.active_applications)
        _summary_bits.append(f"{n} active application{'s' if n != 1 else ''}")
    if _dashboard_snapshot.active_loans:
        n = len(_dashboard_snapshot.active_loans)
        _summary_bits.append(f"{n} active loan{'s' if n != 1 else ''}")
    if _dashboard_snapshot.pending_tasks:
        n = len(_dashboard_snapshot.pending_tasks)
        _summary_bits.append(f"{n} pending task{'s' if n != 1 else ''}")
    _summary_text = ("You have " + ", ".join(_summary_bits) + ".") if _summary_bits else "You're all caught up!"
st.markdown(f"<div class='raa-summary'>{_summary_text}</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Dashboard cards - Profile, Applications, Loans, Tasks, Notifications,
# Quick Actions. Queried fresh from the database on every rerun, so it
# reflects the latest state immediately after any tool call changes it.
# ---------------------------------------------------------------------------
row1_col1, row1_col2, row1_col3 = st.columns(3, gap="medium")
row2_col1, row2_col2, row2_col3 = st.columns(3, gap="medium")

with row1_col1:
    st.markdown("##### 👤 Profile")
    with st.container(height=200, border=True):
        if _dashboard_snapshot.user:
            u = _dashboard_snapshot.user
            st.markdown(f"**{u['name']}**")
            st.caption(f"Village: {u.get('village') or '—'}")
            st.caption(f"District: {u.get('district') or '—'}")
            if u.get("phone"):
                st.caption(f"Phone: {u['phone']}")
        else:
            st.caption("_No profile yet - the assistant will ask for your details to get started._")

with row1_col2:
    st.markdown("##### 📄 Applications")
    with st.container(height=200, border=True):
        if _dashboard_snapshot.active_applications:
            for app_row in _dashboard_snapshot.active_applications:
                st.markdown(f"**{app_row['scheme_name']}**")
                st.caption(f"`{app_row['application_id']}` · {app_row['status']}")
        else:
            st.caption("_No active applications._")

with row1_col3:
    st.markdown("##### 💰 Loans")
    with st.container(height=200, border=True):
        if _dashboard_snapshot.active_loans:
            for loan_row in _dashboard_snapshot.active_loans:
                st.markdown(f"**{loan_row['loan_type']}**")
                st.caption(f"`{loan_row['loan_id']}` · {loan_row['status']}")
        else:
            st.caption("_No active loans._")

with row2_col1:
    st.markdown("##### 📌 Tasks")
    with st.container(height=200, border=True):
        if _dashboard_snapshot.pending_tasks:
            for task_row in _dashboard_snapshot.pending_tasks:
                priority_badge = {"High": "raa-badge-high", "Medium": "raa-badge-medium", "Low": "raa-badge-low"}.get(
                    task_row["priority"], "raa-badge-low"
                )
                st.markdown(
                    f"**{task_row['title']}** <span class='raa-badge {priority_badge}'>{task_row['priority']}</span>",
                    unsafe_allow_html=True,
                )
        else:
            st.caption("_Nothing pending. You're all caught up!_")

with row2_col2:
    st.markdown("##### 🔔 Notifications")
    with st.container(height=200, border=True):
        if _dashboard_snapshot.user:
            recent_notifications = crud.list_notifications_for_user(_dashboard_snapshot.user["id"], limit=6)
        else:
            recent_notifications = []
        if recent_notifications:
            for note in recent_notifications[:5]:
                render_notification_row(note)
        else:
            st.caption("_No notifications yet._")

with row2_col3:
    st.markdown("##### ⚡ Quick Actions")
    with st.container(height=200, border=True):
        _gov_actions = [
            ("📝 Apply for PM-Kisan", "I want to apply for PM Kisan."),
            ("🔎 Track Application", "What's the status of my applications?"),
        ]
        _fin_actions = [
            ("💳 Check Balance", "What's my account balance?"),
            ("📊 Loan Eligibility", "Can you check my eligibility for an agriculture loan?"),
            ("🧮 EMI Calculator", "Can you calculate the EMI for a Rs. 100,000 loan at 8.5% over 24 months?"),
            ("💡 Financial Advice", "What loan options do I have?"),
        ]
        _quick_actions = _gov_actions if st.session_state.active_domain == "government" else _fin_actions
        for label, prompt_text in _quick_actions:
            if st.button(label, use_container_width=True, key=f"qa_{label}"):
                st.session_state.pending_prompt = prompt_text
                st.rerun()
        if st.button("🆕 Start New Conversation", use_container_width=True, key="qa_new_convo"):
            _reset_session()
            st.rerun()

st.markdown("---")


# ---------------------------------------------------------------------------
# Chat (left) + live Agent Status timeline (right)
# ---------------------------------------------------------------------------
chat_col, actions_col = st.columns([2, 1], gap="large")

_USER_AVATAR = "🧑‍🌾"
_ASSISTANT_AVATAR = "🤖"

with chat_col:
    st.subheader("💬 Chat")
    chat_box = st.container(height=480, border=True)
    with chat_box:
        assistant_turn_index = 0
        for message in st.session_state.chat_history:
            avatar = _USER_AVATAR if message["role"] == "user" else _ASSISTANT_AVATAR
            with st.chat_message(message["role"], avatar=avatar):
                st.markdown(message["content"])
                if message.get("timestamp"):
                    st.markdown(f"<div class='raa-timestamp'>{message['timestamp']}</div>", unsafe_allow_html=True)
                if message["role"] == "assistant":
                    form_events = (
                        st.session_state.turn_form_events[assistant_turn_index]
                        if assistant_turn_index < len(st.session_state.turn_form_events)
                        else []
                    )
                    for event_index, event in enumerate(form_events):
                        render_form_event(event, key_prefix=f"hist_{assistant_turn_index}_{event_index}")
                    assistant_turn_index += 1

with actions_col:
    st.subheader("🛠️ Agent Status")
    actions_box = st.container(height=480, border=True)
    with actions_box:
        if not st.session_state.turn_action_logs:
            st.caption("_Agent steps will appear here as they happen._")
        for turn_index, log_lines in enumerate(st.session_state.turn_action_logs, start=1):
            st.markdown(f"**Turn {turn_index}**")
            render_timeline(log_lines)
            st.markdown("")

    with st.expander("🔎 Retrieved Context", expanded=False):
        any_context_shown = False
        for turn_index, chunks in enumerate(st.session_state.turn_retrieved_contexts, start=1):
            if not chunks:
                continue
            any_context_shown = True
            st.markdown(f"**Turn {turn_index}**")
            for chunk in chunks:
                render_context_card(chunk)
        if not any_context_shown:
            st.caption("_Retrieved passages will appear here after an informational question._")

    with st.expander("🧾 Structured state (debug)"):
        st.json(st.session_state.agent.state.as_dict())

# Chat input (Streamlit renders this pinned to the bottom of the page).
# A Quick Action button click sets `pending_prompt`, which takes priority
# over whatever's typed in the box this run - this is what makes clicking
# "Check Balance" behave exactly like typing and sending that message.
_typed_input = st.chat_input(
    "Ask about a scheme, check your balance, apply for a loan, or anything else..."
)
user_input = st.session_state.pop("pending_prompt", None) or _typed_input

if user_input:
    _now_str = datetime.now().strftime("%I:%M %p")

    # 1. Show the user's message immediately.
    st.session_state.chat_history.append({"role": "user", "content": user_input, "timestamp": _now_str})
    with chat_box:
        with st.chat_message("user", avatar=_USER_AVATAR):
            st.markdown(user_input)
            st.markdown(f"<div class='raa-timestamp'>{_now_str}</div>", unsafe_allow_html=True)

    # 2. Stream the agent's reasoning live into the Agent Status timeline,
    #    and reveal the final answer in the chat panel once ready.
    with actions_box:
        st.markdown(f"**Turn {len(st.session_state.turn_action_logs) + 1}**")
        live_steps_placeholder = st.empty()

    with chat_col:
        with chat_box:
            with st.chat_message("assistant", avatar=_ASSISTANT_AVATAR):
                answer_placeholder = st.empty()
                answer_placeholder.markdown("_Thinking..._")
                form_placeholder = st.container()

    steps_so_far: list[str] = []
    final_answer = ""

    for event in st.session_state.agent.reply_stream(user_input):
        if event["type"] == "step":
            steps_so_far.append(event["text"])
            with live_steps_placeholder:
                render_timeline(steps_so_far)
        elif event["type"] == "final":
            final_answer = event["text"]
            answer_placeholder.markdown(final_answer)

    # 3. Persist this turn's chat message, action log, retrieved context,
    #    and form/tracker events (if any) for future reruns.
    live_form_events = list(st.session_state.agent.last_form_events)
    new_turn_index = len(st.session_state.turn_form_events)
    with form_placeholder:
        for event_index, form_event in enumerate(live_form_events):
            render_form_event(form_event, key_prefix=f"live_{new_turn_index}_{event_index}")

    st.session_state.chat_history.append(
        {"role": "assistant", "content": final_answer, "timestamp": datetime.now().strftime("%I:%M %p")}
    )
    st.session_state.turn_action_logs.append(steps_so_far)
    st.session_state.turn_retrieved_contexts.append(list(st.session_state.agent.last_retrieved_context))
    st.session_state.turn_form_events.append(live_form_events)
    st.rerun()

# Example prompts to help users get started (shown until the first real
# user message - the seeded opening message alone doesn't count).
if len(st.session_state.chat_history) <= 1:
    st.markdown("#### Try asking:")
    example_cols = st.columns(2)
    examples = [
        "I need financial help for farming.",
        "My crop was damaged - what are my options?",
        "I want to apply for PM Kisan.",
        "What's my account balance?",
    ]
    for i, example in enumerate(examples):
        example_cols[i % 2].markdown(f"- _{example}_")

"""
agents/government_agent.py

The Rural Assistant agent: an autonomous assistant that decides which
tools to call in order to satisfy a user's request, spanning BOTH
government schemes and financial services (Milestone 4). The class is
still named `GovernmentAgent` for backward compatibility with the rest of
the codebase (app.py, tests) - it now binds the combined tool set from
both `tools/government_tools.py` and `tools/financial_tools.py`, and
reasons across both domains using a single unified system prompt.

Implementation notes
---------------------
This intentionally does NOT use LangChain's older `initialize_agent` /
`AgentExecutor` APIs. Those are legacy, harder to inspect/extend, and are
being phased out in favor of directly working with tool-calling chat models.

Instead, this agent uses the modern tool-calling pattern:

    1. Bind tools to the chat model with `llm.bind_tools(tools)`.
    2. Invoke the model on the running message list.
    3. If the model's response contains `tool_calls`, execute each tool
       locally and append a `ToolMessage` with the result.
    4. Loop until the model responds with plain content (no more tool
       calls), or a safety iteration limit is reached.

Several additional pieces support a more "agentic" demo experience:

* `reply_stream()` - a generator that yields step-by-step progress events
  (e.g. "🔍 Looking up PM-Kisan...", "✓ PM-Kisan found") as they happen,
  so the UI can render live agent reasoning instead of just a final answer.
* `ApplicationState` - a small, explicit state object that tracks what the
  agent has learned about the current application (scheme, applicant name,
  Aadhaar number, land area, eligibility, application ID, status). This is
  deliberately shaped so that a future migration to LangGraph could reuse
  it directly as the graph's state schema.
* Milestone 3 - persistent, proactive behavior: on construction, the agent
  initializes the local SQLite database (see database/) and asks the
  `AgentStateManager` (see state/agent_state.py) for a snapshot of the
  user's profile, active applications, pending tasks, and unread
  notifications. That snapshot is injected as an extra system message so
  the LLM knows immediately whether a profile already exists (never ask
  twice) and what's outstanding, without needing a tool round-trip just to
  find out. `self.opening_message` holds a ready-to-display proactive
  greeting the UI can show the instant the app loads, before the user has
  typed anything.
* `self.last_form_events` captures form-and-status data (draft form,
  submitted form, status tracker snapshots) whenever `fill_application`,
  `submit_application`, `track_application`, `complete_task`,
  `submit_loan_application`, or `track_loan` run, so the UI can render an
  actual application/loan form and status tracker instead of only a text
  confirmation.
* Milestone 4 - cross-domain reasoning: the injected context message also
  includes the user's active loan applications and any cross-domain
  "opportunities" detected by `state/opportunity_engine.py` (e.g. an
  approved government scheme suggesting Kisan Credit Card eligibility), so
  the LLM can proactively mention them without the user asking first.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterator, List, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from database.db import init_db
from prompts.system_prompt import SYSTEM_PROMPT
from state.agent_state import AgentSnapshot, AgentStateManager
from tools.financial_tools import ALL_FINANCIAL_TOOLS
from tools.government_tools import ALL_TOOLS
from utils.llm import get_llm

MAX_TOOL_ITERATIONS: int = 6


@dataclass
class ApplicationState:
    """
    Explicit, structured state for the current application-in-progress.

    This is intentionally a plain dataclass (not hidden inside chat
    history) so the demo can show a "state object" panel, and so a future
    LangGraph migration can adopt this shape as its graph state with
    minimal changes.
    """

    scheme: Optional[str] = None
    user_name: Optional[str] = None
    aadhaar: Optional[str] = None
    land_area: Optional[float] = None
    annual_income: Optional[float] = None
    eligible: Optional[bool] = None
    documents_required: Optional[List[str]] = None
    application_id: Optional[str] = None
    status: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        """Return the state as a plain, JSON-serializable dict."""
        return asdict(self)


# Human-readable "start" / "done" narration for each tool, used to render
# visible agent reasoning in the UI (à la ChatGPT Operator / Manus-style
# agent logs). Falls back to a generic message for unknown tools.
_TOOL_NARRATION: Dict[str, Dict[str, str]] = {
    "search_government_documents": {
        "start": "🔍 Searching government documents for \"{query}\"...",
        "done": "✓ Relevant passages found",
    },
    "check_eligibility": {
        "start": "📋 Checking eligibility for {scheme_name}...",
        "done": "✓ Eligibility checked",
    },
    "fill_application": {
        "start": "📝 Filling out application form...",
        "done": "✓ Application form ready",
    },
    "submit_application": {
        "start": "📨 Submitting application...",
        "done": "✓ Application submitted",
    },
    "track_application": {
        "start": "🔎 Tracking application {application_id}...",
        "done": "✓ Status retrieved",
    },
    "save_user_profile": {
        "start": "👤 Saving your profile...",
        "done": "✓ Profile saved",
    },
    "list_my_applications": {
        "start": "📄 Looking up your applications...",
        "done": "✓ Applications retrieved",
    },
    "list_pending_tasks": {
        "start": "📌 Checking your pending tasks...",
        "done": "✓ Tasks retrieved",
    },
    "complete_task": {
        "start": "✔️ Marking \"{task_title}\" as done...",
        "done": "✓ Task updated",
    },
    "check_account_balance": {
        "start": "💳 Checking your account balance...",
        "done": "✓ Balance retrieved",
    },
    "transaction_summary": {
        "start": "🧾 Reviewing your recent transactions...",
        "done": "✓ Transaction summary ready",
    },
    "financial_advice": {
        "start": "🔍 Searching financial documents for \"{query}\"...",
        "done": "✓ Relevant passages found",
    },
    "recommend_loan": {
        "start": "💡 Finding the right loan for your needs...",
        "done": "✓ Recommendation ready",
    },
    "loan_eligibility": {
        "start": "📊 Estimating loan eligibility for {loan_type}...",
        "done": "✓ Eligibility estimated",
    },
    "calculate_emi": {
        "start": "🧮 Calculating your monthly EMI...",
        "done": "✓ EMI calculated",
    },
    "submit_loan_application": {
        "start": "📨 Submitting your {loan_type} application...",
        "done": "✓ Loan application submitted",
    },
    "track_loan": {
        "start": "🔎 Tracking your loan application...",
        "done": "✓ Loan status retrieved",
    },
}


_NARRATION_ARG_MAX_LEN: int = 60


def _format_narration(template: str, tool_args: Dict[str, Any]) -> str:
    """Fill a narration template with available tool args, tolerating gaps."""
    display_args = {
        key: (value[: _NARRATION_ARG_MAX_LEN - 3] + "..." if isinstance(value, str) and len(value) > _NARRATION_ARG_MAX_LEN else value)
        for key, value in tool_args.items()
    }
    try:
        return template.format(**display_args)
    except (KeyError, IndexError):
        # Missing arg for the placeholder - fall back to the raw template
        # with the placeholder stripped, rather than crashing the demo.
        return template.split("{")[0].strip() + "..."


class GovernmentAgent:
    """
    An autonomous agent that answers government-scheme questions and can
    carry out multi-step actions (checking eligibility, filling and
    submitting applications, tracking status) by calling tools.
    """

    def __init__(self) -> None:
        # Ensure the local SQLite schema exists before anything else touches it.
        init_db()

        self._llm = get_llm()
        self._tools = ALL_TOOLS + ALL_FINANCIAL_TOOLS
        self._tools_by_name = {tool.name: tool for tool in self._tools}
        self._llm_with_tools = self._llm.bind_tools(self._tools)

        self._state_manager = AgentStateManager()
        opening_snapshot = self._state_manager.load_snapshot()

        # Running conversation history, seeded with the static system
        # prompt plus a dynamic context message describing what's already
        # known about this user (profile, active applications, pending
        # tasks, unread notifications) as of the start of this session.
        # This is what lets the LLM avoid re-asking for profile details it
        # already has, and proactively mention outstanding work.
        self._conversation: List[BaseMessage] = [
            SystemMessage(content=SYSTEM_PROMPT),
            SystemMessage(content=self._build_context_message(opening_snapshot)),
        ]

        # Populated during each `reply()` / `reply_stream()` call with a
        # human-readable log of agent actions, for UI display.
        self.last_tool_log: List[str] = []

        # Populated whenever `search_government_documents` is called, with
        # the raw retrieved chunks (source, score, content) for UI display
        # in the "Retrieved Context" panel.
        self.last_retrieved_context: List[Dict[str, Any]] = []

        # Populated whenever a tool touches an application's form or status
        # (fill_application, submit_application, track_application,
        # complete_task), so the UI can render an actual visual form / status
        # tracker for that turn instead of only a text confirmation. Each
        # entry is {"kind": "draft_form" | "submitted_form" | "tracker",
        # "data": {...}}.
        self.last_form_events: List[Dict[str, Any]] = []

        # Structured, explicit state tracking what the agent knows so far
        # about the applicant and their application (this session only -
        # durable state lives in the SQLite database, see database/).
        self.state = ApplicationState()

        # The proactive opening message, ready for the UI to display
        # immediately when a chat session starts, before any user input.
        self.opening_message: str = self._state_manager.build_opening_message(opening_snapshot)

    @staticmethod
    def _build_context_message(snapshot: AgentSnapshot) -> str:
        """
        Build a compact system-level context message describing the
        current user's known state, so the LLM doesn't have to call a
        tool just to find out whether a profile already exists.
        """
        if snapshot.needs_onboarding:
            return (
                "CONTEXT: No user profile exists yet for this session. Before "
                "handling anything else, warmly collect their name, village, "
                "district, and phone number (only last 4 Aadhaar digits, "
                "never the full number), then call save_user_profile."
            )

        user = snapshot.user
        lines = [
            f"CONTEXT: A profile already exists - name: {user['name']}, "
            f"village: {user.get('village') or 'unknown'}, "
            f"district: {user.get('district') or 'unknown'}. Do NOT ask for "
            f"this again."
        ]
        if snapshot.active_applications:
            apps_summary = "; ".join(
                f"{a['scheme_name']} ({a['application_id']}): {a['status']}"
                for a in snapshot.active_applications
            )
            lines.append(f"Active applications: {apps_summary}.")
        if snapshot.pending_tasks:
            tasks_summary = "; ".join(t["title"] for t in snapshot.pending_tasks)
            lines.append(f"Pending tasks: {tasks_summary}.")
        if snapshot.unread_notifications:
            lines.append(f"{len(snapshot.unread_notifications)} unread notification(s).")
        if snapshot.active_loans:
            loans_summary = "; ".join(
                f"{l['loan_type']} ({l['loan_id']}): {l['status']}" for l in snapshot.active_loans
            )
            lines.append(f"Active loan applications: {loans_summary}.")
        if snapshot.opportunities:
            lines.append(
                "PROACTIVE OPPORTUNITY (mention this naturally when relevant, without "
                "waiting to be asked): " + " ".join(snapshot.opportunities)
            )
        return " ".join(lines)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def reply(self, user_input: str) -> str:
        """
        Process a single user message and return the agent's final answer.

        This is a convenience wrapper around `reply_stream()` for callers
        that don't need live progress updates (e.g. tests, non-UI use).

        Args:
            user_input: The latest message typed by the user.

        Returns:
            The agent's final, tool-grounded natural-language response.
        """
        final_answer = ""
        for event in self.reply_stream(user_input):
            if event["type"] == "final":
                final_answer = event["text"]
        return final_answer

    def reply_stream(self, user_input: str) -> Iterator[Dict[str, str]]:
        """
        Process a single user message, yielding step-by-step progress
        events as the agent reasons and calls tools, and finally yielding
        the completed answer.

        Each yielded event is a dict:
            {"type": "step",  "text": "🔍 Looking up PM-Kisan..."}
            {"type": "final", "text": "<final natural-language answer>"}

        Args:
            user_input: The latest message typed by the user.

        Yields:
            Progress and final-answer events, in order.
        """
        self.last_tool_log = []
        self.last_retrieved_context = []
        self.last_form_events = []
        yield self._log_step("🧠 Understanding request...")

        self._conversation.append(HumanMessage(content=user_input))

        for _ in range(MAX_TOOL_ITERATIONS):
            ai_message: AIMessage = self._llm_with_tools.invoke(self._conversation)
            self._conversation.append(ai_message)

            tool_calls = getattr(ai_message, "tool_calls", None)
            if not tool_calls:
                yield self._log_step("✅ Done")
                final_text = ai_message.content or ""
                yield {"type": "final", "text": final_text}
                return

            for tool_call in tool_calls:
                for event in self._execute_tool_call(tool_call):
                    yield event

        # Safety net: if the model keeps requesting tools past the
        # iteration limit, stop gracefully instead of looping forever.
        yield self._log_step("⚠️ Reached step limit")
        fallback_text = (
            "I wasn't able to fully complete this request within the "
            "expected number of steps. Could you please rephrase or "
            "provide any missing details?"
        )
        yield {"type": "final", "text": fallback_text}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _log_step(self, text: str) -> Dict[str, str]:
        """Record a step in `last_tool_log` and return it as a stream event."""
        self.last_tool_log.append(text)
        return {"type": "step", "text": text}

    def _execute_tool_call(self, tool_call: dict) -> Iterator[Dict[str, str]]:
        """
        Execute a single tool call requested by the LLM, append the result
        to the conversation as a ToolMessage, update `self.state`, and
        yield "start" / "done" narration events for the UI.

        Args:
            tool_call: A tool call dict as produced by LangChain, containing
                at least "name", "args", and "id".

        Yields:
            Step events narrating the start and completion of the tool call.
        """
        tool_name: str = tool_call["name"]
        tool_args: Dict[str, Any] = tool_call.get("args", {})
        tool_call_id: str = tool_call["id"]

        narration = _TOOL_NARRATION.get(
            tool_name,
            {"start": f"⚙️ Running {tool_name}...", "done": f"✓ {tool_name} complete"},
        )
        yield self._log_step(_format_narration(narration["start"], tool_args))

        tool = self._tools_by_name.get(tool_name)
        if tool is None:
            result_str = json.dumps({"error": f"Unknown tool '{tool_name}'"})
            yield self._log_step(f"✗ {tool_name} failed (unknown tool)")
        else:
            try:
                result_str = str(tool.invoke(tool_args))
                self._update_state(tool_name, tool_args, result_str)
                yield self._log_step(_format_narration(narration["done"], tool_args))
            except Exception as exc:  # noqa: BLE001 - surfaced to the LLM, not swallowed
                result_str = json.dumps({"error": str(exc)})
                yield self._log_step(f"✗ {tool_name} failed")

        self._conversation.append(ToolMessage(content=result_str, tool_call_id=tool_call_id))

    def _update_state(self, tool_name: str, tool_args: Dict[str, Any], result_str: str) -> None:
        """
        Update the agent's structured `ApplicationState` from a tool's
        arguments and JSON result. Silently skips fields it can't parse so
        a malformed result never breaks the conversation.

        Args:
            tool_name: Name of the tool that was just executed.
            tool_args: The arguments the tool was called with.
            result_str: The tool's raw (string) return value.
        """
        try:
            result: Dict[str, Any] = json.loads(result_str)
        except (json.JSONDecodeError, TypeError):
            result = {}

        # Scheme name is relevant to every tool call - keep it up to date
        # from whichever source is available.
        scheme = result.get("scheme_name") or tool_args.get("scheme_name")
        if scheme:
            self.state.scheme = scheme

        if tool_name == "search_government_documents":
            self.last_retrieved_context = result.get("results", [])

        elif tool_name == "check_eligibility":
            self.state.eligible = result.get("eligible", self.state.eligible)
            self.state.documents_required = result.get("documents_required", self.state.documents_required)
            if tool_args.get("land_size_acres") is not None:
                self.state.land_area = tool_args["land_size_acres"]
            if tool_args.get("annual_income") is not None:
                self.state.annual_income = tool_args["annual_income"]

        elif tool_name == "fill_application":
            self.state.user_name = tool_args.get("applicant_name", self.state.user_name)
            self.state.aadhaar = tool_args.get("aadhaar_number", self.state.aadhaar)
            if tool_args.get("land_size_acres") is not None:
                self.state.land_area = tool_args["land_size_acres"]
            self.last_form_events.append({"kind": "draft_form", "data": result})

        elif tool_name == "submit_application":
            self.state.user_name = tool_args.get("applicant_name", self.state.user_name)
            self.state.application_id = result.get("application_id", self.state.application_id)
            self.state.status = result.get("status", self.state.status)
            if result.get("missing_documents"):
                self.state.documents_required = result["missing_documents"]
            self.last_form_events.append({"kind": "submitted_form", "data": result})

        elif tool_name == "track_application":
            self.state.application_id = result.get("application_id", self.state.application_id)
            self.state.status = result.get("status", self.state.status)
            if "error" not in result:
                self.last_form_events.append({"kind": "tracker", "data": result})

        elif tool_name == "save_user_profile":
            self.state.user_name = result.get("name", self.state.user_name)

        elif tool_name == "complete_task":
            # Completing the last missing-document task can advance an
            # application's status automatically (see tools/government_tools.py)
            # - keep the lightweight session state in sync when that happens,
            # and show the updated tracker.
            status_update = result.get("application_status_update")
            if status_update:
                self.state.status = status_update.get("status", self.state.status)
                self.state.application_id = status_update.get("application_id", self.state.application_id)
                self.last_form_events.append({"kind": "tracker", "data": status_update})

        elif tool_name == "submit_loan_application":
            if "error" not in result:
                self.last_form_events.append({"kind": "loan_submitted", "data": result})

        elif tool_name == "track_loan":
            if "error" in result:
                pass
            elif "loans" in result:
                for loan in result["loans"]:
                    self.last_form_events.append({"kind": "loan_tracker", "data": loan})
            else:
                self.last_form_events.append({"kind": "loan_tracker", "data": result})

"""
state/agent_state.py

The Agent State Manager: the piece that turns this from a reactive
chatbot into a proactive agent. On every app load, it:

    1. Loads the local user's profile (or detects that none exists yet).
    2. Loads active applications, pending tasks, and unread notifications.
    3. Decides whether the assistant should proactively greet the user with
       a summary of outstanding work, rather than silently waiting for
       input.

This is intentionally rule-based (no LLM call): the opening message needs
to be fast, deterministic, and available the instant the page loads -
before any conversation has happened for the LLM to reason over.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from database import crud
from state import opportunity_engine


@dataclass
class AgentSnapshot:
    """Everything the Agent State Manager knows at a single point in time."""

    user: Optional[Dict[str, Any]] = None
    active_applications: List[Dict[str, Any]] = field(default_factory=list)
    pending_tasks: List[Dict[str, Any]] = field(default_factory=list)
    unread_notifications: List[Dict[str, Any]] = field(default_factory=list)
    active_loans: List[Dict[str, Any]] = field(default_factory=list)
    opportunities: List[str] = field(default_factory=list)

    @property
    def needs_onboarding(self) -> bool:
        return self.user is None

    @property
    def has_pending_work(self) -> bool:
        return bool(self.pending_tasks or self.unread_notifications)


class AgentStateManager:
    """
    Loads a fresh `AgentSnapshot` from the database and builds a proactive
    opening message from it. Stateless between calls by design - each
    method reads straight from the database, so the dashboard and the
    opening message are always current, including immediately after a
    tool call changes the data.
    """

    def load_snapshot(self) -> AgentSnapshot:
        """Load the current user profile, active applications, pending tasks,
        unread notifications, active loans, and cross-domain opportunities
        from the database in one shot."""
        user = crud.get_current_user()
        if user is None:
            return AgentSnapshot()

        return AgentSnapshot(
            user=user,
            active_applications=crud.list_applications_for_user(user["id"], active_only=True),
            pending_tasks=crud.list_tasks_for_user(user["id"], pending_only=True),
            unread_notifications=crud.list_notifications_for_user(user["id"], unread_only=True),
            active_loans=crud.list_loans_for_user(user["id"], active_only=True),
            opportunities=opportunity_engine.detect_opportunities(user["id"]),
        )

    def build_opening_message(self, snapshot: Optional[AgentSnapshot] = None) -> str:
        """
        Build the message the assistant should proactively open with,
        based on the current snapshot. Called once when a chat session
        starts (see app.py).

        Returns:
            A friendly greeting - either a simple welcome (new user /
            no pending work) or a proactive summary of outstanding tasks
            and notifications for a returning user.
        """
        snapshot = snapshot or self.load_snapshot()

        if snapshot.needs_onboarding:
            return (
                "👋 Welcome! I'm your Rural Assistant - I can help with both "
                "government schemes and financial services like loans. I don't "
                "have a profile for you yet, so before we get started, could you "
                "tell me your **name**, **village**, **district**, and **phone "
                "number**? (Aadhaar is optional - just the last 4 digits, for "
                "demo purposes.)"
            )

        name = snapshot.user["name"]

        if not snapshot.has_pending_work:
            greeting = f"👋 Welcome back, {name}! How can I help you today?"
            if snapshot.opportunities:
                greeting += f"\n\nBy the way - {snapshot.opportunities[0]}"
            return greeting

        # Proactive summary: lead with the single most urgent thing first
        # (an application blocked on a specific missing document), then
        # roll up anything else pending.
        lines = [f"👋 Welcome back, {name}."]

        blocked_apps = [
            a for a in snapshot.active_applications if a["status"] == "Additional Documents Required"
        ]
        if blocked_apps:
            app = blocked_apps[0]
            missing = ", ".join(app["missing_documents"]) or "some documents"
            lines.append(
                f"\n\nYour **{app['scheme_name']}** application ({app['application_id']}) is "
                f"currently on hold because you haven't uploaded: **{missing}**."
            )
        elif snapshot.active_applications:
            app = snapshot.active_applications[0]
            lines.append(
                f"\n\nYour **{app['scheme_name']}** application ({app['application_id']}) "
                f"is currently **{app['status']}**."
            )

        if snapshot.pending_tasks:
            task_count = len(snapshot.pending_tasks)
            top_tasks = ", ".join(t["title"] for t in snapshot.pending_tasks[:3])
            plural = "task" if task_count == 1 else "tasks"
            lines.append(f"\n\nYou have {task_count} pending {plural}: {top_tasks}.")

        other_notifications = [
            n for n in snapshot.unread_notifications
            if not blocked_apps or n["message"] not in (blocked_apps[0].get("remarks") or "")
        ]
        if other_notifications:
            lines.append(f"\n\nYou also have {len(other_notifications)} unread notification(s).")

        if snapshot.opportunities:
            lines.append(f"\n\nAlso - {snapshot.opportunities[0]}")

        lines.append("\n\nWould you like to continue with any of this, or ask me something else?")
        return "".join(lines)

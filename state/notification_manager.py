"""
state/notification_manager.py

Small wrapper around database.crud's notification functions that composes
consistent, human-readable notification messages for common events
(submission, status changes, document reminders), so the exact wording
lives in one place rather than being duplicated across tools.
"""

from __future__ import annotations

from typing import List

from database import crud


def notify_application_submitted(user_id: int, scheme_name: str, application_id: str) -> dict:
    message = f"Your application for {scheme_name} ({application_id}) has been submitted successfully."
    return crud.create_notification(user_id, message)


def notify_documents_required(user_id: int, scheme_name: str, application_id: str, missing_documents: List[str]) -> dict:
    docs = ", ".join(missing_documents)
    message = (
        f"Your {scheme_name} application ({application_id}) needs additional documents "
        f"before it can proceed: {docs}."
    )
    return crud.create_notification(user_id, message)


def notify_status_change(user_id: int, scheme_name: str, application_id: str, old_status: str, new_status: str) -> dict:
    message = f"Your {scheme_name} application ({application_id}) status changed from {old_status} to {new_status}."
    return crud.create_notification(user_id, message)


def notify_task_completed(user_id: int, task_title: str) -> dict:
    message = f"Task completed: {task_title}."
    return crud.create_notification(user_id, message)


def notify_loan_submitted(user_id: int, loan_type: str, loan_id: str) -> dict:
    message = f"Your {loan_type} application ({loan_id}) has been submitted successfully."
    return crud.create_notification(user_id, message)


def notify_loan_status_change(user_id: int, loan_type: str, loan_id: str, old_status: str, new_status: str) -> dict:
    message = f"Your {loan_type} application ({loan_id}) status changed from {old_status} to {new_status}."
    return crud.create_notification(user_id, message)


def notify_opportunity(user_id: int, message: str) -> dict:
    """A proactive, cross-domain suggestion (Feature 5) - e.g. noticing an
    approved government scheme suggests eligibility for a related loan."""
    return crud.create_notification(user_id, message)

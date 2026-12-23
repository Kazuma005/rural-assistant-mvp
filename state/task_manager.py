"""
state/task_manager.py

Automatic task generation: turns "an application is missing something"
into concrete, persisted follow-up tasks for the user, e.g.

    Application submitted, missing Aadhaar
            │
            ▼
    Task: "Upload Aadhaar card"  (priority: High)

This is deliberately simple rule-based logic (not LLM-driven) so task
creation is fast, deterministic, and free of hallucination risk.
"""

from __future__ import annotations

from typing import Iterable, List

from database import crud
from database.models import TASK_PRIORITY_HIGH

# Documents considered especially urgent to chase up, because most schemes
# cannot be verified at all without them.
_HIGH_PRIORITY_DOCUMENTS = {"aadhaar card", "aadhaar", "income certificate"}


def _priority_for_document(document_name: str) -> str:
    return TASK_PRIORITY_HIGH if document_name.strip().lower() in _HIGH_PRIORITY_DOCUMENTS else "Medium"


def generate_tasks_for_missing_documents(
    user_id: int,
    application_id: str,
    scheme_name: str,
    missing_documents: Iterable[str],
) -> List[dict]:
    """
    Create one pending task per missing document for an application.

    Args:
        user_id: The local user's ID.
        application_id: The application these documents are missing from.
        scheme_name: Display name of the scheme, used in task descriptions.
        missing_documents: Document names still required.

    Returns:
        The list of created tasks (as plain dicts).
    """
    created = []
    for document_name in missing_documents:
        task = crud.create_task(
            user_id=user_id,
            application_id=application_id,
            title=f"Upload {document_name}",
            description=(
                f"Your {scheme_name} application is on hold until you provide "
                f"your {document_name}."
            ),
            priority=_priority_for_document(document_name),
        )
        created.append(task)
    return created

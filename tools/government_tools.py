"""
tools/government_tools.py

Tools the Government Agent can call, split into two families:

* `search_government_documents` - Retrieval-Augmented Generation over the
  scheme documents in docs/ (Milestone 2, unchanged).
* Application-workflow tools - `save_user_profile`, `check_eligibility`,
  `fill_application`, `submit_application`, `track_application`,
  `list_my_applications`, `list_pending_tasks`, `complete_task` - which as
  of Milestone 3 read from and write to a persistent local SQLite database
  (see database/) instead of returning stateless dummy data. This is what
  gives the assistant real memory of a user's profile and application
  history across app restarts, and lets it generate real follow-up tasks
  and notifications.

Every tool is decorated with LangChain's `@tool` decorator and returns a
JSON-encoded string of a structured dict, which the agent's system prompt
instructs the LLM to summarize in natural language rather than show
verbatim.
"""

from __future__ import annotations

import json
from typing import List, Optional

from langchain_core.tools import tool

from database import crud
from database.models import STATUS_ADDITIONAL_DOCS_REQUIRED, STATUS_SUBMITTED
from state import notification_manager, task_manager

# ---------------------------------------------------------------------------
# Minimal scheme registry used ONLY by the application-workflow tools below
# (eligibility rules, the document checklist used to compute what's
# "missing" at submission time). Informational content about what a scheme
# is, who qualifies, and how the process works comes from the RAG pipeline
# over docs/ via `search_government_documents`, NOT from this dictionary.
# ---------------------------------------------------------------------------
_SCHEME_INFO: dict[str, dict[str, object]] = {
    "pm kisan": {
        "scheme_name": "Pradhan Mantri Kisan Samman Nidhi (PM-KISAN)",
        "documents_required": [
            "Aadhaar card",
            "Land ownership records (khatauni/khasra)",
            "Bank passbook",
            "Passport-size photograph",
        ],
    },
    "ayushman bharat": {
        "scheme_name": "Ayushman Bharat - Pradhan Mantri Jan Arogya Yojana (PM-JAY)",
        "documents_required": [
            "Aadhaar card",
            "Ration card",
            "Income certificate",
            "Family ID",
        ],
    },
    "pm awas": {
        "scheme_name": "Pradhan Mantri Awas Yojana (PMAY)",
        "documents_required": [
            "Aadhaar card",
            "Income certificate",
            "Self-declaration of not owning a pucca house",
            "Bank account details",
        ],
    },
}

_DEFAULT_SCHEME_KEY = "pm kisan"


def _lookup_scheme(scheme_name: str) -> dict[str, object]:
    """Return the mock knowledge-base entry for a scheme, defaulting to PM-KISAN."""
    key = scheme_name.strip().lower()
    return _SCHEME_INFO.get(key, _SCHEME_INFO[_DEFAULT_SCHEME_KEY])


def _to_json(payload: dict) -> str:
    """Serialize a tool's structured result to a compact JSON string."""
    return json.dumps(payload, ensure_ascii=False)


def _require_current_user() -> Optional[dict]:
    """Return the local user profile dict, or None if onboarding hasn't happened yet."""
    return crud.get_current_user()


# ---------------------------------------------------------------------------
# Retrieval (Milestone 2, unchanged)
# ---------------------------------------------------------------------------
@tool
def search_government_documents(query: str) -> str:
    """
    Search official government scheme documents for information relevant
    to the user's question, using Retrieval-Augmented Generation (RAG).

    Use this tool for ANY informational question about a scheme - what it
    is, who is eligible, what benefits it provides, what documents are
    needed, how to apply, or any other detail a citizen might ask about a
    scheme (e.g. "What is PM Kisan?", "Who is eligible for Ayushman
    Bharat?", "What documents are required for PMAY?", "Explain the PM
    Awas Yojana application process."). Do NOT use this tool to check a
    specific individual's eligibility or to take any application action.

    Args:
        query: The user's informational question, in natural language.
            Include the scheme name if the user mentioned one.

    Returns:
        A JSON string with key "results": a list of retrieved passages,
        each with "source", "score", and "content". Synthesize an answer
        for the user from this retrieved content - do not show raw JSON.
    """
    from rag.retriever import search_documents

    results = search_documents(query)
    return _to_json({"results": results})


# ---------------------------------------------------------------------------
# User profile (Milestone 3)
# ---------------------------------------------------------------------------
@tool
def save_user_profile(
    name: str,
    village: Optional[str] = None,
    district: Optional[str] = None,
    phone: Optional[str] = None,
    aadhaar_last4: Optional[str] = None,
) -> str:
    """
    Create or update the citizen's permanent local profile.

    Call this the FIRST time you meet a user with no saved profile (check
    the conversation context - you'll be told if no profile exists yet),
    after asking them for their name, village, district, and phone number
    conversationally. Only ask for the last 4 digits of their Aadhaar
    number (for demo purposes) - never ask for the full number. Once
    saved, the profile persists across app restarts, so never ask for
    this information again in a later session.

    Args:
        name: The citizen's full name.
        village: The citizen's village.
        district: The citizen's district.
        phone: The citizen's phone number.
        aadhaar_last4: The last 4 digits only of the citizen's Aadhaar number.

    Returns:
        A JSON string with the saved profile fields. Confirm the save to
        the user in plain language.
    """
    profile = crud.save_user_profile(
        name=name, village=village, district=district, phone=phone, aadhaar_last4=aadhaar_last4
    )
    return _to_json(profile)


# ---------------------------------------------------------------------------
# Application workflow (Milestone 3: now persisted to SQLite)
# ---------------------------------------------------------------------------
@tool
def check_eligibility(
    scheme_name: str,
    land_size_acres: Optional[float] = None,
    annual_income: Optional[float] = None,
) -> str:
    """
    Check whether an applicant is likely eligible for a scheme.

    Use this tool after the scheme has been identified and before filling
    out an application, whenever the user asks about eligibility or wants
    to apply.

    Args:
        scheme_name: The name of the government scheme, e.g. "PM Kisan".
        land_size_acres: The applicant's total landholding in acres, if known.
        annual_income: The applicant's approximate annual income in INR, if known.

    Returns:
        A JSON string with keys: scheme_name, eligible (bool), reason (str),
        documents_required (list of strings). Summarize this for the user in
        plain language rather than showing raw JSON.
    """
    info = _lookup_scheme(scheme_name)

    is_eligible = True
    reasons = []

    if land_size_acres is not None and land_size_acres > 5:
        is_eligible = False
        reasons.append(f"landholding of {land_size_acres} acres exceeds the small/marginal farmer threshold")

    if annual_income is not None and annual_income > 800000:
        is_eligible = False
        reasons.append(f"annual income of Rs. {annual_income:,.0f} exceeds the eligibility limit")

    if not reasons:
        reasons.append("provided details fall within the scheme's eligibility criteria")

    return _to_json(
        {
            "scheme_name": info["scheme_name"],
            "eligible": is_eligible,
            "reason": "; ".join(reasons),
            "documents_required": info["documents_required"],
        }
    )


@tool
def fill_application(
    scheme_name: str,
    applicant_name: str,
    aadhaar_number: Optional[str] = None,
    land_size_acres: Optional[float] = None,
    applicant_details: str = "",
) -> str:
    """
    Fill out (draft) an application form for a scheme with the applicant's details.

    Use this tool after eligibility has been confirmed and before submitting
    the application. This does NOT save anything permanently yet - it only
    prepares the draft that `submit_application` will then persist.

    Args:
        scheme_name: The name of the government scheme, e.g. "PM Kisan".
        applicant_name: Full name of the applicant.
        aadhaar_number: The applicant's Aadhaar number, if provided.
        land_size_acres: The applicant's landholding in acres, if provided.
        applicant_details: Any other details supplied by the applicant.

    Returns:
        A JSON string with keys: scheme_name, applicant_name, aadhaar_number,
        land_size_acres, additional_details, form_status. Summarize this for
        the user in plain language rather than showing raw JSON.
    """
    info = _lookup_scheme(scheme_name)
    return _to_json(
        {
            "scheme_name": info["scheme_name"],
            "applicant_name": applicant_name,
            "aadhaar_number": aadhaar_number,
            "land_size_acres": land_size_acres,
            "additional_details": applicant_details.strip() or None,
            "form_status": "READY_FOR_SUBMISSION",
        }
    )


@tool
def submit_application(
    scheme_name: str,
    applicant_name: str,
    documents_provided: Optional[List[str]] = None,
) -> str:
    """
    Submit a previously filled application for a scheme, permanently.

    Use this tool only after `fill_application` has been called for the
    same applicant and scheme. If the user has no saved profile yet, this
    creates one automatically using `applicant_name` (though it's better to
    call `save_user_profile` first if you already have their village,
    district, and phone number).

    If the documents the user says they already have (`documents_provided`)
    don't cover everything the scheme requires, the application is created
    with status "Additional Documents Required" instead of "Submitted", and
    a follow-up task is automatically generated for each missing document -
    tell the user about these tasks so they know what to do next.

    Args:
        scheme_name: The name of the government scheme, e.g. "PM Kisan".
        applicant_name: Full name of the applicant.
        documents_provided: Documents the applicant says they already have
            ready, if mentioned. Omit if not discussed.

    Returns:
        A JSON string with keys: scheme_name, applicant_name,
        application_id, status, submitted_at, missing_documents (list).
        Summarize this for the user in plain language rather than showing
        raw JSON.
    """
    info = _lookup_scheme(scheme_name)
    required_documents = list(info["documents_required"])

    user = _require_current_user()
    if user is None:
        # No profile yet - create a minimal one so the application has
        # somewhere to attach. `save_user_profile` should still be called
        # properly by the agent when full details are known.
        user = crud.save_user_profile(name=applicant_name)

    provided = {d.strip().lower() for d in (documents_provided or [])}
    missing_documents = [d for d in required_documents if d.strip().lower() not in provided]

    status = STATUS_ADDITIONAL_DOCS_REQUIRED if missing_documents else STATUS_SUBMITTED

    application = crud.create_application(
        user_id=user["id"],
        scheme_name=info["scheme_name"],
        status=status,
        missing_documents=missing_documents,
    )

    if missing_documents:
        task_manager.generate_tasks_for_missing_documents(
            user_id=user["id"],
            application_id=application["application_id"],
            scheme_name=info["scheme_name"],
            missing_documents=missing_documents,
        )
        notification_manager.notify_documents_required(
            user["id"], info["scheme_name"], application["application_id"], missing_documents
        )
    else:
        notification_manager.notify_application_submitted(
            user["id"], info["scheme_name"], application["application_id"]
        )

    return _to_json(application)


@tool
def track_application(application_id: str) -> str:
    """
    Look up the real, current status of a previously submitted application
    from the database.

    Use this tool when the user asks to check the status of an existing
    application and can provide (or has previously been given) an
    Application ID.

    Args:
        application_id: The Application ID to look up, e.g. "APP-12345678".

    Returns:
        A JSON string with the application's current fields (scheme_name,
        status, submitted_at, last_updated, missing_documents, remarks), or
        {"error": "..."} if no application with that ID exists. Summarize
        this for the user in plain language rather than showing raw JSON.
    """
    application = crud.get_application(application_id)
    if application is None:
        return _to_json({"error": f"No application found with ID '{application_id}'."})
    return _to_json(application)


@tool
def list_my_applications() -> str:
    """
    List all of the current user's applications and their statuses.

    Use this when the user asks something like "what's the status of my
    applications?" or "what have I applied for?" without giving a specific
    Application ID.

    Returns:
        A JSON string with key "applications": a list of the user's
        applications (scheme_name, application_id, status, last_updated,
        missing_documents), or {"error": "..."} if no profile/applications
        exist yet. Summarize this for the user in plain language.
    """
    user = _require_current_user()
    if user is None:
        return _to_json({"error": "No user profile found yet."})
    applications = crud.list_applications_for_user(user["id"])
    return _to_json({"applications": applications})


@tool
def list_pending_tasks() -> str:
    """
    List the current user's pending (not yet completed) follow-up tasks,
    e.g. documents they still need to upload.

    Use this when the user asks "what do I need to do?" or similar, or
    proactively when summarizing outstanding work.

    Returns:
        A JSON string with key "tasks": a list of pending tasks (title,
        description, priority, application_id). Summarize this for the
        user in plain language.
    """
    user = _require_current_user()
    if user is None:
        return _to_json({"tasks": []})
    tasks = crud.list_tasks_for_user(user["id"], pending_only=True)
    return _to_json({"tasks": tasks})


@tool
def complete_task(task_title: str) -> str:
    """
    Mark one of the user's pending tasks as complete, e.g. after they say
    "I've uploaded my Aadhaar card" or "I submitted the income certificate".

    If completing this task resolves all of an application's missing
    documents, the application automatically moves from "Additional
    Documents Required" to "Verification Pending".

    Args:
        task_title: The task to complete, in the user's own words (e.g.
            "Aadhaar", "upload income certificate") - a partial,
            case-insensitive match against the task's title is used to
            find it.

    Returns:
        A JSON string with the completed task's details, or
        {"error": "..."} if no matching pending task was found. Summarize
        this for the user in plain language rather than showing raw JSON.
    """
    user = _require_current_user()
    if user is None:
        return _to_json({"error": "No user profile found yet."})

    task = crud.complete_task(title=task_title, user_id=user["id"])
    if task is None:
        return _to_json({"error": f"No pending task matching '{task_title}' was found."})

    notification_manager.notify_task_completed(user["id"], task["title"])

    # If this task was tied to an application, check whether all of that
    # application's missing documents are now resolved, and if so, advance
    # its status automatically.
    if task["application_id"]:
        application = crud.get_application(task["application_id"])
        if application and application["status"] == STATUS_ADDITIONAL_DOCS_REQUIRED:
            remaining_tasks = [
                t
                for t in crud.list_tasks_for_user(user["id"], pending_only=True)
                if t["application_id"] == task["application_id"]
            ]
            if not remaining_tasks:
                updated = crud.update_application_status(
                    task["application_id"],
                    status="Verification Pending",
                    missing_documents=[],
                )
                notification_manager.notify_status_change(
                    user["id"],
                    application["scheme_name"],
                    task["application_id"],
                    old_status=STATUS_ADDITIONAL_DOCS_REQUIRED,
                    new_status="Verification Pending",
                )
                task["application_status_update"] = updated

    return _to_json(task)


# Convenience list used by the agent to bind all tools at once.
ALL_TOOLS = [
    search_government_documents,
    save_user_profile,
    check_eligibility,
    fill_application,
    submit_application,
    track_application,
    list_my_applications,
    list_pending_tasks,
    complete_task,
]

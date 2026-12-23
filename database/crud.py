"""
database/crud.py

Data-access helper functions on top of the SQLAlchemy models in
database/models.py. This is the only module that should issue raw
SQLAlchemy queries - tools, the agent, and the state/notification/task
managers all go through these functions instead of touching sessions
directly, keeping persistence concerns in one place.

This is a single-user local demo: there is at most one `User` row, and
`get_current_user()` simply returns it (or None before onboarding).
"""

from __future__ import annotations

import random
import string
from datetime import datetime
from typing import List, Optional

from database.db import get_session
from database.models import (
    ACTIVE_APPLICATION_STATUSES,
    ACTIVE_LOAN_STATUSES,
    Application,
    LOAN_STATUS_SUBMITTED,
    LoanApplication,
    Notification,
    STATUS_SUBMITTED,
    TASK_PRIORITY_MEDIUM,
    TASK_STATUS_DONE,
    TASK_STATUS_PENDING,
    Task,
    User,
)

# ---------------------------------------------------------------------------
# Users
# ---------------------------------------------------------------------------
def get_current_user() -> Optional[dict]:
    """
    Return the single local user profile as a plain dict, or None if no
    profile has been created yet (i.e. onboarding hasn't happened).
    """
    with get_session() as session:
        user = session.query(User).order_by(User.id).first()
        return _user_to_dict(user) if user else None


def save_user_profile(
    name: str,
    village: Optional[str] = None,
    district: Optional[str] = None,
    phone: Optional[str] = None,
    aadhaar_last4: Optional[str] = None,
) -> dict:
    """
    Create the local user profile if it doesn't exist yet, or update it
    in place if it does (fields provided as None leave the existing value
    unchanged on update).

    Returns:
        The saved user profile as a plain dict.
    """
    with get_session() as session:
        user = session.query(User).order_by(User.id).first()
        if user is None:
            user = User(name=name, village=village, district=district, phone=phone, aadhaar_last4=aadhaar_last4)
            session.add(user)
        else:
            user.name = name or user.name
            user.village = village or user.village
            user.district = district or user.district
            user.phone = phone or user.phone
            user.aadhaar_last4 = aadhaar_last4 or user.aadhaar_last4
        session.flush()
        return _user_to_dict(user)


def _user_to_dict(user: User) -> dict:
    return {
        "id": user.id,
        "name": user.name,
        "phone": user.phone,
        "village": user.village,
        "district": user.district,
        "aadhaar_last4": user.aadhaar_last4,
        "created_at": user.created_at.strftime("%Y-%m-%d %H:%M:%S") if user.created_at else None,
    }


# ---------------------------------------------------------------------------
# Applications
# ---------------------------------------------------------------------------
def _generate_application_id() -> str:
    return "APP-" + "".join(random.choices(string.digits, k=8))


def create_application(
    user_id: int,
    scheme_name: str,
    status: str = STATUS_SUBMITTED,
    missing_documents: Optional[List[str]] = None,
    remarks: Optional[str] = None,
) -> dict:
    """Create and persist a new application, returning it as a plain dict."""
    with get_session() as session:
        application = Application(
            application_id=_generate_application_id(),
            user_id=user_id,
            scheme_name=scheme_name,
            status=status,
            remarks=remarks,
        )
        application.set_missing_documents_list(missing_documents or [])
        session.add(application)
        session.flush()
        return _application_to_dict(application)


def get_application(application_id: str) -> Optional[dict]:
    """Look up a single application by its ID."""
    with get_session() as session:
        application = session.get(Application, application_id)
        return _application_to_dict(application) if application else None


def update_application_status(
    application_id: str,
    status: str,
    missing_documents: Optional[List[str]] = None,
    remarks: Optional[str] = None,
) -> Optional[dict]:
    """
    Move an application to a new lifecycle status, optionally updating its
    missing-documents list and remarks. Returns the updated application, or
    None if no application with that ID exists.
    """
    with get_session() as session:
        application = session.get(Application, application_id)
        if application is None:
            return None
        application.status = status
        application.last_updated = datetime.utcnow()
        if missing_documents is not None:
            application.set_missing_documents_list(missing_documents)
        if remarks is not None:
            application.remarks = remarks
        session.flush()
        return _application_to_dict(application)


def list_applications_for_user(user_id: int, active_only: bool = False) -> List[dict]:
    """List all applications for a user, most recently updated first."""
    with get_session() as session:
        query = session.query(Application).filter(Application.user_id == user_id)
        if active_only:
            query = query.filter(Application.status.in_(ACTIVE_APPLICATION_STATUSES))
        applications = query.order_by(Application.last_updated.desc()).all()
        return [_application_to_dict(a) for a in applications]


def _application_to_dict(application: Application) -> dict:
    return {
        "application_id": application.application_id,
        "user_id": application.user_id,
        "scheme_name": application.scheme_name,
        "status": application.status,
        "submitted_at": application.submitted_at.strftime("%Y-%m-%d %H:%M:%S") if application.submitted_at else None,
        "last_updated": application.last_updated.strftime("%Y-%m-%d %H:%M:%S") if application.last_updated else None,
        "missing_documents": application.missing_documents_list(),
        "remarks": application.remarks,
    }


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------
def create_task(
    user_id: int,
    title: str,
    description: Optional[str] = None,
    application_id: Optional[str] = None,
    priority: str = TASK_PRIORITY_MEDIUM,
) -> dict:
    """Create and persist a new pending task."""
    with get_session() as session:
        task = Task(
            user_id=user_id,
            application_id=application_id,
            title=title,
            description=description,
            priority=priority,
            status=TASK_STATUS_PENDING,
        )
        session.add(task)
        session.flush()
        return _task_to_dict(task)


def list_tasks_for_user(user_id: int, pending_only: bool = True) -> List[dict]:
    """List a user's tasks, pending ones first (by priority) unless pending_only=False."""
    with get_session() as session:
        query = session.query(Task).filter(Task.user_id == user_id)
        if pending_only:
            query = query.filter(Task.status == TASK_STATUS_PENDING)
        tasks = query.order_by(Task.created_at.desc()).all()
        return [_task_to_dict(t) for t in tasks]


def complete_task(task_id: Optional[int] = None, title: Optional[str] = None, user_id: Optional[int] = None) -> Optional[dict]:
    """
    Mark a task as done, identified either by its numeric `task_id`, or by
    a case-insensitive (partial) match on `title` for a given `user_id` when
    the exact ID isn't known (e.g. the user just says "I uploaded my Aadhaar").

    Returns the updated task, or None if no matching task was found.
    """
    with get_session() as session:
        task = None
        if task_id is not None:
            task = session.get(Task, task_id)
        elif title is not None:
            query = session.query(Task).filter(Task.status == TASK_STATUS_PENDING)
            if user_id is not None:
                query = query.filter(Task.user_id == user_id)
            candidates = query.all()
            title_lower = title.strip().lower()
            for candidate in candidates:
                if title_lower in candidate.title.lower():
                    task = candidate
                    break
        if task is None:
            return None
        task.status = TASK_STATUS_DONE
        session.flush()
        return _task_to_dict(task)


def _task_to_dict(task: Task) -> dict:
    return {
        "task_id": task.task_id,
        "user_id": task.user_id,
        "application_id": task.application_id,
        "title": task.title,
        "description": task.description,
        "priority": task.priority,
        "status": task.status,
        "created_at": task.created_at.strftime("%Y-%m-%d %H:%M:%S") if task.created_at else None,
        "due_date": task.due_date.strftime("%Y-%m-%d %H:%M:%S") if task.due_date else None,
    }


# ---------------------------------------------------------------------------
# Notifications
# ---------------------------------------------------------------------------
def create_notification(user_id: int, message: str) -> dict:
    """Create and persist a new (unread) notification."""
    with get_session() as session:
        notification = Notification(user_id=user_id, message=message, is_read=False)
        session.add(notification)
        session.flush()
        return _notification_to_dict(notification)


def list_notifications_for_user(user_id: int, unread_only: bool = False, limit: int = 20) -> List[dict]:
    """List a user's notifications, most recent first."""
    with get_session() as session:
        query = session.query(Notification).filter(Notification.user_id == user_id)
        if unread_only:
            query = query.filter(Notification.is_read.is_(False))
        notifications = query.order_by(Notification.created_at.desc()).limit(limit).all()
        return [_notification_to_dict(n) for n in notifications]


def mark_notification_read(notification_id: int) -> None:
    with get_session() as session:
        notification = session.get(Notification, notification_id)
        if notification is not None:
            notification.is_read = True


def mark_all_notifications_read(user_id: int) -> None:
    with get_session() as session:
        session.query(Notification).filter(
            Notification.user_id == user_id, Notification.is_read.is_(False)
        ).update({"is_read": True})


def _notification_to_dict(notification: Notification) -> dict:
    return {
        "notification_id": notification.notification_id,
        "user_id": notification.user_id,
        "message": notification.message,
        "is_read": notification.is_read,
        "created_at": notification.created_at.strftime("%Y-%m-%d %H:%M:%S") if notification.created_at else None,
    }


# ---------------------------------------------------------------------------
# Loan applications (Milestone 4 - Financial Assistant)
# ---------------------------------------------------------------------------
def _generate_loan_id() -> str:
    return "LOAN-" + "".join(random.choices(string.digits, k=8))


def create_loan_application(
    user_id: int,
    loan_type: str,
    requested_amount: float,
    recommended_amount: Optional[float] = None,
    interest_rate: Optional[float] = None,
    status: str = LOAN_STATUS_SUBMITTED,
    remarks: Optional[str] = None,
) -> dict:
    """Create and persist a new loan application, returning it as a plain dict."""
    with get_session() as session:
        loan = LoanApplication(
            loan_id=_generate_loan_id(),
            user_id=user_id,
            loan_type=loan_type,
            requested_amount=requested_amount,
            recommended_amount=recommended_amount,
            interest_rate=interest_rate,
            status=status,
            remarks=remarks,
        )
        session.add(loan)
        session.flush()
        return _loan_to_dict(loan)


def get_loan_application(loan_id: str) -> Optional[dict]:
    """Look up a single loan application by its ID."""
    with get_session() as session:
        loan = session.get(LoanApplication, loan_id)
        return _loan_to_dict(loan) if loan else None


def update_loan_status(loan_id: str, status: str, remarks: Optional[str] = None) -> Optional[dict]:
    """Move a loan application to a new lifecycle status. Returns None if not found."""
    with get_session() as session:
        loan = session.get(LoanApplication, loan_id)
        if loan is None:
            return None
        loan.status = status
        loan.last_updated = datetime.utcnow()
        if remarks is not None:
            loan.remarks = remarks
        session.flush()
        return _loan_to_dict(loan)


def list_loans_for_user(user_id: int, active_only: bool = False) -> List[dict]:
    """List all loan applications for a user, most recently updated first."""
    with get_session() as session:
        query = session.query(LoanApplication).filter(LoanApplication.user_id == user_id)
        if active_only:
            query = query.filter(LoanApplication.status.in_(ACTIVE_LOAN_STATUSES))
        loans = query.order_by(LoanApplication.last_updated.desc()).all()
        return [_loan_to_dict(loan) for loan in loans]


def _loan_to_dict(loan: LoanApplication) -> dict:
    return {
        "loan_id": loan.loan_id,
        "user_id": loan.user_id,
        "loan_type": loan.loan_type,
        "requested_amount": loan.requested_amount,
        "recommended_amount": loan.recommended_amount,
        "interest_rate": loan.interest_rate,
        "status": loan.status,
        "created_at": loan.created_at.strftime("%Y-%m-%d %H:%M:%S") if loan.created_at else None,
        "last_updated": loan.last_updated.strftime("%Y-%m-%d %H:%M:%S") if loan.last_updated else None,
        "remarks": loan.remarks,
    }

"""
database/models.py

SQLAlchemy ORM models for the persistent tables. Introduced across
milestones:

    Users            - the local citizen's profile (this is a single-user
                       local demo: one profile per install/database file).
    Applications     - submitted government scheme applications and their
                       lifecycle state.
    Tasks            - action items the agent has generated for the user
                       (e.g. "Upload Aadhaar"), so it can proactively remind
                       them.
    Notifications    - a simple activity/notification feed (submission
                       confirmations, status changes, reminders).
    LoanApplications - (Milestone 4) submitted financial/loan applications
                       and their lifecycle state, mirroring Applications but
                       for the Financial Assistant module.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import List, Optional

from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database.db import Base

# ---------------------------------------------------------------------------
# Application lifecycle states (Milestone 3 §"APPLICATION STATE").
# Defined here as plain string constants (not a DB enum) so SQLite storage
# stays simple and human-readable in a dashboard/debug view.
# ---------------------------------------------------------------------------
STATUS_DRAFT = "Draft"
STATUS_SUBMITTED = "Submitted"
STATUS_VERIFICATION_PENDING = "Verification Pending"
STATUS_ADDITIONAL_DOCS_REQUIRED = "Additional Documents Required"
STATUS_APPROVED = "Approved"
STATUS_REJECTED = "Rejected"

APPLICATION_STATUSES = (
    STATUS_DRAFT,
    STATUS_SUBMITTED,
    STATUS_VERIFICATION_PENDING,
    STATUS_ADDITIONAL_DOCS_REQUIRED,
    STATUS_APPROVED,
    STATUS_REJECTED,
)

# Statuses that count as "active" (still in progress) for dashboard /
# proactive-reminder purposes.
ACTIVE_APPLICATION_STATUSES = (
    STATUS_DRAFT,
    STATUS_SUBMITTED,
    STATUS_VERIFICATION_PENDING,
    STATUS_ADDITIONAL_DOCS_REQUIRED,
)

TASK_STATUS_PENDING = "Pending"
TASK_STATUS_DONE = "Done"

TASK_PRIORITY_HIGH = "High"
TASK_PRIORITY_MEDIUM = "Medium"
TASK_PRIORITY_LOW = "Low"

# ---------------------------------------------------------------------------
# Loan application lifecycle states (Milestone 4 - Financial Assistant).
# Mirrors the government-application lifecycle so both domains feel
# consistent in the UI and in agent reasoning.
# ---------------------------------------------------------------------------
LOAN_STATUS_SUBMITTED = "Submitted"
LOAN_STATUS_UNDER_REVIEW = "Under Review"
LOAN_STATUS_APPROVED = "Approved"
LOAN_STATUS_REJECTED = "Rejected"
LOAN_STATUS_DISBURSED = "Disbursed"

LOAN_STATUSES = (
    LOAN_STATUS_SUBMITTED,
    LOAN_STATUS_UNDER_REVIEW,
    LOAN_STATUS_APPROVED,
    LOAN_STATUS_REJECTED,
    LOAN_STATUS_DISBURSED,
)

ACTIVE_LOAN_STATUSES = (LOAN_STATUS_SUBMITTED, LOAN_STATUS_UNDER_REVIEW, LOAN_STATUS_APPROVED)


class User(Base):
    """A citizen's profile. This demo supports a single local user profile."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    phone: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    village: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    district: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    aadhaar_last4: Mapped[Optional[str]] = mapped_column(String(4), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    applications: Mapped[List["Application"]] = relationship(back_populates="user")
    tasks: Mapped[List["Task"]] = relationship(back_populates="user")
    notifications: Mapped[List["Notification"]] = relationship(back_populates="user")
    loan_applications: Mapped[List["LoanApplication"]] = relationship(back_populates="user")


class Application(Base):
    """A submitted (or draft) scheme application and its current lifecycle state."""

    __tablename__ = "applications"

    application_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    scheme_name: Mapped[str] = mapped_column(String(200), nullable=False)
    status: Mapped[str] = mapped_column(String(50), default=STATUS_SUBMITTED)
    submitted_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    last_updated: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    # Stored as a JSON-encoded list of strings (SQLite has no native array type).
    missing_documents: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    remarks: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    user: Mapped["User"] = relationship(back_populates="applications")
    tasks: Mapped[List["Task"]] = relationship(back_populates="application")

    def missing_documents_list(self) -> List[str]:
        """Decode `missing_documents` into a Python list (empty if none)."""
        if not self.missing_documents:
            return []
        try:
            return json.loads(self.missing_documents)
        except (json.JSONDecodeError, TypeError):
            return []

    def set_missing_documents_list(self, documents: List[str]) -> None:
        """Encode a Python list into the `missing_documents` JSON column."""
        self.missing_documents = json.dumps(documents) if documents else None


class Task(Base):
    """An action item the agent generated for the user (e.g. 'Upload Aadhaar')."""

    __tablename__ = "tasks"

    task_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    application_id: Mapped[Optional[str]] = mapped_column(ForeignKey("applications.application_id"), nullable=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    priority: Mapped[str] = mapped_column(String(20), default=TASK_PRIORITY_MEDIUM)
    status: Mapped[str] = mapped_column(String(20), default=TASK_STATUS_PENDING)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    due_date: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    user: Mapped["User"] = relationship(back_populates="tasks")
    application: Mapped[Optional["Application"]] = relationship(back_populates="tasks")


class Notification(Base):
    """A simple persistent notification/activity feed entry for a user."""

    __tablename__ = "notifications"

    notification_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    is_read: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    user: Mapped["User"] = relationship(back_populates="notifications")


class LoanApplication(Base):
    """
    A submitted financial/loan application and its current lifecycle
    state (Milestone 4 - Financial Assistant). Deliberately mirrors
    `Application` (government schemes) so both domains behave consistently.
    """

    __tablename__ = "loan_applications"

    loan_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    loan_type: Mapped[str] = mapped_column(String(200), nullable=False)
    requested_amount: Mapped[float] = mapped_column(nullable=False)
    recommended_amount: Mapped[Optional[float]] = mapped_column(nullable=True)
    interest_rate: Mapped[Optional[float]] = mapped_column(nullable=True)
    status: Mapped[str] = mapped_column(String(50), default=LOAN_STATUS_SUBMITTED)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    last_updated: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    remarks: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    user: Mapped["User"] = relationship(back_populates="loan_applications")

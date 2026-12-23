"""
tools/financial_tools.py

Tools for the Financial Assistant module (Milestone 4). Mirrors the shape
of tools/government_tools.py: every tool is decorated with LangChain's
`@tool`, returns a JSON-encoded string of a structured dict, and reads/
writes the same local SQLite database (loan applications persist via
database/crud.py, just like government applications).

Mock data sources:
* Account balance / transactions - financial/mock_bank.py (deterministic,
  seeded per user - no real bank integration).
* Loan catalog / eligibility / EMI - financial/loan_engine.py.
* Informational questions (loan options, KCC, PM Mudra, interest subsidy)
  - the SAME shared RAG retriever used by
  tools.government_tools.search_government_documents, since docs/ holds
  both government and financial knowledge together and the vector store
  indexes all of it as one combined knowledge base.
"""

from __future__ import annotations

import json
from typing import Optional

from langchain_core.tools import tool

from database import crud
from database.models import LOAN_STATUS_SUBMITTED, LOAN_STATUS_UNDER_REVIEW
from financial import loan_engine, mock_bank
from state import notification_manager


def _to_json(payload: dict) -> str:
    """Serialize a tool's structured result to a compact JSON string."""
    return json.dumps(payload, ensure_ascii=False, default=str)


def _require_current_user() -> Optional[dict]:
    return crud.get_current_user()


# ---------------------------------------------------------------------------
# Account / transactions
# ---------------------------------------------------------------------------
@tool
def check_account_balance() -> str:
    """
    Check the user's current (mock) bank account balance and savings
    balance.

    Use this when the user asks things like "what's my balance?", "how
    much money do I have?", or "how much savings do I have?".

    Returns:
        A JSON string with account_balance, savings_balance, and currency,
        or {"error": "..."} if no user profile exists yet. Summarize this
        for the user in plain language rather than showing raw JSON.
    """
    user = _require_current_user()
    if user is None:
        return _to_json({"error": "No user profile found yet."})
    snapshot = mock_bank.get_account_snapshot(user["id"])
    return _to_json(snapshot)


@tool
def transaction_summary(months: int = 3) -> str:
    """
    Get a summary of the user's recent (mock) transactions - both income
    (e.g. crop sales) and expenses (e.g. seed purchases, household costs).

    Use this when the user asks "what have I been spending on?", "show my
    recent transactions", or similar.

    Args:
        months: How many months back to summarize (default 3).

    Returns:
        A JSON string with a list of transactions and total_credit,
        total_debit, net for the period, or {"error": "..."} if no user
        profile exists yet. Summarize this for the user in plain language
        rather than showing raw JSON - a short summary of totals plus a
        couple of notable transactions is usually more useful than
        listing every single one.
    """
    user = _require_current_user()
    if user is None:
        return _to_json({"error": "No user profile found yet."})
    summary = mock_bank.get_transaction_summary(user["id"], months=months)
    return _to_json(summary)


# ---------------------------------------------------------------------------
# Loan guidance
# ---------------------------------------------------------------------------
@tool
def financial_advice(query: str) -> str:
    """
    Search financial knowledge documents (loan types, Kisan Credit Card,
    PM Mudra, interest subsidies) to answer informational financial
    questions.

    Use this tool for questions like "what loan options are there?",
    "explain the Kisan Credit Card", "how does the interest subsidy
    work?", or "what's PM Mudra?". This searches the SAME combined
    knowledge base as `search_government_documents` (government schemes
    and financial products are indexed together), so either tool can
    surface financial content - use this one when the question is clearly
    financial/loan-related.

    Args:
        query: The user's financial question, in natural language.

    Returns:
        A JSON string with key "results": a list of retrieved passages,
        each with "source", "score", and "content". Synthesize an answer
        from this retrieved content - do not show raw JSON.
    """
    from rag.retriever import search_documents

    results = search_documents(query)
    return _to_json({"results": results})


@tool
def recommend_loan(purpose: str) -> str:
    """
    Recommend the most suitable loan product for a described purpose
    (e.g. "I need money for seeds", "my crop was damaged", "I want to
    start a small shop"). This is the "agriculture loan recommendation"
    capability, generalized across the loan catalog.

    Use this when the user describes a financial need but hasn't named a
    specific loan product - recommend one, then optionally follow up with
    `loan_eligibility` and `calculate_emi` for concrete numbers.

    Args:
        purpose: The user's stated need, in their own words.

    Returns:
        A JSON string with the recommended loan_type, display_name,
        description, base_interest_rate, max_amount, and a reason for the
        match. Summarize this for the user in plain language.
    """
    recommendation = loan_engine.recommend_loan_type(purpose)
    return _to_json(recommendation)


@tool
def loan_eligibility(
    loan_type: str,
    requested_amount: float,
    annual_income: Optional[float] = None,
    land_size_acres: Optional[float] = None,
) -> str:
    """
    Estimate whether the user is likely eligible for a loan, and for how
    much, based on the requested amount, their estimated income, and
    landholding.

    If `annual_income` isn't provided, this automatically estimates it
    from the user's mock transaction history rather than asking the user
    to calculate it themselves.

    Args:
        loan_type: The loan product, e.g. "Kisan Credit Card", "Agriculture
            Loan", "PM Mudra". Free text is matched to the closest known type.
        requested_amount: The amount the user wants to borrow (INR).
        annual_income: The user's estimated annual income, if known/stated.
        land_size_acres: The user's landholding in acres, if known/stated.

    Returns:
        A JSON string with eligible (bool), recommended_amount,
        interest_rate, and reason. Summarize this for the user in plain
        language rather than showing raw JSON.
    """
    if annual_income is None:
        user = _require_current_user()
        if user is not None:
            annual_income = mock_bank.estimate_annual_income(user["id"])

    result = loan_engine.estimate_eligibility(
        loan_type=loan_type,
        requested_amount=requested_amount,
        annual_income=annual_income,
        land_size_acres=land_size_acres,
    )
    return _to_json(result)


@tool
def calculate_emi(principal: float, annual_interest_rate: float, tenure_months: int) -> str:
    """
    Calculate the monthly EMI (Equated Monthly Installment) for a loan,
    given the principal, annual interest rate, and tenure.

    Use this when the user asks "what would my monthly payment be?" or
    wants to compare loan terms. If the user hasn't specified an interest
    rate, use the rate returned by `loan_eligibility` or `recommend_loan`
    for the relevant loan type rather than guessing.

    Args:
        principal: Loan amount (INR).
        annual_interest_rate: Annual interest rate as a percentage (e.g. 8.5).
        tenure_months: Loan tenure in months.

    Returns:
        A JSON string with monthly_emi, total_payment, and total_interest.
        Summarize this for the user in plain language rather than showing
        raw JSON.
    """
    result = loan_engine.calculate_emi(
        principal=principal, annual_interest_rate=annual_interest_rate, tenure_months=tenure_months
    )
    return _to_json(result)


# ---------------------------------------------------------------------------
# Loan application workflow (persisted, mirrors government application flow)
# ---------------------------------------------------------------------------
@tool
def submit_loan_application(loan_type: str, requested_amount: float, purpose: Optional[str] = None) -> str:
    """
    Submit a loan application, permanently. Use this only after the user
    has confirmed they want to proceed (ideally after checking
    `loan_eligibility` first so the recommended amount and interest rate
    are grounded in that estimate rather than guessed).

    Args:
        loan_type: The loan product, e.g. "Kisan Credit Card", "Agriculture
            Loan", "PM Mudra".
        requested_amount: The amount being requested (INR).
        purpose: What the loan is for, if mentioned (e.g. "seeds", "crop
            damage recovery").

    Returns:
        A JSON string with the created loan application (loan_id,
        loan_type, requested_amount, recommended_amount, interest_rate,
        status, created_at), or {"error": "..."} if no user profile exists
        yet. Summarize this for the user in plain, warm language - tell
        them their loan ID and that you'll help track it.
    """
    user = _require_current_user()
    if user is None:
        return _to_json({"error": "No user profile found yet - please share your name, village, district, and phone number first."})

    annual_income = mock_bank.estimate_annual_income(user["id"])
    eligibility = loan_engine.estimate_eligibility(
        loan_type=loan_type, requested_amount=requested_amount, annual_income=annual_income
    )

    loan = crud.create_loan_application(
        user_id=user["id"],
        loan_type=eligibility["display_name"],
        requested_amount=requested_amount,
        recommended_amount=eligibility["recommended_amount"],
        interest_rate=eligibility["interest_rate"],
        status=LOAN_STATUS_SUBMITTED,
        remarks=purpose,
    )

    notification_manager.notify_loan_submitted(user["id"], loan["loan_type"], loan["loan_id"])

    return _to_json(loan)


@tool
def track_loan(loan_id: Optional[str] = None) -> str:
    """
    Look up the real, current status of loan application(s) from the
    database.

    Use this when the user asks to check the status of a loan, e.g. "track
    my loan LOAN-12345678" or "what's the status of my loan application?".

    Args:
        loan_id: A specific loan ID to look up. If omitted, all of the
            user's loan applications are returned instead.

    Returns:
        If loan_id is given: a JSON string with that loan's fields, or
        {"error": "..."} if not found. If omitted: a JSON string with key
        "loans": a list of the user's loan applications. Summarize this
        for the user in plain language rather than showing raw JSON.
    """
    if loan_id:
        loan = crud.get_loan_application(loan_id)
        if loan is None:
            return _to_json({"error": f"No loan application found with ID '{loan_id}'."})
        return _to_json(loan)

    user = _require_current_user()
    if user is None:
        return _to_json({"loans": []})
    loans = crud.list_loans_for_user(user["id"])
    return _to_json({"loans": loans})


# Convenience list used by the agent to bind all financial tools at once.
ALL_FINANCIAL_TOOLS = [
    check_account_balance,
    transaction_summary,
    financial_advice,
    recommend_loan,
    loan_eligibility,
    calculate_emi,
    submit_loan_application,
    track_loan,
]

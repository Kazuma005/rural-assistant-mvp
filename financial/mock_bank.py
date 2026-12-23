"""
financial/mock_bank.py

Deterministic mock "bank" data: account balance, savings, and transaction
history. There's no real bank integration here - values are generated from
a per-user seed so the same user always sees the same balance/transactions
within a given local database (rather than random numbers changing on
every call, which would feel broken in a demo).
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from typing import Dict, List

_TRANSACTION_CATEGORIES = [
    ("Crop sale", "credit"),
    ("Market sale", "credit"),
    ("Dairy income", "credit"),
    ("Seed purchase", "debit"),
    ("Fertilizer purchase", "debit"),
    ("Household expense", "debit"),
    ("Fuel", "debit"),
    ("Labour wages", "debit"),
]


def _rng_for_user(user_id: int, salt: int = 0) -> random.Random:
    """A per-user (and optionally per-purpose) deterministic RNG."""
    return random.Random(1000 + user_id * 7 + salt)


def get_account_snapshot(user_id: int) -> Dict[str, float]:
    """
    Return a deterministic mock account snapshot for a user: current
    account balance and savings balance, in INR.
    """
    rng = _rng_for_user(user_id, salt=1)
    account_balance = round(rng.uniform(4000, 45000), 2)
    savings_balance = round(rng.uniform(3000, 25000), 2)
    return {
        "account_balance": account_balance,
        "savings_balance": savings_balance,
        "currency": "INR",
    }


def get_transaction_summary(user_id: int, months: int = 3) -> Dict[str, object]:
    """
    Return a deterministic mock transaction history for the last `months`
    months, plus aggregate credit/debit totals.
    """
    rng = _rng_for_user(user_id, salt=2)
    today = datetime.utcnow()
    transaction_count = max(3, months * 3)

    transactions: List[Dict[str, object]] = []
    for _ in range(transaction_count):
        category, txn_type = rng.choice(_TRANSACTION_CATEGORIES)
        days_ago = rng.randint(1, max(1, months * 30))
        amount = round(rng.uniform(400, 9000), 2)
        transactions.append(
            {
                "date": (today - timedelta(days=days_ago)).strftime("%Y-%m-%d"),
                "category": category,
                "type": txn_type,
                "amount": amount,
            }
        )
    transactions.sort(key=lambda t: t["date"], reverse=True)

    total_credit = round(sum(t["amount"] for t in transactions if t["type"] == "credit"), 2)
    total_debit = round(sum(t["amount"] for t in transactions if t["type"] == "debit"), 2)

    return {
        "period_months": months,
        "transactions": transactions,
        "total_credit": total_credit,
        "total_debit": total_debit,
        "net": round(total_credit - total_debit, 2),
    }


def estimate_annual_income(user_id: int) -> float:
    """
    Estimate a rough annual income for eligibility calculations, derived
    from the same deterministic mock transaction history (credit total
    over the sampled period, annualized).
    """
    summary = get_transaction_summary(user_id, months=3)
    monthly_credit = summary["total_credit"] / 3
    return round(monthly_credit * 12, 2)

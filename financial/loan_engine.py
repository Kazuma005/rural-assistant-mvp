"""
financial/loan_engine.py

Mock loan logic: a small static catalog of loan products (mirroring the
`docs/` knowledge base entries for Kisan Credit Card, agriculture loans,
and PM Mudra), plus deterministic eligibility, recommendation, and EMI
calculations. No real underwriting happens here - this is a plausible mock
for demo purposes.
"""

from __future__ import annotations

from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Loan product catalog. Keys are canonical loan_type identifiers used
# throughout the financial tools and the LoanApplication table.
# ---------------------------------------------------------------------------
LOAN_CATALOG: Dict[str, Dict[str, object]] = {
    "kisan credit card": {
        "display_name": "Kisan Credit Card (KCC)",
        "description": (
            "A revolving credit line for farmers to cover crop production and "
            "allied agricultural expenses, with subsidized interest rates."
        ),
        "base_interest_rate": 4.0,
        "max_amount": 300_000,
        "typical_use": "seeds, fertilizer, crop inputs, working capital",
    },
    "agriculture loan": {
        "display_name": "Agriculture Term Loan",
        "description": (
            "A general-purpose loan for farm investments such as equipment, "
            "irrigation, or land development."
        ),
        "base_interest_rate": 8.5,
        "max_amount": 500_000,
        "typical_use": "equipment, irrigation, land development, crop damage recovery",
    },
    "pm mudra": {
        "display_name": "PM Mudra Yojana Loan",
        "description": (
            "A loan for small non-farm income-generating activities (e.g. a "
            "dairy stall, small shop, or artisan trade), in three tiers: "
            "Shishu (up to Rs. 50,000), Kishor (up to Rs. 5 lakh), and Tarun "
            "(up to Rs. 10 lakh)."
        ),
        "base_interest_rate": 9.5,
        "max_amount": 1_000_000,
        "typical_use": "small business, dairy, trade, non-farm income activities",
    },
}

_DEFAULT_LOAN_TYPE = "agriculture loan"

# Keywords used to recommend a loan type from a free-text purpose
# (Feature 4: cross-domain reasoning / Feature 1: "agriculture loan
# recommendation").
_PURPOSE_KEYWORDS: Dict[str, List[str]] = {
    "kisan credit card": ["seed", "seeds", "fertilizer", "crop input", "sowing", "working capital"],
    "agriculture loan": ["equipment", "tractor", "irrigation", "land", "crop damage", "damaged", "farming", "farm"],
    "pm mudra": ["shop", "business", "dairy", "trade", "artisan", "non-farm", "small enterprise"],
}


def _lookup_loan_type(loan_type: str) -> str:
    """Normalize a loan type string to a canonical catalog key."""
    key = loan_type.strip().lower()
    return key if key in LOAN_CATALOG else _DEFAULT_LOAN_TYPE


def get_loan_info(loan_type: str) -> Dict[str, object]:
    """Return the catalog entry for a loan type (falls back to a sane default)."""
    key = _lookup_loan_type(loan_type)
    return {"loan_type": key, **LOAN_CATALOG[key]}


def recommend_loan_type(purpose: str) -> Dict[str, object]:
    """
    Recommend a loan product for a free-text purpose (e.g. "I need money
    for seeds", "my crop was damaged", "I want to start a small shop").

    Returns:
        A dict with the recommended loan_type, its catalog info, and a
        short reason for the match.
    """
    purpose_lower = purpose.lower()
    for loan_type, keywords in _PURPOSE_KEYWORDS.items():
        if any(keyword in purpose_lower for keyword in keywords):
            info = get_loan_info(loan_type)
            info["reason"] = f"Matched based on your purpose ('{purpose.strip()}')."
            return info

    # No keyword match - default to the general agriculture loan, which
    # covers the broadest range of rural/farming needs.
    info = get_loan_info(_DEFAULT_LOAN_TYPE)
    info["reason"] = "No specific match found; recommending the general-purpose agriculture loan."
    return info


def estimate_eligibility(
    loan_type: str,
    requested_amount: float,
    annual_income: Optional[float] = None,
    land_size_acres: Optional[float] = None,
) -> Dict[str, object]:
    """
    Estimate loan eligibility and a recommended (possibly reduced) loan
    amount, using simple mock underwriting rules:

    - The recommended amount is capped at the loan type's maximum.
    - It's also capped at roughly 3x estimated annual income, if known
      (a common rough affordability heuristic), to avoid recommending
      unaffordable amounts.
    - Larger landholdings modestly increase the affordable cap, reflecting
      more collateral/production capacity.

    Args:
        loan_type: Canonical or free-text loan type.
        requested_amount: The amount the applicant is asking for.
        annual_income: Estimated annual income, if known.
        land_size_acres: Landholding in acres, if known (used for
            agriculture-related loans).

    Returns:
        A dict with eligible (bool), recommended_amount, interest_rate,
        reason, and the loan's display_name/description.
    """
    info = get_loan_info(loan_type)
    max_amount = info["max_amount"]

    income_cap = (annual_income * 3) if annual_income else max_amount
    land_bonus = (land_size_acres * 20_000) if land_size_acres else 0
    affordability_cap = min(max_amount, income_cap + land_bonus)

    recommended_amount = max(0, min(requested_amount, affordability_cap))
    # Round to the nearest 1,000 for a cleaner, more realistic-looking number.
    recommended_amount = round(recommended_amount / 1000) * 1000

    eligible = recommended_amount >= min(10_000, requested_amount)

    if recommended_amount >= requested_amount:
        reason = "Requested amount is within your estimated affordability and the scheme's limit."
    elif eligible:
        reason = (
            f"Full requested amount (Rs. {requested_amount:,.0f}) exceeds what we can "
            f"recommend based on estimated affordability; suggesting a reduced amount instead."
        )
    else:
        reason = "Estimated affordability is too low relative to the requested amount for this loan type."

    return {
        "loan_type": info["loan_type"],
        "display_name": info["display_name"],
        "eligible": eligible,
        "requested_amount": requested_amount,
        "recommended_amount": recommended_amount,
        "interest_rate": info["base_interest_rate"],
        "reason": reason,
    }


def calculate_emi(principal: float, annual_interest_rate: float, tenure_months: int) -> Dict[str, float]:
    """
    Standard reducing-balance EMI calculation:

        EMI = P * r * (1+r)^n / ((1+r)^n - 1)

    where r is the monthly interest rate and n is the tenure in months.

    Args:
        principal: Loan amount.
        annual_interest_rate: Annual interest rate, as a percentage (e.g. 8.5).
        tenure_months: Loan tenure in months.

    Returns:
        A dict with monthly_emi, total_payment, and total_interest.
    """
    if tenure_months <= 0:
        raise ValueError("tenure_months must be positive")

    monthly_rate = (annual_interest_rate / 100) / 12

    if monthly_rate == 0:
        emi = principal / tenure_months
    else:
        factor = (1 + monthly_rate) ** tenure_months
        emi = principal * monthly_rate * factor / (factor - 1)

    total_payment = emi * tenure_months
    total_interest = total_payment - principal

    return {
        "monthly_emi": round(emi, 2),
        "total_payment": round(total_payment, 2),
        "total_interest": round(total_interest, 2),
        "principal": principal,
        "annual_interest_rate": annual_interest_rate,
        "tenure_months": tenure_months,
    }

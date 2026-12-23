"""
state/opportunity_engine.py

Cross-domain proactive reasoning (Milestone 4, Feature 5): looks across a
user's government applications AND loan applications together to notice
opportunities the user hasn't asked about yet - e.g. an approved PM-Kisan
application suggesting Kisan Credit Card eligibility.

This is deliberately simple, rule-based pattern matching (not an LLM call)
so it's fast, deterministic, and available the instant a session starts,
the same way state/agent_state.py's proactive greeting is. The resulting
suggestion strings are injected into the agent's context (see
agents/government_agent.py) so the LLM can weave them naturally into
conversation, rather than the UI/backend forcing them onto the user
unprompted.
"""

from __future__ import annotations

from typing import Dict, List

from database import crud
from database.models import STATUS_APPROVED

# Government scheme -> the financial product it makes a good complement to,
# and why (used to build a natural-sounding suggestion).
_SCHEME_TO_LOAN_SUGGESTION: Dict[str, Dict[str, str]] = {
    "pm-kisan": {
        "loan_keyword": "kisan credit card",
        "loan_display_name": "Kisan Credit Card",
        "reason": "for your seasonal farming expenses like seeds and fertilizer",
    },
    "pradhan mantri kisan": {
        "loan_keyword": "kisan credit card",
        "loan_display_name": "Kisan Credit Card",
        "reason": "for your seasonal farming expenses like seeds and fertilizer",
    },
    "pm awas": {
        "loan_keyword": "agriculture loan",
        "loan_display_name": "Agriculture Term Loan",
        "reason": "if you need funds for land development around your new home",
    },
}


def _matching_suggestion(scheme_name: str) -> Dict[str, str] | None:
    scheme_lower = scheme_name.lower()
    for keyword, suggestion in _SCHEME_TO_LOAN_SUGGESTION.items():
        if keyword in scheme_lower:
            return suggestion
    return None


def detect_opportunities(user_id: int) -> List[str]:
    """
    Look across ALL of a user's government applications and loan
    applications (not just "active" ones - an approved government scheme
    is exactly the trigger we care about here) for cross-domain
    opportunities.

    Returns:
        A list of natural-language suggestion strings (usually 0 or 1;
        capped at 2) ready to be surfaced by the agent when relevant.
    """
    applications = crud.list_applications_for_user(user_id, active_only=False)
    loans = crud.list_loans_for_user(user_id, active_only=False)

    approved_schemes = [a for a in applications if a["status"] == STATUS_APPROVED]
    existing_loan_types = {(loan["loan_type"] or "").lower() for loan in loans}

    suggestions: List[str] = []
    for scheme in approved_schemes:
        suggestion = _matching_suggestion(scheme["scheme_name"])
        if not suggestion:
            continue
        already_has_it = any(suggestion["loan_keyword"] in existing_type for existing_type in existing_loan_types)
        if already_has_it:
            continue
        suggestions.append(
            f"You already have an approved {scheme['scheme_name']} application. "
            f"Based on your profile you may also qualify for a {suggestion['loan_display_name']} "
            f"{suggestion['reason']} - want me to check your eligibility?"
        )
        if len(suggestions) >= 2:
            break

    return suggestions

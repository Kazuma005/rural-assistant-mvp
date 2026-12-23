"""
financial/

Mock financial services backing the Financial Assistant module
(Milestone 4): account balance, transactions, savings, loan eligibility,
loan recommendation, and EMI calculation. Everything here is deterministic
mock data (seeded by user ID) - there is no real bank integration - kept
separate from `database/` because it's synthesized on the fly rather than
persisted (except for actual loan applications, which do live in the
database - see database/models.py's LoanApplication).
"""

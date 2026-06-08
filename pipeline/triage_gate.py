"""
Stage 2 — Triage Gate
Scores each claim by hallucination risk and filters out low-risk claims
to reduce unnecessary API calls downstream.
"""

import re
from typing import List, Tuple

import config

# ── Base risk: every factual claim gets at least this score ────────────────
# Prevents claims with no surface markers from being auto-verified.
_BASE_RISK = 0.1

# Uncertainty markers that suggest a claim may be risky
_UNCERTAINTY_MARKERS = [
    r"\bapproximately\b", r"\babout\b", r"\baround\b", r"\bnearly\b",
    r"\bover\b", r"\bunder\b", r"\bmore than\b", r"\bless than\b",
    r"\bsomewhere\b", r"\bperhaps\b", r"\bpossibly\b", r"\bbelieved\b",
    r"\breportedly\b", r"\ballegedly\b", r"\bseemingly\b",
]

# Numeric / temporal patterns that often trigger hallucinations
_NUMERIC_PATTERN = re.compile(r"\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\b")
_YEAR_PATTERN = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")
_PERCENTAGE_PATTERN = re.compile(r"\b\d+(?:\.\d+)?%")

# Number words (catches "three legs" etc. that digit-only patterns miss)
_NUMBER_WORDS = [
    r"\bzero\b", r"\bone\b", r"\btwo\b", r"\bthree\b", r"\bfour\b",
    r"\bfive\b", r"\bsix\b", r"\bseven\b", r"\beight\b", r"\bnine\b",
    r"\bten\b", r"\beleven\b", r"\btwelve\b", r"\bthirteen\b",
    r"\bfourteen\b", r"\bfifteen\b", r"\bsixteen\b", r"\bseventeen\b",
    r"\beighteen\b", r"\bnineteen\b", r"\btwenty\b", r"\bthirty\b",
    r"\bforty\b", r"\bfifty\b", r"\bhundred\b", r"\bthousand\b",
    r"\bmillion\b", r"\bbillion\b", r"\btrillion\b",
    r"\bfirst\b", r"\bsecond\b", r"\bthird\b",
    r"\bdouble\b", r"\btriple\b", r"\bhalf\b", r"\bquarter\b",
]

# Superlative / absolute language (often hallucinated)
_SUPERLATIVE_MARKERS = [
    r"\blargest\b", r"\bsmallest\b", r"\btallest\b", r"\boldest\b",
    r"\byoungest\b", r"\bfastest\b", r"\bslowest\b", r"\bbiggest\b",
    r"\bmost\b", r"\bleast\b", r"\bbest\b", r"\bworst\b",
    r"\bonly\b", r"\bnever\b", r"\balways\b", r"\bevery\b",
    r"\ball\b", r"\bnone\b",
]

# Named entity-like heuristic: capitalized words (rough proxy without spaCy here)
_PROPER_NOUN_PATTERN = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b")


def _compute_risk(claim: str) -> float:
    """
    Compute a hallucination risk score in [0, 1] for a single claim.
    Higher = riskier = more worthy of full verification.
    Every claim starts with a base risk (_BASE_RISK) to ensure no
    factual claim is blindly auto-verified.
    """
    score = _BASE_RISK
    text = claim.strip()

    # Uncertainty language
    uncertainty_hits = sum(
        1 for pat in _UNCERTAINTY_MARKERS if re.search(pat, text, re.IGNORECASE)
    )
    score += min(uncertainty_hits * 0.1, 0.3)

    # Numeric values (digits)
    nums = _NUMERIC_PATTERN.findall(text)
    score += min(len(nums) * 0.08, 0.2)

    # Number words ("three", "million", "first", etc.)
    number_word_hits = sum(
        1 for pat in _NUMBER_WORDS if re.search(pat, text, re.IGNORECASE)
    )
    score += min(number_word_hits * 0.08, 0.2)

    # Year references
    if _YEAR_PATTERN.search(text):
        score += 0.15

    # Percentages
    if _PERCENTAGE_PATTERN.search(text):
        score += 0.1

    # Superlative / absolute language
    superlative_hits = sum(
        1 for pat in _SUPERLATIVE_MARKERS if re.search(pat, text, re.IGNORECASE)
    )
    score += min(superlative_hits * 0.08, 0.2)

    # Named entity density
    proper_nouns = _PROPER_NOUN_PATTERN.findall(text)
    score += min(len(proper_nouns) * 0.05, 0.25)

    return min(score, 1.0)


def triage(claims: List[str]) -> Tuple[List[str], List[str]]:
    """
    Split claims into high-risk (to verify) and low-risk (skip).

    Returns:
        (high_risk_claims, low_risk_claims)
    """
    high_risk, low_risk = [], []
    for claim in claims:
        risk = _compute_risk(claim)
        if risk >= config.TRIAGE_RISK_THRESHOLD:
            high_risk.append(claim)
        else:
            low_risk.append(claim)
    return high_risk, low_risk


def triage_with_scores(claims: List[str]) -> List[dict]:
    """Return claims annotated with their risk scores (useful for debugging/ablation)."""
    return [{"claim": c, "risk_score": _compute_risk(c)} for c in claims]

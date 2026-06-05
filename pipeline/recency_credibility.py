"""
Stage 3B — Recency & Credibility Scorer
Assigns a combined weight to each retrieved passage based on:
  - Source domain credibility (from data/source_credibility.json)
  - Publication recency (more recent = higher score)
"""

import json
import os
import re
from datetime import datetime, timezone
from typing import List, Dict

_CREDIBILITY_CACHE = None
_CREDIBILITY_FILE = os.path.join(
    os.path.dirname(__file__), "..", "data", "source_credibility.json"
)


def _load_credibility() -> dict:
    global _CREDIBILITY_CACHE
    if _CREDIBILITY_CACHE is None:
        try:
            with open(_CREDIBILITY_FILE, "r", encoding="utf-8") as f:
                _CREDIBILITY_CACHE = json.load(f)
        except FileNotFoundError:
            _CREDIBILITY_CACHE = {}
    return _CREDIBILITY_CACHE


def _domain_from_url(url: str) -> str:
    match = re.search(r"https?://(?:www\.)?([^/]+)", url or "")
    return match.group(1).lower() if match else ""


def _credibility_score(source: str, url: str) -> float:
    cred = _load_credibility()
    # Try direct source key first
    if source in cred:
        return cred[source]
    # Try domain match
    domain = _domain_from_url(url)
    for key, val in cred.items():
        if key in domain:
            return val
    return 0.5  # neutral default


def _recency_score(date_str: str) -> float:
    """
    Convert a date string to a recency score in [0, 1].
    Documents from the last year score near 1.0; older documents decay.
    """
    if not date_str:
        return 0.5  # unknown date → neutral
    # Try to parse the date
    for fmt in ("%Y-%m-%d", "%Y-%m", "%Y", "%B %d, %Y", "%b %d, %Y"):
        try:
            dt = datetime.strptime(date_str.strip()[:10], fmt[:len(date_str.strip()[:10])])
            now = datetime.now(timezone.utc).replace(tzinfo=None)
            age_days = max((now - dt).days, 0)
            # Exponential decay: half-life ~365 days
            score = 2 ** (-age_days / 365)
            return round(min(max(score, 0.0), 1.0), 4)
        except ValueError:
            continue
    return 0.5


def score_passages(passages: List[Dict]) -> List[Dict]:
    """
    Annotate each passage with credibility_score, recency_score, and combined_weight.
    Returns the same list with added fields (sorted by combined_weight descending).
    """
    scored = []
    for p in passages:
        cred = _credibility_score(p.get("source", ""), p.get("url", ""))
        rec = _recency_score(p.get("date", ""))
        combined = 0.6 * cred + 0.4 * rec
        scored.append({
            **p,
            "credibility_score": round(cred, 4),
            "recency_score": round(rec, 4),
            "combined_weight": round(combined, 4),
        })
    scored.sort(key=lambda x: x["combined_weight"], reverse=True)
    return scored


def avg_credibility(passages: List[Dict]) -> float:
    """Return average credibility score across passages (used by fusion layer)."""
    if not passages:
        return 0.0
    return sum(p.get("credibility_score", 0.5) for p in passages) / len(passages)

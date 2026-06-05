"""
Stage 6 — Confidence-Weighted Decision
Applies thresholds to the fused score and produces a structured verdict
for each claim.
"""

from typing import Dict, List
import config

VERDICT_VERIFIED = "VERIFIED"
VERDICT_HALLUCINATION = "HALLUCINATION FLAGGED"
VERDICT_ABSTAINED = "ABSTAINED"


def decide(
    claim: str,
    final_score: float,
    internal_score: float = None,
    external_score: float = None,
    w_internal: float = None,
    w_external: float = None,
    passages: list = None,
    defender: str = "",
    critic: str = "",
    risk_score: float = None,
    skipped_triage: bool = False,
) -> Dict:
    """
    Produce a structured verdict for a single claim.

    Returns:
        {
          "claim":          str,
          "verdict":        "VERIFIED" | "HALLUCINATION FLAGGED" | "ABSTAINED",
          "confidence":     float,   # how far from the nearest threshold
          "final_score":    float,
          "internal_score": float | None,
          "external_score": float | None,
          "w_internal":     float | None,
          "w_external":     float | None,
          "risk_score":     float | None,
          "skipped_triage": bool,
          "evidence":       list,    # top passage snippets
          "defender":       str,
          "critic":         str,
        }
    """
    if skipped_triage:
        verdict = VERDICT_VERIFIED
        confidence = 1.0
    elif final_score >= config.VERDICT_VERIFIED_THRESHOLD:
        verdict = VERDICT_VERIFIED
        confidence = round(final_score - config.VERDICT_VERIFIED_THRESHOLD, 4)
    elif final_score <= config.VERDICT_HALLUCINATION_THRESHOLD:
        verdict = VERDICT_HALLUCINATION
        confidence = round(config.VERDICT_HALLUCINATION_THRESHOLD - final_score, 4)
    else:
        verdict = VERDICT_ABSTAINED
        mid = (config.VERDICT_VERIFIED_THRESHOLD + config.VERDICT_HALLUCINATION_THRESHOLD) / 2
        confidence = round(abs(final_score - mid), 4)

    evidence = []
    if passages:
        for p in passages[:3]:
            evidence.append({
                "snippet": p.get("text", "")[:300],
                "source": p.get("source", ""),
                "url": p.get("url", ""),
                "credibility": p.get("credibility_score", None),
            })

    return {
        "claim": claim,
        "verdict": verdict,
        "confidence": confidence,
        "final_score": round(final_score, 4),
        "internal_score": round(internal_score, 4) if internal_score is not None else None,
        "external_score": round(external_score, 4) if external_score is not None else None,
        "w_internal": w_internal,
        "w_external": w_external,
        "risk_score": risk_score,
        "skipped_triage": skipped_triage,
        "evidence": evidence,
        "defender": defender,
        "critic": critic,
    }


def decide_batch(claim_results: List[Dict]) -> List[Dict]:
    """
    Apply decide() to a list of per-claim result dicts.
    Each dict must have at least "claim" and "final_score".
    """
    return [decide(**r) for r in claim_results]

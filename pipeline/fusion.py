"""
Stage 5 — Hybrid Fusion Layer
Dynamically combines internal (contrastive NLI asymmetry) and external
(retrieval-based NLI) scores into a single final_score per claim.

If retrieved passages come from high-credibility sources, the external
weight is boosted; otherwise default weights are used.
"""

from typing import Dict
from pipeline import recency_credibility
import config


def fuse(
    internal_score: float,
    external_score: float,
    passages: list = None,
    disable_external: bool = False,
    disable_internal: bool = False,
) -> Dict[str, float]:
    """
    Fuse internal and external scores.

    Args:
        internal_score:   from nli_scorer (Stage 3A), range [0, 1]
        external_score:   from nli_verifier (Stage 3B), range [0, 1]
        passages:         scored passage dicts (used to measure source credibility)
        disable_external: ablation flag — ignore external signal
        disable_internal: ablation flag — ignore internal signal

    Returns:
        {
          "final_score": float,
          "w_internal":  float,
          "w_external":  float,
        }
    """
    if disable_external and disable_internal:
        # Edge case: both disabled — return neutral
        return {"final_score": 0.5, "w_internal": 0.5, "w_external": 0.5}

    if disable_external:
        return {"final_score": internal_score, "w_internal": 1.0, "w_external": 0.0}

    if disable_internal:
        return {"final_score": external_score, "w_internal": 0.0, "w_external": 1.0}

    # Dynamic weight adjustment based on source credibility
    w_int = config.FUSION_WEIGHT_INTERNAL
    w_ext = config.FUSION_WEIGHT_EXTERNAL

    if passages:
        avg_cred = recency_credibility.avg_credibility(passages)
        if avg_cred >= config.HIGH_CREDIBILITY_THRESHOLD:
            w_ext = config.HIGH_CREDIBILITY_EXTERNAL_WEIGHT
            w_int = 1.0 - w_ext

    final_score = w_int * internal_score + w_ext * external_score
    return {
        "final_score": round(min(max(final_score, 0.0), 1.0), 4),
        "w_internal": round(w_int, 4),
        "w_external": round(w_ext, 4),
    }

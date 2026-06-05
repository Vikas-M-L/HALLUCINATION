"""
Stage 3A — NLI Asymmetry Scorer
Computes an internal hallucination signal by measuring the asymmetry between
NLI scores when the claim is evaluated against its defender vs. critic arguments.

High asymmetry (defender entailment >> critic entailment) → claim likely true.
Low asymmetry or reversed → claim likely hallucinated.
"""

from typing import Dict
from models import nli_model


def compute_asymmetry(claim: str, defender: str, critic: str) -> Dict[str, float]:
    """
    Compute NLI-based asymmetry score for a claim given its two arguments.

    Returns:
        {
          "defender_entailment": float,
          "critic_entailment":   float,
          "asymmetry_score":     float,   # in [-1, 1]; positive = evidence of truth
          "internal_score":      float,   # normalised to [0, 1] for fusion
        }
    """
    defender_nli = nli_model.score(defender, claim)
    critic_nli = nli_model.score(critic, claim)

    defender_ent = defender_nli["entailment"]
    critic_ent = critic_nli["entailment"]

    # Asymmetry: how much more the defender entails the claim than the critic
    asymmetry = defender_ent - critic_ent  # range [-1, 1]

    # Normalise to [0, 1] for downstream fusion
    internal_score = (asymmetry + 1.0) / 2.0

    return {
        "defender_entailment": defender_ent,
        "critic_entailment": critic_ent,
        "asymmetry_score": asymmetry,
        "internal_score": internal_score,
    }


def score_claim(contrastive_result: dict) -> dict:
    """
    Convenience wrapper that accepts the dict from contrastive_generator.generate_arguments
    and returns the asymmetry scores merged into it.
    """
    scores = compute_asymmetry(
        contrastive_result["claim"],
        contrastive_result["defender"],
        contrastive_result["critic"],
    )
    return {**contrastive_result, **scores}

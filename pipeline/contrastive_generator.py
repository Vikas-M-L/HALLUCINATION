"""
Stage 3A — Contrastive Generator
For each claim, generates two opposing arguments:
  - Defender: reasons why the claim is likely true
  - Critic:   reasons why the claim might be a hallucination
"""

from typing import List, Dict
from models import llm_client

_DEFENDER_SYSTEM = (
    "You are a fact-checking assistant in the DEFENDER role. "
    "Your job is to argue why a given factual claim is likely correct. "
    "Only use widely accepted, well-known facts. Do NOT hallucinate or invent supporting details."
)

_CRITIC_SYSTEM = (
    "You are a fact-checking assistant in the CRITIC role. "
    "Your job is to argue why a given factual claim might be incorrect or hallucinated. "
    "Focus on common misconceptions, frequently confused facts, and specific known errors. "
    "Do NOT agree with the claim. Always challenge it."
)

_DEFENDER_PROMPT = """Claim: "{claim}"

Provide a concise argument (2-4 sentences) explaining why this claim is likely factually correct.
Focus on widely known, well-established facts that support it. Do NOT invent or guess any details.
"""

_CRITIC_PROMPT = """Claim: "{claim}"

Provide a concise argument (2-4 sentences) explaining why this claim might be factually incorrect or hallucinated.
Consider: Is there a common misconception here? Are any specific details (names, dates, numbers) potentially wrong?
Always argue AGAINST the claim, even if it seems correct.
"""


def generate_arguments(claim: str) -> Dict[str, str]:
    """
    Generate defender and critic arguments for a single claim.

    Returns:
        {"claim": str, "defender": str, "critic": str}
    """
    defender = llm_client.chat(
        _DEFENDER_PROMPT.format(claim=claim),
        system_prompt=_DEFENDER_SYSTEM,
        max_tokens=256,
    )
    critic = llm_client.chat(
        _CRITIC_PROMPT.format(claim=claim),
        system_prompt=_CRITIC_SYSTEM,
        max_tokens=256,
    )
    return {"claim": claim, "defender": defender, "critic": critic}


def generate_arguments_batch(claims: List[str]) -> List[Dict[str, str]]:
    """Generate arguments for a list of claims."""
    return [generate_arguments(c) for c in claims]

"""
Stage 3A — Contrastive Generator
For each claim, generates two opposing arguments using different LLM providers with fallback:
  - Defender: Groq/llama-3.3-70b (primary) → DeepSeek/deepseek-chat (backup)
  - Critic:   OpenRouter/gemini-2.5-flash (primary) → Gemini API (backup)
"""

from typing import List, Dict
from models import llm_client
import config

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

    Defender: Groq (primary) → DeepSeek (fallback)
    Critic:   OpenRouter (primary) → Gemini (fallback)

    Returns:
        {"claim": str, "defender": str, "critic": str}
    """
    defender = llm_client.chat_with_fallback(
        prompt=_DEFENDER_PROMPT.format(claim=claim),
        primary_provider=config.DEFENDER_PROVIDER,
        primary_model=config.DEFENDER_MODEL,
        fallback_provider=config.DEFENDER_FALLBACK_PROVIDER,
        fallback_model=config.DEFENDER_FALLBACK_MODEL,
        system_prompt=_DEFENDER_SYSTEM,
        max_tokens=256,
    )
    critic = llm_client.chat_with_fallback(
        prompt=_CRITIC_PROMPT.format(claim=claim),
        primary_provider=config.CRITIC_PROVIDER,
        primary_model=config.CRITIC_MODEL,
        fallback_provider=config.CRITIC_FALLBACK_PROVIDER,
        fallback_model=config.CRITIC_FALLBACK_MODEL,
        system_prompt=_CRITIC_SYSTEM,
        max_tokens=256,
    )
    return {"claim": claim, "defender": defender, "critic": critic}


def generate_arguments_batch(claims: List[str]) -> List[Dict[str, str]]:
    """Generate arguments for a list of claims."""
    return [generate_arguments(c) for c in claims]

"""
Stage 1 — Atomic Claim Extractor
Decomposes input text into atomic, independently verifiable factual claims.
"""

import json
import re
from typing import List

from models import llm_client

_SYSTEM_PROMPT = (
    "You are a text decomposition assistant. Your ONLY job is to split text "
    "into atomic factual claims. You must NEVER fact-check, correct, or judge "
    "the claims. Preserve the original meaning and wording exactly."
)

_EXTRACTION_PROMPT = """Decompose the following text into atomic factual claims.

CRITICAL RULES:
- PRESERVE the original wording and meaning exactly. Do NOT correct or rewrite claims.
- Do NOT add information that is not in the original text (no dates, names, or details).
- Do NOT fact-check or evaluate whether claims are true or false.
- Do NOT prefix claims with "This claim is false" or similar judgments.
- Each claim must be a single, standalone factual statement.
- If the text contains only one factual claim, return it as-is in the array.

Text:
{text}

Respond ONLY with a JSON array of strings. Example:
["Claim one.", "Claim two.", "Claim three."]
"""


def extract_claims(text: str) -> List[str]:
    """
    Extract atomic factual claims from input text.
    Returns a list of claim strings.
    """
    prompt = _EXTRACTION_PROMPT.format(text=text.strip())
    raw = llm_client.chat(prompt, system_prompt=_SYSTEM_PROMPT, max_tokens=1024)
    claims = _parse_claims(raw)

    # Validate: if extraction produced no faithful claims, use the original text
    if not claims:
        return [text.strip()]

    # Post-processing: filter out claims that look like fact-check judgments
    filtered = []
    for claim in claims:
        lower = claim.lower().strip()
        # Reject claims that start with meta-commentary about truth/falsity
        if lower.startswith(("this claim is", "this is false", "this is true",
                             "this statement is", "actually,", "in fact,")):
            continue
        filtered.append(claim)

    return filtered if filtered else [text.strip()]


def _parse_claims(raw: str) -> List[str]:
    # Try to extract a JSON array from the response
    match = re.search(r"\[.*?\]", raw, re.DOTALL)
    if match:
        try:
            claims = json.loads(match.group())
            if isinstance(claims, list):
                return [c.strip() for c in claims if isinstance(c, str) and c.strip()]
        except json.JSONDecodeError:
            pass

    # Fallback: split on newlines, strip bullet characters
    lines = raw.splitlines()
    claims = []
    for line in lines:
        line = re.sub(r"^[\s\-\*\d\.]+", "", line).strip()
        if len(line) > 10:
            claims.append(line)
    return claims

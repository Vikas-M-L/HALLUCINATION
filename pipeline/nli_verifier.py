"""
Stage 3B — NLI Verifier
Runs NLI between each retrieved passage and the claim.
Each passage is already sentence-chunked by the retriever, so we score directly
and aggregate the best entailment / contradiction signals.
"""

import re
from typing import List, Dict
from models import nli_model


def _split_sentences(text: str) -> List[str]:
    """Split text into sentences; keep only non-trivial ones."""
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in parts if len(s.strip()) > 20]


def verify(claim: str, passages: List[Dict]) -> Dict:
    """
    Verify a claim against retrieved passages.

    For every passage (already chunked to ~350 chars), run sentence-level NLI
    to find the single sentence that most strongly entails or contradicts the claim.

    Returns:
        max_entailment, max_contradiction, external_score, passage_nli
    """
    if not passages:
        return {
            "max_entailment":    0.0,
            "max_contradiction": 0.0,
            "external_score":    0.5,
            "passage_nli":       [],
        }

    passage_nli = []

    for p in passages:
        sentences = _split_sentences(p["text"])
        if not sentences:
            sentences = [p["text"][:300]]

        best_ent_score   = 0.0
        best_con_score   = 0.0
        best_ent_sent    = ""
        best_con_sent    = ""

        for sent in sentences[:12]:   # cap at 12 sentences per passage
            nli = nli_model.score(sent, claim)
            if nli["entailment"] > best_ent_score:
                best_ent_score = nli["entailment"]
                best_ent_sent  = sent
            if nli["contradiction"] > best_con_score:
                best_con_score = nli["contradiction"]
                best_con_sent  = sent

        passage_nli.append({
            "text_snippet":          p["text"][:200],
            "best_entailing_sent":   best_ent_sent,
            "best_contradicting_sent": best_con_sent,
            "source":                p.get("source", ""),
            "url":                   p.get("url", ""),
            "combined_weight":       p.get("combined_weight", 1.0),
            "entailment":            round(best_ent_score, 4),
            "contradiction":         round(best_con_score, 4),
            "neutral":               round(max(0.0, 1 - best_ent_score - best_con_score), 4),
        })

    # Weighted aggregate across passages
    total_w      = sum(r["combined_weight"] for r in passage_nli) or 1.0
    weighted_ent = sum(r["entailment"]    * r["combined_weight"] for r in passage_nli) / total_w
    weighted_con = sum(r["contradiction"] * r["combined_weight"] for r in passage_nli) / total_w

    max_ent   = max(r["entailment"]    for r in passage_nli)
    max_con   = max(r["contradiction"] for r in passage_nli)

    # external_score in [0,1]:  1 = strong support, 0 = strong contradiction
    # Heavily weight max signals so a single strong sentence dominates
    alpha         = 0.75  # weight on max vs weighted average
    ent_signal    = alpha * max_ent   + (1 - alpha) * weighted_ent
    con_signal    = alpha * max_con   + (1 - alpha) * weighted_con
    # Amplify strong signals symmetrically
    if max_ent > 0.5:
        ent_signal = min(1.0, ent_signal * 1.3)
    if max_con > 0.5:
        con_signal = min(1.0, con_signal * 1.3)
    external_score = (ent_signal - con_signal + 1.0) / 2.0

    return {
        "max_entailment":        round(max_ent, 4),
        "max_contradiction":     round(max_con, 4),
        "weighted_entailment":   round(weighted_ent, 4),
        "weighted_contradiction":round(weighted_con, 4),
        "external_score":        round(external_score, 4),
        "passage_nli":           passage_nli,
    }

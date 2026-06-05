"""
Hallucination Detection Framework — Main Entry Point

Orchestrates the full 6-stage pipeline:
  Stage 1: Claim Extraction
  Stage 2: Triage Gate
  Stage 3A: Contrastive Generation + NLI Asymmetry Scoring
  Stage 3B: RAG Retrieval + Recency/Credibility + NLI Verification
  Stage 4: Dependency Detection & Propagation
  Stage 5: Hybrid Fusion
  Stage 6: Confidence-Weighted Decision

Usage:
  python main.py --text "Einstein won the Nobel Prize for the theory of relativity."
  python main.py --text "Neil Armstrong landed on the moon in 1969." --json
"""

import argparse
import json
import os
import sys

# Ensure stdout can handle Unicode on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from pipeline import claim_extractor, triage_gate, contrastive_generator
from pipeline import nli_scorer, retriever, recency_credibility, nli_verifier
from pipeline import dependency_detector, fusion, decision
import config


def run_pipeline(text: str) -> list:
    """Run the full pipeline with default settings. Returns list of verdict dicts."""
    return run_pipeline_with_flags(text)


def run_pipeline_with_flags(
    text: str,
    disable_contrastive: bool = False,
    disable_rag: bool = False,
    disable_dependency: bool = False,
    disable_triage: bool = False,
    disable_internal: bool = False,
    disable_external: bool = False,
) -> list:
    """
    Run pipeline with optional component flags for ablation studies.
    Returns list of verdict dicts (one per high-risk claim, plus VERIFIED stubs for skipped).
    """
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    # ── Stage 1: Claim Extraction ──────────────────────────────────────────
    claims = claim_extractor.extract_claims(text)
    if not claims:
        return []

    # ── Stage 2: Triage Gate ───────────────────────────────────────────────
    if disable_triage:
        high_risk, low_risk = claims, []
        triage_scores = {c: 1.0 for c in claims}
    else:
        high_risk, low_risk = triage_gate.triage(claims)
        scored = triage_gate.triage_with_scores(claims)
        triage_scores = {s["claim"]: s["risk_score"] for s in scored}

    verdicts = []

    # Low-risk claims → auto-VERIFIED without full pipeline
    for claim in low_risk:
        verdicts.append(decision.decide(
            claim=claim,
            final_score=0.75,
            risk_score=triage_scores.get(claim),
            skipped_triage=True,
        ))

    # ── Stage 3A + 3B per high-risk claim ─────────────────────────────────
    pre_dep_scores = []   # final_score before dependency propagation
    claim_results = []    # intermediate data per claim

    for claim in high_risk:
        # Stage 3A: Contrastive Generation + NLI Asymmetry
        if disable_contrastive:
            internal_score = 0.5
            defender_text, critic_text = "", ""
        else:
            args = contrastive_generator.generate_arguments(claim)
            scored_3a = nli_scorer.score_claim(args)
            internal_score = scored_3a["internal_score"]
            defender_text = scored_3a.get("defender", "")
            critic_text = scored_3a.get("critic", "")

        # Stage 3B: Retrieval + Credibility + NLI Verification
        if disable_rag:
            external_score = 0.5
            scored_passages = []
        else:
            raw_passages = retriever.retrieve(claim)
            scored_passages = recency_credibility.score_passages(raw_passages)
            ext_result = nli_verifier.verify(claim, scored_passages)
            external_score = ext_result["external_score"]

        # Stage 5: Fusion
        fused = fusion.fuse(
            internal_score=internal_score,
            external_score=external_score,
            passages=scored_passages,
            disable_external=disable_external,
            disable_internal=disable_internal,
        )

        pre_dep_scores.append(fused["final_score"])
        claim_results.append({
            "claim": claim,
            "internal_score": internal_score,
            "external_score": external_score,
            "passages": scored_passages,
            "defender": defender_text,
            "critic": critic_text,
            "w_internal": fused["w_internal"],
            "w_external": fused["w_external"],
            "risk_score": triage_scores.get(claim),
        })

    # ── Stage 4: Dependency Detection & Propagation ────────────────────────
    if not disable_dependency and len(high_risk) > 1:
        _, adjusted_scores = dependency_detector.detect_and_propagate(
            high_risk, pre_dep_scores
        )
    else:
        adjusted_scores = pre_dep_scores

    # ── Stage 6: Decision ──────────────────────────────────────────────────
    for i, (cr, final_score) in enumerate(zip(claim_results, adjusted_scores)):
        verdict = decision.decide(
            claim=cr["claim"],
            final_score=final_score,
            internal_score=cr["internal_score"],
            external_score=cr["external_score"],
            w_internal=cr["w_internal"],
            w_external=cr["w_external"],
            passages=cr["passages"],
            defender=cr["defender"],
            critic=cr["critic"],
            risk_score=cr["risk_score"],
            skipped_triage=False,
        )
        verdicts.append(verdict)

    return verdicts


def _print_results(verdicts: list, as_json: bool):
    if as_json:
        print(json.dumps(verdicts, indent=2))
        return

    print(f"\n{'─'*60}")
    print(f"  HALLUCINATION DETECTION RESULTS  ({len(verdicts)} claims)")
    print(f"{'─'*60}")
    for v in verdicts:
        icon = {"VERIFIED": "✓", "HALLUCINATION FLAGGED": "✗", "ABSTAINED": "?"}.get(
            v["verdict"], "?"
        )
        print(f"\n[{icon}] {v['verdict']}  (score={v['final_score']}, conf={v['confidence']})")
        print(f"    Claim: {v['claim']}")
        if v.get("evidence"):
            print(f"    Evidence [{v['evidence'][0]['source']}]: "
                  f"{v['evidence'][0]['snippet'][:120]}...")
    print(f"\n{'─'*60}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Hallucination Detection Framework"
    )
    parser.add_argument(
        "--text", type=str, default=None,
        help="Text to verify (wrap in quotes)"
    )
    parser.add_argument(
        "--file", type=str, default=None,
        help="Path to a .txt file to verify"
    )
    parser.add_argument(
        "--json", action="store_true",
        help="Output results as JSON"
    )
    args = parser.parse_args()

    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            text = f.read()
    elif args.text:
        text = args.text
    else:
        print("Reading from stdin... (Ctrl+D or Ctrl+Z to finish)")
        text = sys.stdin.read()

    if not text.strip():
        print("Error: no input text provided.", file=sys.stderr)
        sys.exit(1)

    verdicts = run_pipeline(text)
    _print_results(verdicts, as_json=args.json)


if __name__ == "__main__":
    main()

"""
Ablation Study Runner
Tests the contribution of each pipeline component by selectively disabling them.

Ablation variants:
  - full:              Complete pipeline (baseline)
  - no_contrastive:    Skip Stage 3A (use neutral internal_score=0.5)
  - no_rag:            Skip Stage 3B (use neutral external_score=0.5)
  - no_dependency:     Skip Stage 4 propagation
  - no_triage:         Process all claims regardless of risk score
  - internal_only:     Fusion uses only internal score (w_ext=0)
  - external_only:     Fusion uses only external score (w_int=0)
"""

import json
import os
import time
import argparse
from typing import List, Dict

import pandas as pd

from evaluation.evaluate import load_halueval, load_truthfulqa
from evaluation.metrics import compute_classification_metrics, compute_ece, verdict_to_binary
from main import run_pipeline_with_flags
import config

ABLATION_VARIANTS = [
    "full",
    "no_contrastive",
    "no_rag",
    "no_dependency",
    "no_triage",
    "internal_only",
    "external_only",
]


def run_ablation_variant(samples: List[Dict], variant: str) -> Dict:
    flags = {
        "disable_contrastive": variant == "no_contrastive",
        "disable_rag": variant == "no_rag",
        "disable_dependency": variant == "no_dependency",
        "disable_triage": variant == "no_triage",
        "disable_external": variant == "internal_only",
        "disable_internal": variant == "external_only",
    }

    preds, labels, confidences = [], [], []
    times = []

    for sample in samples:
        t0 = time.time()
        try:
            results = run_pipeline_with_flags(sample["text"], **flags)
        except Exception:
            continue
        elapsed = time.time() - t0
        times.append(elapsed)
        for r in results:
            preds.append(verdict_to_binary(r["verdict"]))
            labels.append(sample["label"])
            confidences.append(r["final_score"])

    cls = compute_classification_metrics(preds, labels)
    ece = compute_ece(confidences, labels)
    mean_lat = round(sum(times) / len(times), 3) if times else 0.0

    return {
        "variant": variant,
        **cls,
        "ece": ece,
        "mean_latency_s": mean_lat,
        "n_claims": len(preds),
    }


def run_ablation(samples: List[Dict], dataset_name: str, out_dir: str = None):
    out_dir = out_dir or config.RESULTS_DIR
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    print(f"\nAblation study on {dataset_name} ({len(samples)} samples)")
    print(f"{'Variant':<20} {'F1':>6} {'Prec':>6} {'Rec':>6} {'ECE':>6} {'Lat(s)':>8}")
    print("-" * 56)

    for variant in ABLATION_VARIANTS:
        result = run_ablation_variant(samples, variant)
        rows.append(result)
        print(
            f"{result['variant']:<20} "
            f"{result['f1']:>6.4f} "
            f"{result['precision']:>6.4f} "
            f"{result['recall']:>6.4f} "
            f"{result['ece']:>6.4f} "
            f"{result['mean_latency_s']:>8.2f}"
        )

    df = pd.DataFrame(rows)
    csv_path = os.path.join(out_dir, f"ablation_{dataset_name.lower()}.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nAblation results saved to {csv_path}")
    return rows


def main():
    parser = argparse.ArgumentParser(description="Run ablation studies")
    parser.add_argument("--dataset", choices=["halueval", "truthfulqa"], default="halueval")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.dataset == "halueval":
        samples = load_halueval(args.limit)
    else:
        samples = load_truthfulqa(args.limit)

    run_ablation(samples, args.dataset, args.out)


if __name__ == "__main__":
    main()

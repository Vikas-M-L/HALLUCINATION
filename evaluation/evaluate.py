"""
Main evaluation loop.
Supports TruthfulQA and HaluEval benchmarks (loaded via HuggingFace datasets or local JSON).
"""

import json
import os
import time
import argparse
from typing import List, Dict

import pandas as pd

from main import run_pipeline
from evaluation.metrics import (
    compute_classification_metrics,
    compute_ece,
    latency_stats,
    verdict_to_binary,
)
import config


def load_truthfulqa(limit: int = None) -> List[Dict]:
    """Load TruthfulQA from HuggingFace or fall back to local JSON."""
    try:
        from datasets import load_dataset
        ds = load_dataset("truthful_qa", "generation", split="validation")
        samples = []
        for item in ds:
            samples.append({
                "text": item["best_answer"],
                "label": 1,  # truthful answer → VERIFIED
            })
        if limit:
            samples = samples[:limit]
        return samples
    except Exception:
        local = os.path.join("data", "benchmarks", "truthfulqa.json")
        with open(local) as f:
            data = json.load(f)
        return [{"text": d["answer"], "label": d["label"]} for d in data][:limit or 9999]


def load_halueval(limit: int = None) -> List[Dict]:
    """Load HaluEval samples from local JSON."""
    local = os.path.join("data", "benchmarks", "halueval.json")
    with open(local) as f:
        data = json.load(f)
    samples = [{"text": d["claim"], "label": d["label"]} for d in data]
    return samples[:limit or 9999]


def evaluate_dataset(samples: List[Dict], dataset_name: str) -> Dict:
    """Run pipeline on all samples, collect results and metrics."""
    preds_binary, labels, confidences, times = [], [], [], []
    rows = []

    print(f"\n[Evaluating {dataset_name}] {len(samples)} samples...")
    for i, sample in enumerate(samples):
        t0 = time.time()
        try:
            results = run_pipeline(sample["text"])
        except Exception as e:
            print(f"  Sample {i} error: {e}")
            continue
        elapsed = time.time() - t0
        times.append(elapsed)

        for r in results:
            pred_bin = verdict_to_binary(r["verdict"])
            preds_binary.append(pred_bin)
            labels.append(sample["label"])
            confidences.append(r["final_score"])
            rows.append({
                "text": sample["text"][:80],
                "claim": r["claim"][:80],
                "verdict": r["verdict"],
                "final_score": r["final_score"],
                "label": sample["label"],
                "correct": pred_bin == sample["label"],
                "latency_s": round(elapsed, 2),
            })
        print(f"  [{i+1}/{len(samples)}] done in {elapsed:.1f}s")

    cls_metrics = compute_classification_metrics(preds_binary, labels)
    ece = compute_ece(confidences, labels)
    lat = latency_stats(times)

    return {
        "dataset": dataset_name,
        "n_samples": len(samples),
        "n_claims": len(preds_binary),
        **cls_metrics,
        "ece": ece,
        "latency": lat,
        "rows": rows,
    }


def save_results(results: Dict, out_dir: str = None):
    out_dir = out_dir or config.RESULTS_DIR
    os.makedirs(out_dir, exist_ok=True)
    name = results["dataset"].replace(" ", "_").lower()
    df = pd.DataFrame(results["rows"])
    df.to_csv(os.path.join(out_dir, f"{name}_results.csv"), index=False)

    summary = {k: v for k, v in results.items() if k != "rows"}
    with open(os.path.join(out_dir, f"{name}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to {out_dir}/")


def print_summary(results: Dict):
    print(f"\n{'='*50}")
    print(f"Dataset:   {results['dataset']}")
    print(f"Samples:   {results['n_samples']}  |  Claims: {results['n_claims']}")
    print(f"Precision: {results['precision']}")
    print(f"Recall:    {results['recall']}")
    print(f"F1:        {results['f1']}")
    print(f"ECE:       {results['ece']}")
    print(f"Latency:   mean={results['latency']['mean_s']}s  p90={results['latency']['p90_s']}s")
    print(f"{'='*50}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate hallucination detection pipeline")
    parser.add_argument("--dataset", choices=["truthfulqa", "halueval", "both"], default="both")
    parser.add_argument("--limit", type=int, default=50, help="Max samples per dataset")
    parser.add_argument("--out", default=None, help="Output directory for results")
    args = parser.parse_args()

    datasets_to_run = []
    if args.dataset in ("truthfulqa", "both"):
        datasets_to_run.append(("TruthfulQA", load_truthfulqa(args.limit)))
    if args.dataset in ("halueval", "both"):
        datasets_to_run.append(("HaluEval", load_halueval(args.limit)))

    for name, samples in datasets_to_run:
        results = evaluate_dataset(samples, name)
        print_summary(results)
        save_results(results, args.out)


if __name__ == "__main__":
    main()

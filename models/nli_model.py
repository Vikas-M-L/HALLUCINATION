"""
NLI Model — facebook/bart-large-mnli
Uses the tokenizer + model directly for proper premise → hypothesis NLI.
Label order for BART-MNLI: 0=contradiction, 1=neutral, 2=entailment
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import config

_tokenizer = None
_model = None


def _load_model():
    global _tokenizer, _model
    if _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(config.NLI_MODEL_NAME)
        _model = AutoModelForSequenceClassification.from_pretrained(config.NLI_MODEL_NAME)
        _model.eval()


def score(premise: str, hypothesis: str) -> dict:
    """
    Run NLI between premise and hypothesis.
    Returns dict: { entailment, neutral, contradiction } as float probabilities.

    BART-MNLI label map: 0=contradiction, 1=neutral, 2=entailment
    """
    _load_model()

    # Truncate to avoid token limit issues
    premise    = premise[:1000]
    hypothesis = hypothesis[:500]

    inputs = _tokenizer(
        premise,
        hypothesis,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=True,
    )

    with torch.no_grad():
        logits = _model(**inputs).logits

    probs = torch.softmax(logits, dim=-1)[0].tolist()

    return {
        "contradiction": round(probs[0], 4),
        "neutral":       round(probs[1], 4),
        "entailment":    round(probs[2], 4),
    }


def entailment_score(premise: str, hypothesis: str) -> float:
    """Convenience: return only the entailment probability."""
    return score(premise, hypothesis)["entailment"]

"""
Stage 4 — Dependency Detector
Uses spaCy to detect entity overlap between claims and groups related ones.
If one claim in a group is hallucinated, the signal propagates to related claims.
"""

from typing import List, Dict, Set, Tuple
import spacy
import config

_nlp = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        try:
            _nlp = spacy.load(config.SPACY_MODEL)
        except OSError:
            raise OSError(
                f"spaCy model '{config.SPACY_MODEL}' not found. "
                f"Run: python -m spacy download {config.SPACY_MODEL}"
            )
    return _nlp


def _extract_entities(text: str) -> Set[str]:
    nlp = _get_nlp()
    doc = nlp(text)
    return {ent.text.lower() for ent in doc.ents}


def _entity_overlap(entities_a: Set[str], entities_b: Set[str]) -> float:
    if not entities_a or not entities_b:
        return 0.0
    intersection = entities_a & entities_b
    union = entities_a | entities_b
    return len(intersection) / len(union)


def build_dependency_graph(claims: List[str]) -> List[List[int]]:
    """
    Build a dependency graph over claims.
    Returns adjacency list: graph[i] = list of claim indices related to claim i.
    """
    entities = [_extract_entities(c) for c in claims]
    n = len(claims)
    graph = [[] for _ in range(n)]
    threshold = config.DEPENDENCY_ENTITY_OVERLAP_THRESHOLD
    for i in range(n):
        for j in range(i + 1, n):
            overlap = _entity_overlap(entities[i], entities[j])
            if overlap >= threshold:
                graph[i].append(j)
                graph[j].append(i)
    return graph


def propagate_hallucination(
    claims: List[str],
    scores: List[float],
    graph: List[List[int]],
    propagation_weight: float = 0.3,
) -> List[float]:
    """
    Propagate hallucination signals through the dependency graph.
    If a claim is hallucinated (low score), neighbouring claims get their
    scores slightly penalised.

    Args:
        claims:             list of claim strings (for reference)
        scores:             list of final_score floats (one per claim, same order)
        graph:              adjacency list from build_dependency_graph
        propagation_weight: how much a neighbour's score is penalised

    Returns:
        adjusted_scores list
    """
    adjusted = list(scores)
    for i, neighbours in enumerate(graph):
        if not neighbours:
            continue
        neighbour_scores = [scores[j] for j in neighbours]
        avg_neighbour = sum(neighbour_scores) / len(neighbour_scores)
        # Only penalise when neighbours are actually suspicious (< 0.5)
        if avg_neighbour < 0.5:
            penalty = (0.5 - avg_neighbour) * propagation_weight
            adjusted[i] = max(0.0, scores[i] - penalty)
    return adjusted


def detect_and_propagate(
    claims: List[str], scores: List[float]
) -> Tuple[List[List[int]], List[float]]:
    """
    Full Stage 4 pipeline: build graph, propagate, return (graph, adjusted_scores).
    """
    graph = build_dependency_graph(claims)
    adjusted = propagate_hallucination(claims, scores, graph)
    return graph, adjusted

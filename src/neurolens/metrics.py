"""Small, dependency-free metrics for the NeuroLens evaluation set.

These are deliberately simple. Final answer correctness and citation support
should be judged by a human/expert; the functions here make the retrieval and
abstention parts reproducible.
"""

from __future__ import annotations

from typing import List, Sequence, Set


def _unique_ordered(items: Sequence[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def recall_at_k(retrieved_ids: Sequence[str], gold_ids: Sequence[str], k: int) -> float:
    """1.0 if at least one gold figure is in the top-k, else 0.0."""
    if k <= 0 or not gold_ids:
        return 0.0
    return 1.0 if set(retrieved_ids[:k]) & set(gold_ids) else 0.0


def mean_recall_at_k(
    retrieved_ids: Sequence[Sequence[str]], gold_ids: Sequence[Sequence[str]], k: int
) -> float:
    if not retrieved_ids:
        return 0.0
    scores = [
        recall_at_k(retrieved, gold, k)
        for retrieved, gold in zip(retrieved_ids, gold_ids)
    ]
    return sum(scores) / len(scores)


def citation_precision(cited_ids: Sequence[str], gold_ids: Sequence[str]) -> float:
    """Fraction of cited figures that are in the gold set."""
    cited = _unique_ordered(cited_ids)
    if not cited:
        return 0.0
    return len(set(cited) & set(gold_ids)) / len(cited)


def citation_recall(cited_ids: Sequence[str], gold_ids: Sequence[str]) -> float:
    """Fraction of gold figures that were cited."""
    gold = _unique_ordered(gold_ids)
    if not gold:
        return 0.0
    return len(set(cited_ids) & set(gold)) / len(gold)


def abstention_accuracy(pred_refused: Sequence[bool], gold_unanswerable: Sequence[bool]) -> float:
    """Accuracy of the decision to refuse / not refuse.

    ``gold_unanswerable`` is True for questions that should be refused.
    """
    if not pred_refused:
        return 0.0
    if len(pred_refused) != len(gold_unanswerable):
        raise ValueError("pred_refused and gold_unanswerable must have the same length")
    correct = sum(1 for pred, gold in zip(pred_refused, gold_unanswerable) if pred == gold)
    return correct / len(pred_refused)


def citation_support_rate(
    supported: Sequence[bool],
) -> float:
    """Human-rated fraction of citations that actually support the claim."""
    if not supported:
        return 0.0
    return sum(1 for item in supported if item) / len(supported)

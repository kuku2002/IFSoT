"""AUROC, AUPRC, and the term-count macro average."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def auroc_auprc(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, float]:
    return float(roc_auc_score(y_true, y_score)), float(
        average_precision_score(y_true, y_score)
    )


def average_ranks_desc(scores: np.ndarray) -> np.ndarray:
    """1-based ranks, highest score first. Ties share the mean of occupied slots."""
    scores = np.asarray(scores, dtype=float)
    n = int(scores.size)
    order = np.argsort(-scores, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i + 1
        value = scores[order[i]]
        while j < n and scores[order[j]] == value:
            j += 1
        ranks[order[i:j]] = 0.5 * ((i + 1) + j)
        i = j
    return ranks


def expected_topk_hits(scores: np.ndarray, query_mask: np.ndarray, k: int) -> float:
    """Expected query hits in top-k if ties are broken uniformly at random."""
    scores = np.asarray(scores, dtype=float)
    query_mask = np.asarray(query_mask, dtype=bool)
    k = int(k)
    hits = 0.0
    for score in scores[query_mask]:
        n_better = int(np.sum(scores > score))
        n_tie = int(np.sum(scores == score))
        remaining = k - n_better
        if remaining <= 0:
            prob = 0.0
        elif remaining >= n_tie:
            prob = 1.0
        else:
            prob = remaining / n_tie
        hits += prob
    return float(hits)


def mean_std(values: Sequence[float]) -> Tuple[float, float]:
    array = np.asarray(values, dtype=float)
    if array.size < 2:
        raise ValueError("mean_std needs at least two values")
    return float(array.mean()), float(array.std(ddof=1))


def population_std(values: Sequence[float]) -> float:
    array = np.asarray(values, dtype=float)
    if array.size < 1:
        raise ValueError("population_std needs at least one value")
    return float(array.std(ddof=0))


def macro_by_term_count(
    labels: np.ndarray,
    scores: np.ndarray,
    term_counts: np.ndarray,
    min_bin_size: int = 8,
) -> Dict[str, float]:
    """Unweighted mean over genes grouped by how many GO terms they have.

    A group is kept when it has at least ``min_bin_size`` genes and both classes.
    """
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    term_counts = np.asarray(term_counts)
    if not (len(labels) == len(scores) == len(term_counts)):
        raise ValueError("labels, scores, and term_counts must have the same length")
    aurocs = []
    auprcs = []
    for count in np.unique(term_counts):
        chosen = term_counts == count
        y = labels[chosen]
        score = scores[chosen]
        if y.size < min_bin_size or np.unique(y).size < 2:
            continue
        aurocs.append(float(roc_auc_score(y, score)))
        auprcs.append(float(average_precision_score(y, score)))
    if not aurocs:
        return {
            "n_bins_valid": 0,
            "macro_auroc": float("nan"),
            "macro_auprc": float("nan"),
        }
    return {
        "n_bins_valid": len(aurocs),
        "macro_auroc": float(np.mean(aurocs)),
        "macro_auprc": float(np.mean(auprcs)),
    }


def pair_weighted_by_term_count(
    labels: np.ndarray,
    scores: np.ndarray,
    term_counts: np.ndarray,
    min_bin_size: int = 8,
) -> Dict[str, float]:
    """Within-count AUROC with each positive–negative pair weighted equally.

    Bin *k* contributes ``n_{+,k} n_{-,k}`` pairs. The result is still
    within-count (no cross-bin pairs), but large bins weigh more than in the
    unweighted macro. The same bins as ``macro_by_term_count`` are kept.
    """
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    term_counts = np.asarray(term_counts)
    if not (len(labels) == len(scores) == len(term_counts)):
        raise ValueError("labels, scores, and term_counts must have the same length")
    weighted = 0.0
    n_pairs = 0.0
    n_bins = 0
    for count in np.unique(term_counts):
        chosen = term_counts == count
        y = labels[chosen]
        score = scores[chosen]
        if y.size < min_bin_size or np.unique(y).size < 2:
            continue
        n_pos = int((y > 0.5).sum())
        n_neg = int((y <= 0.5).sum())
        weight = n_pos * n_neg
        if weight == 0:
            continue
        weighted += weight * float(roc_auc_score(y, score))
        n_pairs += weight
        n_bins += 1
    if n_pairs == 0:
        return {"n_bins_valid": 0, "n_pairs": 0, "pair_auroc": float("nan")}
    return {
        "n_bins_valid": n_bins,
        "n_pairs": int(n_pairs),
        "pair_auroc": float(weighted / n_pairs),
    }

"""Evaluation metrics and validation-driven threshold search.

The Kaggle target is a binary {0,1} recommendation, and the leaderboard metric
is most likely F1. Models produce *continuous* scores, so we (a) report
threshold-free ranking metrics (ROC-AUC, PR-AUC) and (b) search the score
threshold on validation that maximizes the chosen metric (default F1). That
tuned threshold is then reused at submission time.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class ThresholdResult:
    threshold: float
    metric: str
    value: float


def ranking_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Threshold-free metrics that only depend on the score ordering."""
    out: dict[str, float] = {}
    try:
        out["roc_auc"] = float(roc_auc_score(y_true, scores))
    except ValueError:
        out["roc_auc"] = float("nan")
    try:
        out["pr_auc"] = float(average_precision_score(y_true, scores))
    except ValueError:
        out["pr_auc"] = float("nan")
    return out


def thresholded_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (scores >= threshold).astype(np.int64)
    return {
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
    }


def _best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> ThresholdResult:
    """Vectorized exact F1-maximizing threshold via a single sort + cumsum.

    Sorting the scores descending and walking the cut points lets us compute the
    F1 at every possible threshold in O(n log n) instead of O(n * candidates).
    """
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    total_pos = y.sum()
    if total_pos == 0:
        return ThresholdResult(threshold=float(s.max()) + 1.0, metric="f1", value=0.0)

    order = np.argsort(-s, kind="stable")
    s_sorted = s[order]
    y_sorted = y[order]
    cum_tp = np.cumsum(y_sorted)              # TP if we predict the top-k positive
    k = np.arange(1, len(s) + 1)              # number predicted positive
    precision = cum_tp / k
    recall = cum_tp / total_pos
    denom = precision + recall
    f1 = np.where(denom > 0, 2 * precision * recall / denom, 0.0)

    # Only cut at distinct-value boundaries: a ``>=`` threshold includes an entire
    # block of tied scores, so candidate cuts must land at the end of each block.
    valid = np.ones(len(s), dtype=bool)
    valid[:-1] = s_sorted[:-1] != s_sorted[1:]
    f1_valid = np.where(valid, f1, -1.0)

    best_i = int(np.argmax(f1_valid))
    thr_score = float(s_sorted[best_i])
    return ThresholdResult(threshold=thr_score, metric="f1", value=float(f1[best_i]))


def best_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    metric: str = "f1",
    num_candidates: int = 200,
) -> ThresholdResult:
    """Find the threshold maximizing ``metric`` on the supplied scores."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=np.float64)

    lo, hi = scores.min(), scores.max()
    if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
        return ThresholdResult(threshold=float(lo), metric=metric, value=0.0)

    if metric == "f1":
        return _best_f1_threshold(y_true, scores)

    if metric != "accuracy":
        raise ValueError(f"unsupported metric for threshold search: {metric}")

    qs = np.linspace(0.0, 1.0, num_candidates)
    candidates = np.unique(np.quantile(scores, qs))
    best_val, best_thr = -1.0, float(candidates[0])
    for t in candidates:
        v = float(accuracy_score(y_true, (scores >= t).astype(np.int64)))
        if v > best_val:
            best_val, best_thr = v, float(t)
    return ThresholdResult(threshold=best_thr, metric=metric, value=best_val)


def evaluate(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float | None = None,
    tune_metric: str = "f1",
) -> tuple[dict[str, float], ThresholdResult]:
    """Return a full metric dict plus the (tuned or supplied) threshold result."""
    if threshold is None:
        thr = best_threshold(y_true, scores, metric=tune_metric)
    else:
        thr = ThresholdResult(
            threshold=threshold,
            metric=tune_metric,
            value=thresholded_metrics(y_true, scores, threshold)[tune_metric],
        )
    metrics = ranking_metrics(y_true, scores)
    metrics.update(thresholded_metrics(y_true, scores, thr.threshold))
    metrics["threshold"] = thr.threshold
    return metrics, thr

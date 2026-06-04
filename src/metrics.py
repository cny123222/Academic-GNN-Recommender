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
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
    }


def _best_macro_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> ThresholdResult:
    """Vectorized exact macro-F1-maximizing threshold (one sort + cumsum).

    The leaderboard metric is macro-F1 on a balanced test set, so we maximize the
    mean of the positive- and negative-class F1 directly. Predicting the top-k by
    score positive gives TP=cumsum(y); everything else follows in closed form.
    """
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    n = len(s)
    total_pos = y.sum()
    total_neg = n - total_pos
    if total_pos == 0 or total_neg == 0:
        return ThresholdResult(threshold=float(s.max()) + 1.0, metric="macro_f1", value=0.0)

    order = np.argsort(-s, kind="stable")
    s_sorted = s[order]
    y_sorted = y[order]
    cum_tp = np.cumsum(y_sorted)
    k = np.arange(1, n + 1)
    fp = k - cum_tp
    fn = total_pos - cum_tp
    tn = total_neg - fp
    f1_pos = np.where(2 * cum_tp + fp + fn > 0, 2 * cum_tp / (2 * cum_tp + fp + fn), 0.0)
    f1_neg = np.where(2 * tn + fn + fp > 0, 2 * tn / (2 * tn + fn + fp), 0.0)
    macro = 0.5 * (f1_pos + f1_neg)

    valid = np.ones(n, dtype=bool)
    valid[:-1] = s_sorted[:-1] != s_sorted[1:]
    macro_valid = np.where(valid, macro, -1.0)

    best_i = int(np.argmax(macro_valid))
    return ThresholdResult(
        threshold=float(s_sorted[best_i]), metric="macro_f1", value=float(macro[best_i])
    )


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


def _best_accuracy_threshold(y_true: np.ndarray, scores: np.ndarray) -> ThresholdResult:
    """Vectorized exact accuracy-maximizing threshold via a single sort + cumsum.

    Predicting the top-k highest-scoring items as positive gives
    ``acc(k) = (TP(k) + TN(k)) / n`` where ``TP(k) = cumsum(y)`` and
    ``TN(k) = total_neg - (k - TP(k))``. We also consider k=0 (predict all
    negative). Only distinct-value boundaries are valid cut points because a
    ``>=`` threshold includes a whole block of tied scores.
    """
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    n = len(s)
    total_pos = y.sum()
    total_neg = n - total_pos

    order = np.argsort(-s, kind="stable")
    s_sorted = s[order]
    y_sorted = y[order]
    cum_tp = np.cumsum(y_sorted)               # TP for predicting top-k positive
    k = np.arange(1, n + 1)
    cum_fp = k - cum_tp
    acc = (cum_tp + (total_neg - cum_fp)) / n  # (TP + TN) / n

    valid = np.ones(n, dtype=bool)
    valid[:-1] = s_sorted[:-1] != s_sorted[1:]
    acc_valid = np.where(valid, acc, -1.0)

    best_i = int(np.argmax(acc_valid))
    best_acc = float(acc[best_i])
    best_thr = float(s_sorted[best_i])

    # k=0: predict everything negative -> threshold strictly above the max score.
    acc_none = float(total_neg / n)
    if acc_none > best_acc:
        return ThresholdResult(threshold=float(s_sorted[0]) + 1.0, metric="accuracy", value=acc_none)
    return ThresholdResult(threshold=best_thr, metric="accuracy", value=best_acc)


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
    if metric == "macro_f1":
        return _best_macro_f1_threshold(y_true, scores)
    if metric == "accuracy":
        return _best_accuracy_threshold(y_true, scores)
    raise ValueError(f"unsupported metric for threshold search: {metric}")


def threshold_for_pos_rate(scores: np.ndarray, pos_rate: float) -> float:
    """Threshold that labels (about) the top ``pos_rate`` fraction as positive.

    Used to calibrate the submission to the known test positive ratio: predicting
    the same fraction positive as the true base rate is optimal for accuracy when
    the score ranking is good but the val-tuned threshold does not transfer.
    """
    scores = np.asarray(scores, dtype=np.float64)
    pos_rate = float(min(max(pos_rate, 0.0), 1.0))
    if pos_rate <= 0.0:
        return float(scores.max()) + 1.0
    if pos_rate >= 1.0:
        return float(scores.min())
    return float(np.quantile(scores, 1.0 - pos_rate))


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

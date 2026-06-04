"""Score-level ensembling.

Each component model caches its validation scores (``<name>_val.npy``) and test
scores (``<name>.npy``). We min-max normalize every model to [0,1] (using the
combined val+test range so the same transform applies to both), grid-search a
convex weight combination on validation to maximize F1, tune the final
threshold on validation, and write the fused test submission.
"""
from __future__ import annotations

import itertools

import numpy as np

from . import config
from .logging_utils import log_experiment
from .metrics import best_threshold, evaluate
from .predict import (
    load_scores,
    load_val,
    load_val_labels,
    make_submission_calibrated,
    save_scores,
)


def _normalize(val: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Min-max normalize to [0,1] using the shared val+test range."""
    lo = min(val.min(), test.min())
    hi = max(val.max(), test.max())
    if hi == lo:
        return np.zeros_like(val), np.zeros_like(test)
    return (val - lo) / (hi - lo), (test - lo) / (hi - lo)


def _simplex_weights(n: int, step: float = 0.1) -> list[tuple[float, ...]]:
    """All convex weight vectors of length ``n`` on a grid of ``step``."""
    k = int(round(1.0 / step))
    combos = []
    for parts in itertools.product(range(k + 1), repeat=n):
        if sum(parts) == k:
            combos.append(tuple(p / k for p in parts))
    return combos


def _grid_search_weights(val_mat, val_labels, names, metric, step):
    """Exhaustive simplex grid search (only feasible for few models)."""
    best = {"value": -1.0, "weights": None}
    for w in _simplex_weights(len(names), step=step):
        w_arr = np.asarray(w)
        thr = best_threshold(val_labels, val_mat @ w_arr, metric=metric)
        if thr.value > best["value"]:
            best = {"value": thr.value, "weights": w_arr}
    return best["weights"]


def _greedy_select_weights(val_mat, val_labels, metric, rounds=60):
    """Caruana-style greedy ensemble selection -- scales to many models.

    Start empty; each round, add the single model whose inclusion most improves
    the validation metric of the running *average* of picked models (with
    replacement, so a model can be picked multiple times -> integer weights).
    """
    n_models = val_mat.shape[1]
    counts = np.zeros(n_models, dtype=np.float64)
    running_sum = np.zeros(val_mat.shape[0], dtype=np.float64)
    best_value = -1.0
    best_counts = None
    for _ in range(rounds):
        cur_total = counts.sum()
        round_best = {"value": -1.0, "idx": -1}
        for j in range(n_models):
            blended = (running_sum + val_mat[:, j]) / (cur_total + 1.0)
            v = best_threshold(val_labels, blended, metric=metric).value
            if v > round_best["value"]:
                round_best = {"value": v, "idx": j}
        j = round_best["idx"]
        counts[j] += 1.0
        running_sum += val_mat[:, j]
        if round_best["value"] > best_value:
            best_value = round_best["value"]
            best_counts = counts.copy()
    w = best_counts / best_counts.sum()
    return w


def run_ensemble(args) -> None:
    config.ensure_dirs()
    names = args.models
    metric = getattr(args, "tune_metric", "accuracy")
    method = getattr(args, "method", "auto")
    target_pos_rate = getattr(args, "target_pos_rate", None)
    val_labels = load_val_labels()

    val_mat, test_mat = [], []
    for name in names:
        v, t = _normalize(load_val(name), load_scores(name))
        val_mat.append(v)
        test_mat.append(t)
    val_mat = np.stack(val_mat, axis=1)   # (Nval, M)
    test_mat = np.stack(test_mat, axis=1)  # (Ntest, M)

    if method == "auto":
        method = "grid" if len(names) <= 5 else "greedy"
    print(f"weight search method: {method}  (models={len(names)})")
    if method == "grid":
        w_arr = _grid_search_weights(val_mat, val_labels, names, metric, args.step)
    else:
        w_arr = _greedy_select_weights(val_mat, val_labels, metric,
                                       rounds=getattr(args, "rounds", 60))

    print("component models:", names)
    print(f"best weights ({metric}):", {n: round(float(x), 3) for n, x in zip(names, w_arr)})

    val_blend = val_mat @ w_arr
    metrics, thr = evaluate(val_labels, val_blend, tune_metric=metric)
    print(f"ensemble val: macro_f1={metrics['macro_f1']:.4f} f1={metrics['f1']:.4f} "
          f"acc={metrics['accuracy']:.4f} auc={metrics['roc_auc']:.4f} "
          f"pr_auc={metrics['pr_auc']:.4f} thr={thr.threshold:.3f}")

    test_blend = test_mat @ w_arr
    save_scores("ensemble", test_blend)
    cfg_str = "+".join(f"{n}:{x:.2f}" for n, x in zip(names, w_arr) if x > 0)
    path, stats = make_submission_calibrated(
        test_blend, thr.threshold, name="ensemble", target_pos_rate=target_pos_rate,
    )
    print(f"submission -> {path}  (frac_pos={stats['frac_pred_pos']:.4f})")

    log_experiment({
        "model": "ensemble",
        "config": cfg_str + f"_tune={metric}" + (f"_pr{target_pos_rate}" if target_pos_rate else ""),
        "val_f1": metrics["f1"],
        "val_roc_auc": metrics["roc_auc"],
        "val_pr_auc": metrics["pr_auc"],
        "threshold": thr.threshold,
        "frac_pred_pos": stats["frac_pred_pos"],
        "notes": "weighted score fusion",
    })


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="score-level ensemble")
    p.add_argument("--models", nargs="+", required=True,
                   help="cached score names, e.g. hgnn feature_sim graph_heuristic")
    p.add_argument("--step", type=float, default=0.1)
    p.add_argument("--tune-metric", choices=["accuracy", "f1", "macro_f1"], default="accuracy")
    p.add_argument("--method", choices=["auto", "grid", "greedy"], default="auto")
    p.add_argument("--rounds", type=int, default=60)
    p.add_argument("--target-pos-rate", type=float, default=None)
    run_ensemble(p.parse_args())

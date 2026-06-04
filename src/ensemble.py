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


def run_ensemble(args) -> None:
    config.ensure_dirs()
    names = args.models
    metric = getattr(args, "tune_metric", "accuracy")
    target_pos_rate = getattr(args, "target_pos_rate", None)
    val_labels = load_val_labels()

    val_mat, test_mat = [], []
    for name in names:
        v, t = _normalize(load_val(name), load_scores(name))
        val_mat.append(v)
        test_mat.append(t)
    val_mat = np.stack(val_mat, axis=1)   # (Nval, M)
    test_mat = np.stack(test_mat, axis=1)  # (Ntest, M)

    best = {"value": -1.0}
    for w in _simplex_weights(len(names), step=args.step):
        w_arr = np.asarray(w)
        blended = val_mat @ w_arr
        thr = best_threshold(val_labels, blended, metric=metric)
        if thr.value > best["value"]:
            best = {"value": thr.value, "weights": w_arr, "threshold": thr.threshold}

    w_arr = best["weights"]
    print("component models:", names)
    print(f"best weights ({metric}):", {n: round(float(x), 3) for n, x in zip(names, w_arr)})

    val_blend = val_mat @ w_arr
    metrics, thr = evaluate(val_labels, val_blend, tune_metric=metric)
    print(f"ensemble val: f1={metrics['f1']:.4f} acc={metrics['accuracy']:.4f} "
          f"auc={metrics['roc_auc']:.4f} pr_auc={metrics['pr_auc']:.4f} thr={thr.threshold:.3f}")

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
    p.add_argument("--tune-metric", choices=["accuracy", "f1"], default="accuracy")
    p.add_argument("--target-pos-rate", type=float, default=None)
    run_ensemble(p.parse_args())

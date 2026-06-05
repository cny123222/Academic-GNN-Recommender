"""Non-linear stacking meta-learner over cached base-model scores.

The linear greedy ensemble (``src/ensemble.py``) fuses normalized scores with a
single convex weight vector. A stacker instead learns a *non-linear* combination
of all base signals (HGNN variants + structural / meta-path features + popularity
+ feature-sim + LightGCN). To avoid the optimistic bias of training and scoring
on the same validation rows, the meta-learner is fit with K-fold out-of-fold
(OOF) predictions: every val row is scored by a model that never saw it. The OOF
predictions give an honest macro-F1, and a final model trained on ALL val rows
produces the test prediction.

Usage:
    python run.py stack --models hgnn_s1 hgnn_s5 metapath_cite2 feat_sim_max ... \
        --learner hgb --folds 5 --target-pos-rate 0.47
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from . import config
from .logging_utils import log_experiment
from .metrics import _best_macro_f1_threshold, evaluate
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


def _build_matrices(names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    val_cols, test_cols = [], []
    for name in names:
        v, t = _normalize(load_val(name), load_scores(name))
        val_cols.append(v)
        test_cols.append(t)
    return np.stack(val_cols, axis=1), np.stack(test_cols, axis=1)


def _make_learner(kind: str):
    if kind == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, max_depth=4,
            l2_regularization=1.0, max_leaf_nodes=31,
            early_stopping=True, validation_fraction=0.1,
            random_state=0,
        )
    if kind == "logreg":
        return LogisticRegression(C=1.0, max_iter=2000)
    raise ValueError(f"unknown learner: {kind}")


def run_stack(args) -> None:
    config.ensure_dirs()
    names = args.models
    learner = getattr(args, "learner", "hgb")
    folds = getattr(args, "folds", 5)
    target_pos_rate = getattr(args, "target_pos_rate", None)

    y = load_val_labels()
    val_mat, test_mat = _build_matrices(names)
    print(f"stacking {len(names)} models, learner={learner}, folds={folds}")
    print("models:", names)

    # ---- out-of-fold predictions on validation (honest) -------------------- #
    oof = np.zeros(len(y), dtype=np.float64)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    for tr, te in skf.split(val_mat, y):
        clf = _make_learner(learner)
        clf.fit(val_mat[tr], y[tr])
        oof[te] = clf.predict_proba(val_mat[te])[:, 1]

    thr_res = _best_macro_f1_threshold(y, oof)
    metrics, _ = evaluate(y, oof, threshold=thr_res.threshold, tune_metric="macro_f1")
    print(f"OOF: macro_f1={thr_res.value:.4f} auc={metrics['roc_auc']:.4f} "
          f"pr_auc={metrics['pr_auc']:.4f} f1={metrics['f1']:.4f} "
          f"acc={metrics['accuracy']:.4f} thr={thr_res.threshold:.4f}")

    # ---- final model on ALL val rows -> test predictions ------------------- #
    clf = _make_learner(learner)
    clf.fit(val_mat, y)
    test_scores = clf.predict_proba(test_mat)[:, 1]

    cache = f"stack_{learner}"
    save_scores(cache, test_scores)
    save_scores(f"{cache}__val", oof)  # OOF val scores, comparable across stackers

    path, stats = make_submission_calibrated(
        test_scores, thr_res.threshold, name=cache,
        target_pos_rate=target_pos_rate,
    )
    print(f"submission -> {path}  (frac_pos={stats['frac_pred_pos']:.4f})")

    log_experiment({
        "model": cache,
        "config": f"{learner}_folds{folds}_n{len(names)}"
                  + (f"_pr{target_pos_rate}" if target_pos_rate else ""),
        "val_f1": metrics["f1"],
        "val_roc_auc": metrics["roc_auc"],
        "val_pr_auc": metrics["pr_auc"],
        "threshold": thr_res.threshold,
        "frac_pred_pos": stats["frac_pred_pos"],
        "notes": f"OOF macro_f1={thr_res.value:.4f}",
    })


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="stacking meta-learner over base scores")
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--learner", choices=["hgb", "logreg"], default="hgb")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--target-pos-rate", type=float, default=None)
    run_stack(p.parse_args())

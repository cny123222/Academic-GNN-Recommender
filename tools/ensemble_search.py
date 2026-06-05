"""Honest ensemble model/weight selection with a held-out val half.

We have a single Kaggle submission left, so we must avoid overfitting the weight
search to the same validation rows that score it. This splits val 50/50
(stratified), fits weights + threshold on the FIT half, and reports macro-F1 on
the EVAL half. Run with several candidate model sets to pick the config that
*generalizes*, then refit on the full val for the final submission.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config  # noqa: E402,F401
from src.metrics import _best_macro_f1_threshold, thresholded_metrics
from src.predict import load_scores, load_val, load_val_labels


def _normalize(val, test):
    lo = min(val.min(), test.min())
    hi = max(val.max(), test.max())
    if hi == lo:
        return np.zeros_like(val), np.zeros_like(test)
    return (val - lo) / (hi - lo), (test - lo) / (hi - lo)


def load_matrix(names):
    vmat, tmat = [], []
    for n in names:
        v, t = _normalize(load_val(n), load_scores(n))
        vmat.append(v)
        tmat.append(t)
    return np.stack(vmat, 1), np.stack(tmat, 1)


def greedy_weights(vmat, y, rounds=80):
    n = vmat.shape[1]
    counts = np.zeros(n)
    run = np.zeros(vmat.shape[0])
    best_v, best_c = -1.0, None
    for _ in range(rounds):
        tot = counts.sum()
        rb = (-1.0, -1)
        for j in range(n):
            blend = (run + vmat[:, j]) / (tot + 1.0)
            v = _best_macro_f1_threshold(y, blend).value
            if v > rb[0]:
                rb = (v, j)
        counts[rb[1]] += 1
        run += vmat[:, rb[1]]
        if rb[0] > best_v:
            best_v, best_c = rb[0], counts.copy()
    return best_c / best_c.sum()


def eval_config(names, fit_idx, eval_idx, y, vmat, rounds=80):
    w = greedy_weights(vmat[fit_idx], y[fit_idx], rounds)
    fit_blend = vmat[fit_idx] @ w
    thr = _best_macro_f1_threshold(y[fit_idx], fit_blend).threshold
    eval_blend = vmat[eval_idx] @ w
    m = thresholded_metrics(y[eval_idx], eval_blend, threshold=thr)
    macro = m["macro_f1"]
    fpos = float((eval_blend >= thr).mean())
    return macro, fpos, w


ALL_MODELS = [
    "hgnn_s1", "hgnn_s2", "hgnn_s3", "hgnn_s4", "hgnn_s5",
    "adamic_adar", "resource_allocation", "jaccard", "common_neighbors",
    "metapath_cite2", "pref_attach", "feat_sim_max", "feature_sim",
    "popularity", "lightgcn", "graph_heuristic",
]


def eval_stack_heldout(models, fit_idx, eval_idx, y, vmat):
    """STRICT honest test: fit stacker on fit half, score the untouched eval half.

    More conservative than 5-fold OOF (the eval half is never seen, not even via
    fold rotation), so it exposes any GBDT over-optimism on the val distribution.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression

    results = {}
    learners = {
        "hgb": HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, max_depth=4,
            l2_regularization=1.0, early_stopping=True,
            validation_fraction=0.1, random_state=0),
        "logreg": LogisticRegression(C=1.0, max_iter=2000),
    }
    for kind, clf in learners.items():
        clf.fit(vmat[fit_idx], y[fit_idx])
        ev = clf.predict_proba(vmat[eval_idx])[:, 1]
        thr = _best_macro_f1_threshold(y[fit_idx],
                                       clf.predict_proba(vmat[fit_idx])[:, 1]).threshold
        m = thresholded_metrics(y[eval_idx], ev, threshold=thr)
        fpos = float((ev >= thr).mean())
        results[kind] = (m["macro_f1"], fpos, ev)
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sets", type=str, default="")
    p.add_argument("--rounds", type=int, default=80)
    p.add_argument("--stack", action="store_true",
                   help="also evaluate the stacking meta-learner on the held-out half")
    args = p.parse_args()

    y = load_val_labels()
    rng = np.random.default_rng(0)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    fit_idx = np.concatenate([pos[: len(pos) // 2], neg[: len(neg) // 2]])
    eval_idx = np.concatenate([pos[len(pos) // 2:], neg[len(neg) // 2:]])

    candidate_sets = {
        "hgnn5": ["hgnn_s1", "hgnn_s2", "hgnn_s3", "hgnn_s4", "hgnn_s5"],
        "hgnn5+struct": ["hgnn_s1", "hgnn_s2", "hgnn_s3", "hgnn_s4", "hgnn_s5",
                          "adamic_adar", "resource_allocation", "jaccard"],
        "hgnn5+aa+pop": ["hgnn_s1", "hgnn_s2", "hgnn_s3", "hgnn_s4", "hgnn_s5",
                         "adamic_adar", "popularity"],
        "all": ["hgnn_s1", "hgnn_s2", "hgnn_s3", "hgnn_s4", "hgnn_s5",
                "adamic_adar", "resource_allocation", "jaccard",
                "popularity", "feature_sim"],
        "best3+struct": ["hgnn_s5", "hgnn_s1", "hgnn_s3",
                         "adamic_adar", "resource_allocation"],
        "v3_all": ["hgnn_s1", "hgnn_s2", "hgnn_s3", "hgnn_s4", "hgnn_s5",
                   "adamic_adar", "resource_allocation", "jaccard",
                   "popularity", "feature_sim"],
        "all+newfeats": ["hgnn_s1", "hgnn_s2", "hgnn_s3", "hgnn_s4", "hgnn_s5",
                         "adamic_adar", "resource_allocation", "jaccard",
                         "common_neighbors", "metapath_cite2", "feat_sim_max",
                         "popularity", "feature_sim"],
        "struct_newfeats": ["hgnn_s5", "hgnn_s1", "adamic_adar",
                            "resource_allocation", "metapath_cite2",
                            "feat_sim_max", "popularity"],
        # v3 = best public config (0.92731). Test whether the new JK HGNN helps.
        "v3core": ["hgnn_s1", "hgnn_s3", "hgnn_s5",
                   "resource_allocation", "jaccard", "popularity", "feature_sim"],
        "v3core+s6jk": ["hgnn_s1", "hgnn_s3", "hgnn_s5", "hgnn_s6jk",
                        "resource_allocation", "jaccard", "popularity", "feature_sim"],
        "v3core+s6jk+s2": ["hgnn_s1", "hgnn_s2", "hgnn_s3", "hgnn_s5", "hgnn_s6jk",
                           "resource_allocation", "jaccard", "popularity", "feature_sim"],
        "v3core+jk2": ["hgnn_s1", "hgnn_s3", "hgnn_s5", "hgnn_s6jk", "hgnn_s7jk",
                       "resource_allocation", "jaccard", "popularity", "feature_sim"],
    }
    if args.sets:
        wanted = set(args.sets.split(","))
        candidate_sets = {k: v for k, v in candidate_sets.items() if k in wanted}

    print(f"val n={len(y)} fit={len(fit_idx)} eval={len(eval_idx)}\n")
    best = None
    for name, models in candidate_sets.items():
        vmat, _ = load_matrix(models)
        macro, fpos, w = eval_config(models, fit_idx, eval_idx, y, vmat, args.rounds)
        wstr = {m: round(float(x), 3) for m, x in zip(models, w) if x > 0}
        print(f"[{name:14s}] heldout macro_f1={macro:.4f} frac_pos={fpos:.3f}")
        print(f"                weights={wstr}")
        if best is None or macro > best[0]:
            best = (macro, name, models, w)
        print()

    # For the best config, sweep a FORCED test positive rate on held-out to find
    # the most robust calibration (test is balanced ~0.5).
    _, name, models, w = best
    vmat, _ = load_matrix(models)
    eb = vmat[eval_idx] @ w
    ye = y[eval_idx]
    print(f"=== frac_pos sweep for best set [{name}] on held-out ===")
    for fp in [0.42, 0.44, 0.46, 0.48, 0.50, 0.52]:
        thr = np.quantile(eb, 1.0 - fp)
        m = thresholded_metrics(ye, eb, threshold=thr)
        print(f"  target_pos={fp:.2f} thr={thr:.4f} macro_f1={m['macro_f1']:.4f} "
              f"f1={m['f1']:.4f} acc={m['accuracy']:.4f}")

    if args.stack:
        print(f"\n=== STRICT held-out stacking ({len(ALL_MODELS)} models) ===")
        vmat_all, _ = load_matrix(ALL_MODELS)
        res = eval_stack_heldout(ALL_MODELS, fit_idx, eval_idx, y, vmat_all)
        for kind, (macro, fpos, ev) in res.items():
            print(f"  [{kind:7s}] heldout macro_f1={macro:.4f} frac_pos={fpos:.3f}")
        # frac sweep for hgb stacker on held-out
        ev = res["hgb"][2]
        print("  hgb frac_pos sweep on held-out:")
        for fp in [0.44, 0.46, 0.48, 0.50]:
            thr = np.quantile(ev, 1.0 - fp)
            m = thresholded_metrics(ye, ev, threshold=thr)
            print(f"    target_pos={fp:.2f} macro_f1={m['macro_f1']:.4f}")


if __name__ == "__main__":
    main()

"""Evaluate / ensemble models on the test-matched val_random set.

The val_random analog of tools/ensemble_search.py: it loads every cached
``<name>_valrand.npy`` score, reports each model's macro-F1, runs greedy macro-F1
ensemble selection, and sweeps the positive-rate for calibration. Because
val_random uses random negatives (like the suspected test set), the numbers and
the chosen config here should track the public leaderboard.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config  # noqa: E402
from src.metrics import _best_macro_f1_threshold, ranking_metrics, thresholded_metrics  # noqa: E402
from src.predict import load_val_random, load_val_random_labels  # noqa: E402


def _normalize(x):
    lo, hi = x.min(), x.max()
    return np.zeros_like(x) if hi == lo else (x - lo) / (hi - lo)


def _available(names):
    out = []
    for n in names:
        p = config.SCORE_DIR / f"{n}_valrand.npy"
        if p.exists():
            out.append(n)
    return out


def greedy(vmat, y, rounds=80):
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
    return best_c / best_c.sum(), best_v


CANDIDATES = [
    "common_neighbors", "adamic_adar", "resource_allocation", "jaccard",
    "metapath_cite2", "pref_attach", "feat_sim_max", "feature_sim", "popularity",
    "hgnn_s1", "hgnn_s3", "hgnn_s5", "hgnn_fusion",
]


def _heldout_split(y, seed=0):
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    fit = np.concatenate([pos[: len(pos) // 2], neg[: len(neg) // 2]])
    ev = np.concatenate([pos[len(pos) // 2:], neg[len(neg) // 2:]])
    return fit, ev


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=None,
                   help="explicit model list; default = all available candidates")
    p.add_argument("--rounds", type=int, default=80)
    args = p.parse_args()

    y = load_val_random_labels()
    names = args.models or _available(CANDIDATES)
    print(f"val_random n={len(y)} pos_rate={y.mean():.3f}  models={names}\n")

    cols = {}
    print(f"{'model':22s} {'macro_f1':>9s} {'roc_auc':>9s}")
    print("-" * 42)
    for n in names:
        s = np.asarray(load_val_random(n), dtype=np.float64)
        cols[n] = s
        mf1 = _best_macro_f1_threshold(y, s).value
        auc = ranking_metrics(y, s)["roc_auc"]
        print(f"{n:22s} {mf1:9.4f} {auc:9.4f}")

    vmat = np.stack([_normalize(cols[n]) for n in names], axis=1)
    w, best_v = greedy(vmat, y, args.rounds)
    wstr = {n: round(float(x), 3) for n, x in zip(names, w) if x > 0}
    print(f"\n[in-sample] greedy ensemble macro_f1={best_v:.4f}")
    print(f"weights={wstr}")

    blend = vmat @ w
    print("\nfrac_pos sweep (calibration) on val_random:")
    for fp in [0.44, 0.46, 0.48, 0.50, 0.52]:
        thr = np.quantile(blend, 1.0 - fp)
        m = thresholded_metrics(y, blend, threshold=thr)
        print(f"  target_pos={fp:.2f} thr={thr:.4f} macro_f1={m['macro_f1']:.4f} "
              f"f1={m['f1']:.4f} acc={m['accuracy']:.4f}")

    # ---- HONEST held-out: fit weights + threshold on one half, eval the other ----
    fit, ev = _heldout_split(y)
    print(f"\n=== HONEST held-out (fit n={len(fit)}, eval n={len(ev)}) ===")

    def _eval_blend(weights, label):
        wfit_thr = _best_macro_f1_threshold(y[fit], (vmat[fit] @ weights)).threshold
        eb = vmat[ev] @ weights
        m = thresholded_metrics(y[ev], eb, threshold=wfit_thr)
        fpos = float((eb >= wfit_thr).mean())
        print(f"  {label:32s} eval macro_f1={m['macro_f1']:.4f} frac_pos={fpos:.3f}")

    w_fit, _ = greedy(vmat[fit], y[fit], args.rounds)
    wfit_str = {n: round(float(x), 3) for n, x in zip(names, w_fit) if x > 0}
    _eval_blend(w_fit, "greedy (fit on fit-half)")
    print(f"      weights={wfit_str}")

    # fixed candidate blends for reference
    idx = {n: i for i, n in enumerate(names)}
    if "jaccard" in idx and "metapath_cite2" in idx:
        wjm = np.zeros(len(names)); wjm[idx["jaccard"]] = 0.5; wjm[idx["metapath_cite2"]] = 0.5
        _eval_blend(wjm, "jaccard+metapath_cite2 (0.5/0.5)")
    if "hgnn_fusion" in idx:
        wf = np.zeros(len(names)); wf[idx["hgnn_fusion"]] = 1.0
        _eval_blend(wf, "hgnn_fusion alone")
        if "jaccard" in idx and "metapath_cite2" in idx:
            wmix = np.zeros(len(names))
            wmix[idx["jaccard"]] = 0.33; wmix[idx["metapath_cite2"]] = 0.34
            wmix[idx["hgnn_fusion"]] = 0.33
            _eval_blend(wmix, "jaccard+metapath+fusion")


if __name__ == "__main__":
    main()

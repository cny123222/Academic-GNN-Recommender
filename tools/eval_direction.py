"""Combined honest evaluation of Directions A + B on the test-matched val_random.

For a candidate feature set it:
  1. rebuilds the deterministic val_random split (held-out pos + random negs),
  2. fits each feature on train_pos and scores the val_random pairs,
  3. evaluates two score transforms -- global min-max (the v6 style) and
     per-author min-max (Direction A) -- with an honest held-out greedy blend
     (weights + threshold fit on one half, eval on the other, averaged over seeds).

Everything that helps here on RANDOM negatives should transfer to the leaderboard.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config  # noqa: E402
from src.baselines import BASELINES  # noqa: E402
from src.data import load_raw  # noqa: E402
from src.metrics import _best_macro_f1_threshold, ranking_metrics, thresholded_metrics  # noqa: E402
from src.splits import make_val_random  # noqa: E402

DEFAULT_FEATS = [
    "jaccard", "metapath_cite2", "metapath_aa", "coauthor_cite",
    "adamic_adar", "resource_allocation", "common_neighbors",
]


def _minmax(x):
    lo, hi = x.min(), x.max()
    return np.zeros_like(x) if hi == lo else (x - lo) / (hi - lo)


def _per_author_minmax(scores, authors):
    out = np.array(scores, dtype=np.float64)
    order = np.argsort(authors, kind="stable")
    a_sorted = authors[order]
    boundaries = np.where(np.diff(a_sorted) != 0)[0] + 1
    for g in np.split(order, boundaries):
        s = scores[g]
        lo, hi = s.min(), s.max()
        out[g] = (s - lo) / (hi - lo) if hi > lo else 0.5
    return out


def _heldout_split(y, seed):
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    rng.shuffle(pos); rng.shuffle(neg)
    fit = np.concatenate([pos[: len(pos) // 2], neg[: len(neg) // 2]])
    ev = np.concatenate([pos[len(pos) // 2:], neg[len(neg) // 2:]])
    return fit, ev


def _greedy(vmat, y, rounds=60):
    n = vmat.shape[1]
    counts = np.zeros(n); run = np.zeros(vmat.shape[0])
    best_v, best_c = -1.0, None
    for _ in range(rounds):
        tot = counts.sum(); rb = (-1.0, -1)
        for j in range(n):
            v = _best_macro_f1_threshold(y, (run + vmat[:, j]) / (tot + 1.0)).value
            if v > rb[0]:
                rb = (v, j)
        counts[rb[1]] += 1; run += vmat[:, rb[1]]
        if rb[0] > best_v:
            best_v, best_c = rb[0], counts.copy()
    return best_c / best_c.sum()


def _honest_greedy(vmat, y, names, seeds=(0, 1, 2)):
    vals = []; last_w = None
    for sd in seeds:
        fit, ev = _heldout_split(y, sd)
        w = _greedy(vmat[fit], y[fit]); last_w = w
        thr = _best_macro_f1_threshold(y[fit], vmat[fit] @ w).threshold
        vals.append(thresholded_metrics(y[ev], vmat[ev] @ w, threshold=thr)["macro_f1"])
    wstr = {n: round(float(x), 3) for n, x in zip(names, last_w) if x > 0.005}
    return float(np.mean(vals)), float(np.std(vals)), wstr


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--feats", nargs="+", default=DEFAULT_FEATS)
    args = p.parse_args()

    cfg = config.Config(); config.set_seed(cfg.seed)
    raw = load_raw()
    train_pos, pairs, y = make_val_random(raw, cfg)
    authors = pairs[:, 0]
    print(f"val_random n={len(y)} pos_rate={y.mean():.3f} feats={args.feats}\n")

    raw_cols, pa_cols = {}, {}
    print(f"{'feature':18s} {'mF1':>7s} {'auc':>7s}")
    print("-" * 34)
    for name in args.feats:
        b = BASELINES[name](); b.fit(raw, train_pos)
        s = np.asarray(b.score(pairs), dtype=np.float64)
        raw_cols[name] = _minmax(s)
        pa_cols[name] = _per_author_minmax(s, authors)
        mf1 = _best_macro_f1_threshold(y, s).value
        auc = ranking_metrics(y, s)["roc_auc"]
        print(f"{name:18s} {mf1:7.4f} {auc:7.4f}")

    names = args.feats
    Vraw = np.stack([raw_cols[n] for n in names], axis=1)
    Vpa = np.stack([pa_cols[n] for n in names], axis=1)

    print("\n=== HONEST held-out greedy (avg over 3 seeds) ===")
    mu, sd, w = _honest_greedy(Vraw, y, names)
    print(f"  global min-max     macro_f1={mu:.4f} +-{sd:.4f}  weights={w}")
    mu2, sd2, w2 = _honest_greedy(Vpa, y, names)
    print(f"  per-author min-max macro_f1={mu2:.4f} +-{sd2:.4f}  weights={w2}")

    # reference: the exact v6 blend under both transforms
    idx = {n: i for i, n in enumerate(names)}
    if "jaccard" in idx and "metapath_cite2" in idx:
        wv = np.zeros(len(names)); wv[idx["jaccard"]] = 0.5; wv[idx["metapath_cite2"]] = 0.5
        def _ev(V, lab):
            vv = []
            for sd_ in (0, 1, 2):
                fit, ev = _heldout_split(y, sd_)
                thr = _best_macro_f1_threshold(y[fit], V[fit] @ wv).threshold
                vv.append(thresholded_metrics(y[ev], V[ev] @ wv, threshold=thr)["macro_f1"])
            print(f"  {lab:32s} macro_f1={np.mean(vv):.4f}")
        print("\n  reference v6 blend (jaccard+metapath 0.5/0.5):")
        _ev(Vraw, "global min-max (== v6 0.94998)")
        _ev(Vpa, "per-author min-max")


if __name__ == "__main__":
    main()

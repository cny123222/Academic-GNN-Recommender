"""Test score-fusion transforms (orthogonal to adding features).

Structural metapath scores are heavy-tailed; global min-max is dominated by a few
huge values, which can blur the decision boundary. Rank-aggregation / RRF
(Cormack 2009) fusion is robust to distribution shape. We compare, on val_random
honest held-out, per-feature transforms applied BEFORE the linear blend:
  - minmax       (the v10 baseline)
  - rank         (global rank -> [0,1], i.e. Borda)
  - log1p+minmax (tame the tail, keep shape)
  - rrf          (reciprocal rank fusion, sum 1/(k+rank))

Global transforms over ALL val_random pairs mirror the test pipeline (global
transform over all 2M test pairs, then one global threshold).
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config  # noqa: E402
from src.baselines import BASELINES  # noqa: E402
from src.data import load_raw  # noqa: E402
from src.metrics import _best_macro_f1_threshold, thresholded_metrics  # noqa: E402
from src.splits import make_val_random  # noqa: E402

FEATS = ["jaccard", "metapath_ra", "metapath_cocite"]
W = {"jaccard": 0.2, "metapath_ra": 0.4, "metapath_cocite": 0.4}


def _minmax(x):
    lo, hi = x.min(), x.max()
    return np.zeros_like(x) if hi == lo else (x - lo) / (hi - lo)


def _rank01(x):
    order = np.argsort(np.argsort(x, kind="stable"), kind="stable")
    return order / (len(x) - 1)


def _log_minmax(x):
    return _minmax(np.log1p(np.clip(x, 0, None)))


def _rrf(x, k=60.0):
    # higher score -> better rank (rank 0 best); reciprocal rank fusion term
    order = np.argsort(np.argsort(-x, kind="stable"), kind="stable")
    return 1.0 / (k + order)


TRANSFORMS = {"minmax": _minmax, "rank": _rank01, "log1p+minmax": _log_minmax, "rrf": _rrf}


def _heldout(y, seed):
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    rng.shuffle(pos); rng.shuffle(neg)
    return (np.concatenate([pos[:len(pos)//2], neg[:len(neg)//2]]),
            np.concatenate([pos[len(pos)//2:], neg[len(neg)//2:]]))


def _eval(score, y, seeds=(0, 1, 2, 3, 4)):
    vals = []
    for sd in seeds:
        fit, ev = _heldout(y, sd)
        thr = _best_macro_f1_threshold(y[fit], score[fit]).threshold
        vals.append(thresholded_metrics(y[ev], score[ev], threshold=thr)["macro_f1"])
    return float(np.mean(vals)), float(np.std(vals))


def main():
    cfg = config.Config(); config.set_seed(cfg.seed)
    raw = load_raw()
    train_pos, pairs, y = make_val_random(raw, cfg)
    raws = {}
    for name in FEATS:
        b = BASELINES[name](); b.fit(raw, train_pos)
        raws[name] = np.asarray(b.score(pairs), dtype=np.float64)
        print(f"  scored {name}")

    print(f"\nval_random n={len(y)} pos_rate={y.mean():.3f}")
    print(f"v10 weights = {W}\n")
    print(f"{'transform':14s} {'blend_mF1':>10s} {'std':>7s}")
    print("-" * 34)
    for tname, tf in TRANSFORMS.items():
        blend = np.zeros(len(pairs))
        for name in FEATS:
            blend = blend + W[name] * tf(raws[name])
        mu, sd = _eval(blend, y)
        print(f"{tname:14s} {mu:>10.4f} {sd:>7.4f}")


if __name__ == "__main__":
    main()

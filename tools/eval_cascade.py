"""Cascade / cold-start fallback diagnostic.

~50% of pairs are structurally disconnected (blend==0) -- pure cold cases the
structural blend cannot order. Question: does a content signal (feat_sim_max)
separate held-out positives from random negatives WITHIN that cold subset? If
yes, a cascade (structure first, content only to order the cold pairs) could lift
macro-F1 without disturbing the connected pairs. All tie-handling is label-free.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config  # noqa: E402
from src.baselines import BASELINES  # noqa: E402
from src.data import load_raw  # noqa: E402
from src.metrics import _best_macro_f1_threshold, ranking_metrics, thresholded_metrics  # noqa: E402
from src.splits import make_val_random  # noqa: E402

FEATS = ["jaccard", "metapath_ra", "metapath_cocite"]
W = {"jaccard": 0.2, "metapath_ra": 0.4, "metapath_cocite": 0.4}


def _minmax(x):
    lo, hi = x.min(), x.max()
    return np.zeros_like(x) if hi == lo else (x - lo) / (hi - lo)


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
    raws = {n: np.asarray(BASELINES[n]().fit(raw, train_pos).score(pairs), dtype=np.float64)
            for n in FEATS}
    blend = sum(W[n] * _minmax(raws[n]) for n in FEATS)
    content = np.asarray(BASELINES["feat_sim_max"]().fit(raw, train_pos).score(pairs), dtype=np.float64)

    cold = blend <= 0
    warm = ~cold
    print(f"cold (blend==0): {cold.sum()} pairs "
          f"({int((cold&(y==1)).sum())} pos / {int((cold&(y==0)).sum())} neg, "
          f"pos_rate={y[cold].mean():.3f})")
    print(f"warm (blend>0):  {warm.sum()} pairs (pos_rate={y[warm].mean():.3f})\n")

    print("content (feat_sim_max) separation:")
    print(f"  overall   auc={ranking_metrics(y, content)['roc_auc']:.4f}")
    if cold.sum() > 100 and 0 < y[cold].mean() < 1:
        print(f"  COLD only auc={ranking_metrics(y[cold], content[cold])['roc_auc']:.4f}  "
              f"(>0.5 means content helps order cold pairs)")
    print(f"  warm only auc={ranking_metrics(y[warm], content[warm])['roc_auc']:.4f}")

    # cascade: keep structure for warm pairs; add a tiny content term that only
    # orders the cold pairs (scaled strictly below the smallest warm blend value).
    base_mu = _eval(blend, y)[0]
    print(f"\nstructural blend mF1 = {base_mu:.4f}")
    warm_min = blend[warm].min() if warm.any() else 1.0
    for eps_frac in (0.5, 0.9, 0.99):
        cas = blend.copy()
        cn = _minmax(content[cold]) if cold.any() else None
        if cn is not None:
            cas[cold] = (eps_frac * warm_min) * cn  # strictly below warm range
        mu = _eval(cas, y)[0]
        print(f"  cascade (cold<= {eps_frac:.2f}*warm_min): mF1={mu:.4f} ({mu-base_mu:+.4f})")


if __name__ == "__main__":
    main()

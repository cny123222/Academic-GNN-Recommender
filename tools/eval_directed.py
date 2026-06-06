"""Evaluate directed citation metapaths (co-citation, bibliographic coupling)
against the symmetric metapath_ra, honest 50/50 held-out on val_random.

Tests whether the directional signal (which symmetrizing Cite throws away) adds
value: single-feature mF1, blends with jaccard and with metapath_ra, and 3-way
jaccard + metapath_ra + directed. Global min-max, 5 seeds.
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

    f = {}
    for name in ("jaccard", "metapath_ra", "metapath_cocite", "metapath_bibcoup"):
        b = BASELINES[name](); b.fit(raw, train_pos)
        s = np.asarray(b.score(pairs), dtype=np.float64)
        f[name] = (_minmax(s), s)
        print(f"  scored {name}")

    print(f"\nval_random n={len(y)} pos_rate={y.mean():.3f}\n")
    print(f"{'feature':18s} {'single_mF1':>10s} {'auc':>7s}")
    print("-" * 40)
    for name in ("jaccard", "metapath_ra", "metapath_cocite", "metapath_bibcoup"):
        sn, s = f[name]
        mu = _eval(sn, y)[0]
        auc = ranking_metrics(y, s)["roc_auc"]
        print(f"{name:18s} {mu:>10.4f} {auc:>7.4f}")

    jac = f["jaccard"][0]; ra = f["metapath_ra"][0]
    cc = f["metapath_cocite"][0]; bc = f["metapath_bibcoup"][0]
    v9 = _eval(0.5 * jac + 0.5 * ra, y)[0]
    print(f"\nv9 ref (jac.5+ra.5) = {v9:.4f}\n")

    print("blends (honest held-out mF1):")
    cands = {
        "jac.5+cocite.5            ": 0.5 * jac + 0.5 * cc,
        "jac.5+bibcoup.5           ": 0.5 * jac + 0.5 * bc,
        "ra.5+cocite.5             ": 0.5 * ra + 0.5 * cc,
        "ra.5+bibcoup.5            ": 0.5 * ra + 0.5 * bc,
        "jac.33+ra.33+cocite.33    ": (jac + ra + cc) / 3,
        "jac.33+ra.33+bibcoup.33   ": (jac + ra + bc) / 3,
        "jac.4+ra.4+cocite.2       ": 0.4 * jac + 0.4 * ra + 0.2 * cc,
        "jac.4+ra.4+bibcoup.2      ": 0.4 * jac + 0.4 * ra + 0.2 * bc,
        "jac.3+ra.3+cocite.2+bib.2 ": 0.3 * jac + 0.3 * ra + 0.2 * cc + 0.2 * bc,
    }
    best = ("v9", v9)
    for name, blend in cands.items():
        mu, sd = _eval(blend, y)
        flag = ""
        if mu > best[1]:
            best = (name.strip(), mu); flag = "  <-"
        print(f"  {name} {mu:.4f} (±{sd:.4f}){flag}")
    print(f"\nbest: {best[0]} = {best[1]:.4f}  (v9 = {v9:.4f})")


if __name__ == "__main__":
    main()

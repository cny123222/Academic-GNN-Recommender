"""Tune the 3-way jaccard + metapath_ra + metapath_cocite blend (weights on a
simplex grid) + frac calibration. Honest 50/50 held-out on val_random, 5 seeds.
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
    F = {}
    for name in ("jaccard", "metapath_ra", "metapath_cocite"):
        b = BASELINES[name](); b.fit(raw, train_pos)
        F[name] = _minmax(np.asarray(b.score(pairs), dtype=np.float64))
    jac, ra, cc = F["jaccard"], F["metapath_ra"], F["metapath_cocite"]
    print(f"val_random n={len(y)}  v9 ref (jac.5+ra.5)={_eval(0.5*jac+0.5*ra,y)[0]:.4f}\n")

    grid = [0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
    results = []
    for wj in grid:
        for wr in grid:
            wc = round(1.0 - wj - wr, 4)
            if wc < 0.05 or wc > 0.6:
                continue
            mu, sd = _eval(wj * jac + wr * ra + wc * cc, y)
            results.append((mu, sd, wj, wr, wc))
    results.sort(reverse=True)
    print("top 10 weight combos (jac / ra / cocite):")
    for mu, sd, wj, wr, wc in results[:10]:
        print(f"  jac={wj:.2f} ra={wr:.2f} cc={wc:.2f}  mF1={mu:.4f} (±{sd:.4f})")

    mu, sd, wj, wr, wc = results[0]
    blend = wj * jac + wr * ra + wc * cc
    print(f"\nfrac calibration at best (jac={wj:.2f} ra={wr:.2f} cc={wc:.2f}):")
    for fp in (0.46, 0.47, 0.48, 0.49, 0.50, 0.51):
        thr = np.quantile(blend, 1.0 - fp)
        m = thresholded_metrics(y, blend, threshold=thr)
        print(f"  frac={fp:.2f} macro_f1={m['macro_f1']:.4f}")


if __name__ == "__main__":
    main()

"""Validate Reciprocal Rank Fusion (RRF) before trusting its huge val_random gain.

(1) k sensitivity on val_random, (2) weight re-tune under RRF, (3) TRANSFER check
on a 5x denser val (50% held-out, ~74 pairs/author, closer to test's ~268): does
RRF still beat min-max there? (4) frac calibration. If RRF wins at BOTH densities
it is a real bet for the test (the density check that v7 lacked).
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
from src.splits import NegativeSampler, make_author_split, make_val_random  # noqa: E402

FEATS = ["jaccard", "metapath_ra", "metapath_cocite"]
W = {"jaccard": 0.2, "metapath_ra": 0.4, "metapath_cocite": 0.4}


def _minmax(x):
    lo, hi = x.min(), x.max()
    return np.zeros_like(x) if hi == lo else (x - lo) / (hi - lo)


def _rrf(x, k=60.0):
    order = np.argsort(np.argsort(-x, kind="stable"), kind="stable")
    return 1.0 / (k + order)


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


def _blend(raws, w, tf):
    out = np.zeros(len(next(iter(raws.values()))))
    for name in FEATS:
        out = out + w[name] * tf(raws[name])
    return out


def main():
    cfg = config.Config(); config.set_seed(cfg.seed)
    raw = load_raw()

    # ---- val_random (sparse, ~15/author) ----
    train_pos, pairs, y = make_val_random(raw, cfg)
    raws = {n: np.asarray(BASELINES[n]().fit(raw, train_pos).score(pairs), dtype=np.float64)
            for n in FEATS}
    print(f"== val_random n={len(y)} (~15/author) ==")
    mm = _eval(_blend(raws, W, _minmax), y)[0]
    print(f"minmax v10w = {mm:.4f}")
    print("[1] RRF k sensitivity (v10 weights):")
    for k in (10, 30, 60, 100, 200, 500):
        mu, sd = _eval(_blend(raws, W, lambda x: _rrf(x, k)), y)
        print(f"  k={k:>4d}  mF1={mu:.4f} (±{sd:.4f})")

    print("\n[2] RRF (k=60) weight re-tune (jac/ra/cc):")
    grid = [0.1, 0.2, 0.3, 0.4, 0.5]
    best = (mm, None)
    for wj in grid:
        for wr in grid:
            wc = round(1 - wj - wr, 4)
            if wc < 0.1 or wc > 0.6:
                continue
            w = {"jaccard": wj, "metapath_ra": wr, "metapath_cocite": wc}
            mu = _eval(_blend(raws, w, lambda x: _rrf(x, 60)), y)[0]
            if mu > best[0]:
                best = (mu, (wj, wr, wc))
    print(f"  best RRF weights={best[1]} mF1={best[0]:.4f}")

    # ---- val_dense (5x denser, ~74/author) -- transfer check ----
    tp2, vp2 = make_author_split(raw, val_frac=0.5, seed=cfg.seed)
    sampler = NegativeSampler(raw, raw.train_refs, seed=cfg.seed)
    vn2 = sampler.sample_random(vp2[:, 0])
    p2 = np.concatenate([vp2, vn2], axis=0)
    y2 = np.concatenate([np.ones(len(vp2)), np.zeros(len(vn2))]).astype(np.int64)
    c = np.bincount(p2[:, 0]); c = c[c > 0]
    raws2 = {n: np.asarray(BASELINES[n]().fit(raw, tp2).score(p2), dtype=np.float64) for n in FEATS}
    print(f"\n== val_dense n={len(y2)} (median {int(np.median(c))}/author) -- TRANSFER check ==")
    mm2 = _eval(_blend(raws2, W, _minmax), y2)[0]
    print(f"minmax v10w = {mm2:.4f}")
    for k in (30, 60, 100, 200):
        mu, sd = _eval(_blend(raws2, W, lambda x: _rrf(x, k)), y2)
        print(f"  RRF k={k:>4d}  mF1={mu:.4f} (±{sd:.4f})  delta_vs_minmax={mu-mm2:+.4f}")


if __name__ == "__main__":
    main()

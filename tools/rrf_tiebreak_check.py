"""Is RRF's gain real or a tie-breaking leak?

val_random/val_dense pairs are built [positives; negatives]. Most random-negative
pairs score 0 on every feature (disconnected), so the RRF rank of those ties is
decided by ORIGINAL INDEX ORDER -> positives (lower indices) beat negatives. That
leaks the label and would NOT exist on the test set. Test: break ties RANDOMLY
(add tiny noise / shuffle) and see whether the RRF gain survives.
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


def _rrf_indexorder(x, k=60.0):
    order = np.argsort(np.argsort(-x, kind="stable"), kind="stable")
    return 1.0 / (k + order)


def _rrf_randomtie(x, k=60.0, seed=0):
    # break ties randomly instead of by original index (label-free, like test)
    rng = np.random.default_rng(seed)
    jitter = rng.random(len(x)) * 1e-12
    xs = x + jitter
    order = np.argsort(np.argsort(-xs, kind="stable"), kind="stable")
    return 1.0 / (k + order)


def _frac_zero(x):
    return float((x <= 0).mean())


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


def _blend(raws, tf):
    out = np.zeros(len(next(iter(raws.values()))))
    for name in FEATS:
        out = out + W[name] * tf(raws[name])
    return out


def main():
    cfg = config.Config(); config.set_seed(cfg.seed)
    raw = load_raw()
    train_pos, pairs, y = make_val_random(raw, cfg)
    raws = {n: np.asarray(BASELINES[n]().fit(raw, train_pos).score(pairs), dtype=np.float64)
            for n in FEATS}

    print("fraction of pairs scoring 0 (tied) per feature:")
    for n in FEATS:
        print(f"  {n:16s} {_frac_zero(raws[n]):.3f}")

    # how are zeros split by label? (does index-order tie-break favor positives?)
    z = (raws["metapath_ra"] <= 0)
    print(f"\nmetapath_ra zeros: {z.sum()} total, "
          f"{int((z & (y==1)).sum())} pos / {int((z & (y==0)).sum())} neg")

    print(f"\nminmax            = {_eval(_blend(raws, _minmax), y)[0]:.4f}")
    print(f"RRF index-order   = {_eval(_blend(raws, _rrf_indexorder), y)[0]:.4f}  (current impl)")
    print(f"RRF random-tie    = {_eval(_blend(raws, lambda x: _rrf_randomtie(x, 60, 0)), y)[0]:.4f}  (label-free, ~test)")

    # also: shuffle global pair order entirely, recompute index-order RRF -> should match random-tie
    rng = np.random.default_rng(123)
    perm = rng.permutation(len(y))
    inv = np.argsort(perm)
    raws_sh = {n: raws[n][perm] for n in FEATS}
    bl = _blend(raws_sh, _rrf_indexorder)[inv]
    print(f"RRF shuffled-order= {_eval(bl, y)[0]:.4f}  (sanity: should match random-tie)")


if __name__ == "__main__":
    main()

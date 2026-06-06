"""Tune metapath_katz (L, beta) on the test-matched val_random.

For each (L, beta) we fit the Katz baseline on train_pos, score val_random, and
report single-feature honest held-out macro-F1 / roc_auc, plus the honest
held-out macro-F1 of a 50/50 global-min-max blend with jaccard (the v8 form,
swapping metapath_aa -> metapath_katz). metapath_aa and the v8 blend are printed
as references.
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


def _eval(score, y, seeds=(0, 1, 2)):
    vals = []
    for sd in seeds:
        fit, ev = _heldout(y, sd)
        thr = _best_macro_f1_threshold(y[fit], score[fit]).threshold
        vals.append(thresholded_metrics(y[ev], score[ev], threshold=thr)["macro_f1"])
    return float(np.mean(vals))


def main():
    cfg = config.Config(); config.set_seed(cfg.seed)
    raw = load_raw()
    train_pos, pairs, y = make_val_random(raw, cfg)
    print(f"val_random n={len(y)} pos_rate={y.mean():.3f}\n")

    # references
    jac_b = BASELINES["jaccard"](); jac_b.fit(raw, train_pos)
    jac = _minmax(np.asarray(jac_b.score(pairs), dtype=np.float64))
    aa_b = BASELINES["metapath_aa"](); aa_b.fit(raw, train_pos)
    aa = np.asarray(aa_b.score(pairs), dtype=np.float64)
    aa_n = _minmax(aa)
    print(f"{'metapath_aa (ref)':28s} single mF1={_eval(aa_n,y):.4f} "
          f"auc={ranking_metrics(y,aa)['roc_auc']:.4f}  "
          f"j+aa blend={_eval(_minmax(0.5*jac+0.5*aa_n),y):.4f}\n")

    print(f"{'L  beta':>10s} | {'single_mF1':>10s} {'auc':>7s} | {'j+katz_blend':>12s}")
    print("-" * 50)
    best = (None, -1)
    for L in (2, 3, 4):
        for beta in (0.1, 0.2, 0.3, 0.5, 0.7):
            b = BASELINES["metapath_katz"]()
            b.katz_L = L; b.katz_beta = beta
            b.fit(raw, train_pos)
            s = np.asarray(b.score(pairs), dtype=np.float64)
            sn = _minmax(s)
            single = _eval(sn, y)
            auc = ranking_metrics(y, s)["roc_auc"]
            blend = _eval(_minmax(0.5 * jac + 0.5 * sn), y)
            flag = ""
            if blend > best[1]:
                best = ((L, beta), blend); flag = "  <-"
            print(f"{L:>3d} {beta:>5.1f} | {single:>10.4f} {auc:>7.4f} | {blend:>12.4f}{flag}")
    print(f"\nbest j+katz blend: L={best[0][0]} beta={best[0][1]} -> {best[1]:.4f}")


if __name__ == "__main__":
    main()

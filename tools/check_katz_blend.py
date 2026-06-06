"""Check whether metapath_katz(L=3) adds value as a THIRD feature on top of the
v8 blend (jaccard + metapath_aa), and recheck frac calibration. Honest held-out
macro-F1 on val_random, 5 seeds.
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

    jb = BASELINES["jaccard"](); jb.fit(raw, train_pos)
    jac = _minmax(np.asarray(jb.score(pairs), dtype=np.float64))
    ab = BASELINES["metapath_aa"](); ab.fit(raw, train_pos)
    aa = _minmax(np.asarray(ab.score(pairs), dtype=np.float64))
    kb = BASELINES["metapath_katz"](); kb.katz_L = 3; kb.katz_beta = 0.1
    kb.fit(raw, train_pos)
    kz = _minmax(np.asarray(kb.score(pairs), dtype=np.float64))

    cands = {
        "v8: j.5+aa.5                 ": 0.5*jac + 0.5*aa,
        "j.4+aa.4+katz.2              ": 0.4*jac + 0.4*aa + 0.2*kz,
        "j.33+aa.33+katz.33           ": (jac + aa + kz) / 3,
        "j.45+aa.45+katz.10           ": 0.45*jac + 0.45*aa + 0.10*kz,
        "aa.5+katz.5                  ": 0.5*aa + 0.5*kz,
    }
    print(f"val_random n={len(y)} pos_rate={y.mean():.3f}\n")
    print(f"{'candidate':30s} {'heldout_mF1':>11s} {'std':>7s}")
    print("-" * 50)
    best = None
    for name, blend in cands.items():
        mu, sd = _eval(blend, y)
        flag = ""
        if best is None or mu > best[1]:
            best = (name, mu, blend); flag = "  <-"
        print(f"{name:30s} {mu:>11.4f} {sd:>7.4f}{flag}")

    name, mu, blend = best
    print(f"\nbest: {name.strip()} ({mu:.4f}); frac sweep:")
    for fp in (0.47, 0.48, 0.49, 0.50, 0.51):
        thr = np.quantile(blend, 1.0 - fp)
        m = thresholded_metrics(y, blend, threshold=thr)
        print(f"  frac={fp:.2f} macro_f1={m['macro_f1']:.4f}")


if __name__ == "__main__":
    main()

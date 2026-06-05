"""Pick a robust final blend (Directions A+B) and calibrate it (Direction C).

Tests a few *fixed* candidate blends (fixed weights generalize better than the
greedy's noisy distributed weights) under per-author min-max, with honest
held-out macro-F1, then sweeps the positive-rate for the chosen blend.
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

FEATS = ["jaccard", "metapath_aa", "metapath_cite2", "resource_allocation"]


def _minmax(x):
    lo, hi = x.min(), x.max()
    return np.zeros_like(x) if hi == lo else (x - lo) / (hi - lo)


def _pa_minmax(scores, authors):
    out = np.array(scores, dtype=np.float64)
    order = np.argsort(authors, kind="stable")
    for g in np.split(order, np.where(np.diff(authors[order]) != 0)[0] + 1):
        s = scores[g]; lo, hi = s.min(), s.max()
        out[g] = (s - lo) / (hi - lo) if hi > lo else 0.5
    return out


def _heldout_split(y, seed):
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    rng.shuffle(pos); rng.shuffle(neg)
    return (np.concatenate([pos[:len(pos)//2], neg[:len(neg)//2]]),
            np.concatenate([pos[len(pos)//2:], neg[len(neg)//2:]]))


def _eval(blend, y, seeds=(0, 1, 2, 3, 4)):
    vals = []
    for sd in seeds:
        fit, ev = _heldout_split(y, sd)
        thr = _best_macro_f1_threshold(y[fit], blend[fit]).threshold
        vals.append(thresholded_metrics(y[ev], blend[ev], threshold=thr)["macro_f1"])
    return float(np.mean(vals)), float(np.std(vals))


def main():
    cfg = config.Config(); config.set_seed(cfg.seed)
    raw = load_raw()
    train_pos, pairs, y = make_val_random(raw, cfg)
    authors = pairs[:, 0]

    g, pa = {}, {}
    for n in FEATS:
        b = BASELINES[n](); b.fit(raw, train_pos)
        s = np.asarray(b.score(pairs), dtype=np.float64)
        g[n] = _minmax(s)
        pa[n] = _pa_minmax(s, authors)

    candidates = {
        "v6: j+mc2 (global mm)         ": _minmax(0.5*g["jaccard"]+0.5*g["metapath_cite2"]),
        "j+mc2 (per-author)            ": 0.5*pa["jaccard"]+0.5*pa["metapath_cite2"],
        "j+m_aa 0.5/0.5 (per-author)   ": 0.5*pa["jaccard"]+0.5*pa["metapath_aa"],
        "m_aa alone (per-author)       ": pa["metapath_aa"],
        "m_aa.6+j.4 (per-author)       ": 0.6*pa["metapath_aa"]+0.4*pa["jaccard"],
        "m_aa.6+ra.4 (per-author)      ": 0.6*pa["metapath_aa"]+0.4*pa["resource_allocation"],
        "m_aa.5+j.25+ra.25 (per-author)": 0.5*pa["metapath_aa"]+0.25*pa["jaccard"]+0.25*pa["resource_allocation"],
    }
    print(f"val_random n={len(y)} pos_rate={y.mean():.3f}\n")
    print(f"{'candidate':32s} {'heldout_mF1':>11s} {'std':>7s}")
    print("-" * 54)
    best = None
    for name, blend in candidates.items():
        mu, sd = _eval(blend, y)
        flag = ""
        if best is None or mu > best[1]:
            best = (name, mu, blend); flag = "  <-"
        print(f"{name:32s} {mu:11.4f} {sd:7.4f}{flag}")

    name, mu, blend = best
    print(f"\nbest: {name.strip()}  (heldout {mu:.4f})")
    print("frac_pos sweep (full val_random):")
    for fp in [0.46, 0.47, 0.48, 0.49, 0.50, 0.51, 0.52]:
        thr = np.quantile(blend, 1.0 - fp)
        m = thresholded_metrics(y, blend, threshold=thr)
        print(f"  target_pos={fp:.2f} thr={thr:.5f} macro_f1={m['macro_f1']:.4f} "
              f"f1={m['f1']:.4f} acc={m['accuracy']:.4f}")


if __name__ == "__main__":
    main()

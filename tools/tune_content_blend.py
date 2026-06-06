"""Can a CONTENT (or coauthor) signal added to the v10 citation blend reorder the
boundary region and beat the structural ceiling?

The macro-F1 threshold sits inside the warm (structural>0, ~88% positive) region,
so beating v11 requires better separating warm false-positives from warm true-
positives. The v10 blend (jaccard + metapath_ra + metapath_cocite) is purely
citation-structural; a low content similarity is a natural warm-FP signal that the
blend never sees. We test adding each of {feat_sim_max, feature_sim, coauthor_cite,
pref_attach, popularity} to the v10 blend, weight-searched, under the SAME honest
50/50 held-out protocol as tune_cocite_blend.py (fit threshold on half, eval other
half, 5 seeds) -- so the reported macro-F1 is leak-free.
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

BASE = {"jaccard": 0.2, "metapath_ra": 0.4, "metapath_cocite": 0.4}
ADD = ["feat_sim_max", "feature_sim", "coauthor_cite", "pref_attach", "popularity"]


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

    feats = {}
    for name in list(BASE) + ADD:
        b = BASELINES[name](); b.fit(raw, train_pos)
        feats[name] = _minmax(np.asarray(b.score(pairs), dtype=np.float64))

    base = sum(w * feats[n] for n, w in BASE.items())
    base_mu, base_sd = _eval(base, y)
    print(f"val_random n={len(y)} pos_rate={y.mean():.3f}")
    print(f"v10 blend baseline: macro_f1={base_mu:.4f} (+/-{base_sd:.4f}) "
          f"auc={ranking_metrics(y, base)['roc_auc']:.4f}\n")

    grid = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4]
    for add in ADD:
        print(f"add '{add}' (auc={ranking_metrics(y, feats[add])['roc_auc']:.4f}):")
        best = (base_mu, 0.0)
        for w in grid:
            # convex: down-weight the base proportionally so total stays 1
            fused = (1 - w) * base + w * feats[add]
            mu, sd = _eval(fused, y)
            tag = "  <-- beats base" if mu > base_mu + 1e-4 else ""
            print(f"  w={w:.2f}  macro_f1={mu:.4f} (+/-{sd:.4f}){tag}")
            if mu > best[0]:
                best = (mu, w)
        print(f"  best: macro_f1={best[0]:.4f} @w={best[1]:.2f} "
              f"(delta={best[0]-base_mu:+.4f})\n")


if __name__ == "__main__":
    main()

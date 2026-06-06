"""Warm-gated tie-break check: does a content/coauthor signal help if it ONLY
reorders warm (structural>0) pairs and leaves cold pairs at exactly 0?

The plain content blend (tune_content_blend.py) hurts because it lifts cold pairs
off 0 and blurs the boundary. Here ``score = blend + w * feat * 1[blend>0]`` keeps
the cold pairs at exactly 0 (boundary preserved) and uses ``feat`` only as a small
within-warm reordering. If warm-region ordering by content genuinely helps macro-F1
this should show a gain; if not, the structural ceiling is fully confirmed.
Honest 50/50 held-out protocol (fit threshold on half, eval other half, 5 seeds).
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


def mm(x):
    lo, hi = x.min(), x.max()
    return np.zeros_like(x) if hi == lo else (x - lo) / (hi - lo)


def heldout(y, sd):
    rng = np.random.default_rng(sd)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    rng.shuffle(pos); rng.shuffle(neg)
    return (np.concatenate([pos[:len(pos)//2], neg[:len(neg)//2]]),
            np.concatenate([pos[len(pos)//2:], neg[len(neg)//2:]]))


def ev(score, y):
    v = []
    for sd in range(5):
        f, e = heldout(y, sd)
        thr = _best_macro_f1_threshold(y[f], score[f]).threshold
        v.append(thresholded_metrics(y[e], score[e], threshold=thr)["macro_f1"])
    return float(np.mean(v)), float(np.std(v))


def main():
    cfg = config.Config(); config.set_seed(0)
    raw = load_raw()
    tp, pairs, y = make_val_random(raw, cfg)
    F = {}
    for n in ("jaccard", "metapath_ra", "metapath_cocite", "feat_sim_max", "coauthor_cite"):
        b = BASELINES[n](); b.fit(raw, tp)
        F[n] = mm(np.asarray(b.score(pairs), dtype=np.float64))
    blend = 0.2 * F["jaccard"] + 0.4 * F["metapath_ra"] + 0.4 * F["metapath_cocite"]
    warm = (blend > 1e-12).astype(np.float64)
    base = ev(blend, y)[0]
    print(f"warm frac={warm.mean():.3f}  base mF1={base:.4f}", flush=True)
    for name in ("feat_sim_max", "coauthor_cite"):
        print(f"-- gated {name} (warm-only reorder) --", flush=True)
        for w in (0.001, 0.005, 0.01, 0.02, 0.05, 0.1):
            g = blend + w * F[name] * warm
            mu, sd = ev(g, y)
            tag = "  <-- beats base" if mu > base + 1e-4 else ""
            print(f"  w={w:.3f} mF1={mu:.4f} (+/-{sd:.4f}){tag}", flush=True)


if __name__ == "__main__":
    main()

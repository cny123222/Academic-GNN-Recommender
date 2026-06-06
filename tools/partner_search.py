"""Partner-feature search anchored on metapath_ra (the v9 citation feature).

Hypothesis (content+structure hybrid literature): a paper-embedding similarity
signal is orthogonal to citation topology and should complement metapath_ra at
the decision boundary better than a second topology feature (jaccard). We test
this honestly on val_random:
  1. single-feature held-out macro-F1 for the whole bank,
  2. best 2-way  metapath_ra + X  (weight sweep),
  3. best 3-way  metapath_ra + X + Y.

Global min-max normalization (the v8/v9 form). Honest 50/50 held-out, 5 seeds.
Caches per-feature normalized val_random scores to outputs/scores/partner/.
"""
from __future__ import annotations

import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config  # noqa: E402
from src.baselines import BASELINES  # noqa: E402
from src.data import load_raw  # noqa: E402
from src.metrics import _best_macro_f1_threshold, thresholded_metrics  # noqa: E402
from src.splits import make_val_random  # noqa: E402

CAND = [
    "metapath_ra", "jaccard", "feat_sim_max", "feature_sim", "coauthor_cite",
    "common_neighbors", "adamic_adar", "resource_allocation", "pref_attach",
    "metapath_aa",
]
CACHE = "outputs/scores/partner"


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
    os.makedirs(CACHE, exist_ok=True)

    feats = {}
    for name in CAND:
        path = os.path.join(CACHE, f"{name}.npy")
        if os.path.exists(path):
            feats[name] = np.load(path)
            print(f"  loaded {name}")
            continue
        b = BASELINES[name](); b.fit(raw, train_pos)
        s = _minmax(np.asarray(b.score(pairs), dtype=np.float64))
        np.save(path, s); feats[name] = s
        print(f"  scored {name}")

    print(f"\nval_random n={len(y)} pos_rate={y.mean():.3f}")

    print("\n[1] single-feature held-out macro-F1:")
    singles = {}
    for name in CAND:
        mu, sd = _eval(feats[name], y)
        singles[name] = mu
        print(f"  {name:20s} {mu:.4f} (±{sd:.4f})")

    anchor = feats["metapath_ra"]
    v9 = _eval(0.5 * anchor + 0.5 * feats["jaccard"], y)[0]
    print(f"\nv9 ref (ra.5+jac.5) = {v9:.4f}")

    print("\n[2] best 2-way  metapath_ra + X  (weight = X weight):")
    best2 = (None, -1)
    for name in CAND:
        if name == "metapath_ra":
            continue
        row = []
        for w in (0.2, 0.3, 0.4, 0.5, 0.6):
            mu = _eval((1 - w) * anchor + w * feats[name], y)[0]
            row.append((mu, w))
            if mu > best2[1]:
                best2 = ((name, w), mu)
        bm, bw = max(row)
        tag = "  <-" if (best2[0] and best2[0][0] == name) else ""
        print(f"  ra + {name:18s} best={bm:.4f} @w={bw:.2f}{tag}")
    print(f"  -> best 2-way: ra + {best2[0][0]} @w={best2[0][1]:.2f} = {best2[1]:.4f}")

    print("\n[3] best 3-way  metapath_ra + {best2} + Y:")
    pname, pw = best2[0]
    base2 = (1 - pw) * anchor + pw * feats[pname]
    best3 = (None, best2[1])
    for name in CAND:
        if name in ("metapath_ra", pname):
            continue
        for w in (0.1, 0.15, 0.2, 0.3):
            mu = _eval((1 - w) * base2 + w * feats[name], y)[0]
            if mu > best3[1]:
                best3 = ((name, w), mu)
    if best3[0] is None:
        print("  no 3rd feature beats the 2-way")
    else:
        print(f"  -> +{best3[0][0]} @w={best3[0][1]:.2f} = {best3[1]:.4f}")


if __name__ == "__main__":
    main()

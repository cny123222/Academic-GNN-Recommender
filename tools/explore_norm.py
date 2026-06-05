"""Direction A: per-author score normalization + calibration on val_random.

Two questions:
  1. Does the TEST set (and val_random) have multiple pairs per author? If most
     authors appear once, per-author normalization is degenerate and cannot help.
  2. On val_random, does normalizing scores within each author (z-score / rank /
     min-max) before a single global threshold beat the raw v6 blend, measured
     with an honest held-out split (threshold fit on one half, eval the other)?
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config  # noqa: E402
from src.data import load_raw  # noqa: E402
from src.metrics import _best_macro_f1_threshold, thresholded_metrics  # noqa: E402
from src.predict import (  # noqa: E402
    load_val_random,
    load_val_random_labels,
    load_val_random_pairs,
)


def _minmax(x):
    lo, hi = x.min(), x.max()
    return np.zeros_like(x) if hi == lo else (x - lo) / (hi - lo)


def _per_author(scores, authors, mode):
    """Transform scores within each author group. Label-free => no leakage."""
    out = np.array(scores, dtype=np.float64)
    order = np.argsort(authors, kind="stable")
    a_sorted = authors[order]
    # group boundaries
    boundaries = np.where(np.diff(a_sorted) != 0)[0] + 1
    groups = np.split(order, boundaries)
    for g in groups:
        s = scores[g]
        if mode == "zscore":
            mu, sd = s.mean(), s.std()
            out[g] = (s - mu) / sd if sd > 1e-9 else 0.0
        elif mode == "rank":
            if len(s) == 1:
                out[g] = 0.5
            else:
                r = np.argsort(np.argsort(s))
                out[g] = r / (len(s) - 1)
        elif mode == "minmax":
            lo, hi = s.min(), s.max()
            out[g] = (s - lo) / (hi - lo) if hi > lo else 0.5
        else:
            raise ValueError(mode)
    return out


def _dist(counts, label):
    c = np.asarray(counts)
    print(f"\n{label}: n_authors={len(c)} pairs={int(c.sum())}")
    print(f"  pairs/author: min={c.min()} median={int(np.median(c))} "
          f"mean={c.mean():.1f} max={c.max()}")
    for k in [1, 2, 3, 5, 10]:
        frac = (c <= k).mean()
        print(f"  authors with <= {k:2d} pairs: {frac*100:5.1f}%")


def _heldout_split(y, seed=0):
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    fit = np.concatenate([pos[: len(pos) // 2], neg[: len(neg) // 2]])
    ev = np.concatenate([pos[len(pos) // 2:], neg[len(neg) // 2:]])
    return fit, ev


def _eval_heldout(score, y, seeds=(0, 1, 2)):
    """Fit best macro-F1 threshold on fit-half, report eval-half macro-F1."""
    vals = []
    for sd in seeds:
        fit, ev = _heldout_split(y, sd)
        thr = _best_macro_f1_threshold(y[fit], score[fit]).threshold
        m = thresholded_metrics(y[ev], score[ev], threshold=thr)
        vals.append(m["macro_f1"])
    return float(np.mean(vals)), float(np.std(vals))


def main():
    raw = load_raw()
    # ---- per-author distributions: test vs val_random ----
    test_auth = raw.test_refs[:, 0]
    tc = np.bincount(test_auth)
    tc = tc[tc > 0]
    _dist(tc, "TEST set (bipartite_test_ann)")

    vr_pairs = load_val_random_pairs()
    vr_auth = vr_pairs[:, 0]
    vc = np.bincount(vr_auth)
    vc = vc[vc > 0]
    _dist(vc, "val_random")

    y = load_val_random_labels()

    # ---- v6 blend = minmax(jaccard) 0.5 + minmax(metapath_cite2) 0.5 ----
    jac = _minmax(np.asarray(load_val_random("jaccard"), dtype=np.float64))
    met = _minmax(np.asarray(load_val_random("metapath_cite2"), dtype=np.float64))
    blend = 0.5 * jac + 0.5 * met

    print("\n" + "=" * 60)
    print("Direction A: per-author normalization on the v6 blend")
    print("=" * 60)
    base_mu, base_sd = _eval_heldout(blend, y)
    print(f"  {'raw v6 blend':28s} heldout macro_f1={base_mu:.4f} +- {base_sd:.4f}")

    for mode in ("zscore", "rank", "minmax"):
        # normalize each component within author, then blend
        jn = _per_author(jac, vr_auth, mode)
        mn = _per_author(met, vr_auth, mode)
        bn = 0.5 * jn + 0.5 * mn
        mu, sd = _eval_heldout(bn, y)
        tag = f"per-author {mode} (then blend)"
        print(f"  {tag:28s} heldout macro_f1={mu:.4f} +- {sd:.4f}  "
              f"(delta {mu-base_mu:+.4f})")

        # normalize the blend itself within author
        bn2 = _per_author(blend, vr_auth, mode)
        mu2, sd2 = _eval_heldout(bn2, y)
        tag2 = f"blend then per-author {mode}"
        print(f"  {tag2:28s} heldout macro_f1={mu2:.4f} +- {sd2:.4f}  "
              f"(delta {mu2-base_mu:+.4f})")


if __name__ == "__main__":
    main()

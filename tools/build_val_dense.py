"""Direction A (faithful): build a DENSER balanced val and re-measure per-author
normalization.

The standard val_random holds out only 10% of positives -> ~7-15 pairs/author,
far sparser than the test (median 268/author), so per-author normalization can't
be measured faithfully there (zscore/rank are noisy on tiny groups).

Here we hold out 50% of each author's positives and add an equal number of random
negatives (still balanced, pos_rate ~0.5), giving ~74 pairs/author (5x denser).
Features are fit on the remaining 50% graph (weaker than v6's 90% graph, so the
ABSOLUTE macro-F1 is lower -- but the RELATIVE raw-vs-normalized delta, which is
what drives the normalization decision, is what we read here).

If a normalization that was neutral/positive at density 15 becomes clearly
positive at density 74, it is a strong bet for the test's density 268.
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
from src.splits import NegativeSampler, make_author_split  # noqa: E402

FEATS = ["jaccard", "metapath_cite2", "adamic_adar", "resource_allocation",
         "common_neighbors"]


def _minmax(x):
    lo, hi = x.min(), x.max()
    return np.zeros_like(x) if hi == lo else (x - lo) / (hi - lo)


def _per_author(scores, authors, mode):
    out = np.array(scores, dtype=np.float64)
    order = np.argsort(authors, kind="stable")
    a_sorted = authors[order]
    boundaries = np.where(np.diff(a_sorted) != 0)[0] + 1
    groups = np.split(order, boundaries)
    for g in groups:
        s = scores[g]
        if mode == "zscore":
            mu, sd = s.mean(), s.std()
            out[g] = (s - mu) / sd if sd > 1e-9 else 0.0
        elif mode == "rank":
            out[g] = 0.5 if len(s) == 1 else np.argsort(np.argsort(s)) / (len(s) - 1)
        elif mode == "minmax":
            lo, hi = s.min(), s.max()
            out[g] = (s - lo) / (hi - lo) if hi > lo else 0.5
    return out


def _heldout_split(y, seed=0):
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    rng.shuffle(pos); rng.shuffle(neg)
    fit = np.concatenate([pos[: len(pos) // 2], neg[: len(neg) // 2]])
    ev = np.concatenate([pos[len(pos) // 2:], neg[len(neg) // 2:]])
    return fit, ev


def _eval_heldout(score, y, seeds=(0, 1, 2)):
    vals = []
    for sd in seeds:
        fit, ev = _heldout_split(y, sd)
        thr = _best_macro_f1_threshold(y[fit], score[fit]).threshold
        vals.append(thresholded_metrics(y[ev], score[ev], threshold=thr)["macro_f1"])
    return float(np.mean(vals)), float(np.std(vals))


def main():
    cfg = config.Config()
    config.set_seed(cfg.seed)
    raw = load_raw()

    # 50% held-out positives for denser positive groups
    train_pos, val_pos = make_author_split(raw, val_frac=0.5, seed=cfg.seed)
    sampler = NegativeSampler(raw, raw.train_refs, seed=cfg.seed)
    # one random negative per held-out positive, anchored on the SAME author
    val_neg = sampler.sample_random(val_pos[:, 0])
    pairs = np.concatenate([val_pos, val_neg], axis=0)
    y = np.concatenate([np.ones(len(val_pos)), np.zeros(len(val_neg))]).astype(np.int64)
    authors = pairs[:, 0]

    c = np.bincount(authors); c = c[c > 0]
    print(f"val_dense: pairs={len(pairs)} pos_rate={y.mean():.3f} "
          f"pairs/author median={int(np.median(c))} mean={c.mean():.1f}\n")

    # fit features on the 50% graph, score the dense val pairs
    feat = {}
    for name in FEATS:
        b = BASELINES[name](); b.fit(raw, train_pos)
        feat[name] = _minmax(np.asarray(b.score(pairs), dtype=np.float64))

    jac, met = feat["jaccard"], feat["metapath_cite2"]
    blend = 0.5 * jac + 0.5 * met

    print(f"{'method':34s} {'heldout_mF1':>11s} {'delta':>8s}")
    print("-" * 56)
    base_mu, base_sd = _eval_heldout(blend, y)
    print(f"{'raw v6 blend (j+m 0.5/0.5)':34s} {base_mu:11.4f} {'--':>8s}")

    for mode in ("minmax", "zscore", "rank"):
        jn = _per_author(jac, authors, mode)
        mn = _per_author(met, authors, mode)
        mu, _ = _eval_heldout(0.5 * jn + 0.5 * mn, y)
        print(f"{('per-author '+mode+' -> blend'):34s} {mu:11.4f} {mu-base_mu:+8.4f}")
        b2 = _per_author(blend, authors, mode)
        mu2, _ = _eval_heldout(b2, y)
        print(f"{('blend -> per-author '+mode):34s} {mu2:11.4f} {mu2-base_mu:+8.4f}")


if __name__ == "__main__":
    main()

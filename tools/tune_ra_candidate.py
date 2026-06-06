"""Finalize the metapath_ra candidate: (1) fine hub-penalty exponent search,
(2) jaccard:metapath_ra blend-weight sweep, (3) calibration frac sweep.
Honest held-out macro-F1 on val_random, 5 seeds. No upload.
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
    authors = pairs[:, 0].astype(np.int64)
    papers = pairs[:, 1].astype(np.int64)

    base = BASELINES["metapath_ra"](); base.fit(raw, train_pos)
    R, Cite, deg = base.R, base.Cite, base.paper_citedeg
    jb = BASELINES["jaccard"](); jb.fit(raw, train_pos)
    jac = _minmax(np.asarray(jb.score(pairs), dtype=np.float64))
    aa = _minmax(np.asarray(BASELINES["metapath_aa"]().fit(raw, train_pos).score(pairs), dtype=np.float64))

    def metapath(p):
        w = 1.0 / np.clip(deg, 1.0, None) ** p
        out = np.zeros(len(pairs))
        order = np.argsort(authors, kind="stable")
        a_s = authors[order]; uniq, st = np.unique(a_s, return_index=True)
        en = np.append(st[1:], len(a_s))
        for a, s, e in zip(uniq.tolist(), st, en):
            idx = order[s:e]
            r1 = (R[a] @ Cite).multiply(w)
            ci = np.asarray((r1 @ Cite).todense()).ravel()
            out[idx] = ci[papers[idx]]
        return _minmax(out)

    print(f"val_random n={len(y)} pos_rate={y.mean():.3f}")
    print(f"v8 ref (j.5+aa.5): {_eval(0.5*jac+0.5*aa, y)[0]:.4f}\n")

    print("[1] hub-penalty exponent p (1/deg^p), j.5+X.5:")
    ra_scores = {}
    for p in (0.75, 1.0, 1.25, 1.5):
        ra = metapath(p); ra_scores[p] = ra
        mu, sd = _eval(0.5 * jac + 0.5 * ra, y)
        print(f"  p={p:.2f} blend_mF1={mu:.4f} (±{sd:.4f})  single={_eval(ra,y)[0]:.4f}")

    ra = ra_scores[1.0]
    print("\n[2] jaccard:metapath_ra(p=1) blend weight (w=ra weight):")
    best = None
    for w in (0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7):
        blend = (1 - w) * jac + w * ra
        mu, sd = _eval(blend, y)
        flag = ""
        if best is None or mu > best[0]:
            best = (mu, w, blend); flag = "  <-"
        print(f"  ra_w={w:.2f} mF1={mu:.4f} (±{sd:.4f}){flag}")

    mu, w, blend = best
    print(f"\n[3] calibration frac sweep at best ra_w={w:.2f} ({mu:.4f}):")
    for fp in (0.46, 0.47, 0.48, 0.49, 0.50, 0.51):
        thr = np.quantile(blend, 1.0 - fp)
        m = thresholded_metrics(y, blend, threshold=thr)
        print(f"  frac={fp:.2f} macro_f1={m['macro_f1']:.4f}")


if __name__ == "__main__":
    main()

"""Search 2-hop citation-metapath intermediate-weighting schemes for a single
feature that separates better under macro-F1 (the lever that won v6->v8).

metapath_aa weights the 1-hop intermediate paper by 1/log(deg). Here we try
other hub penalties (RA 1/deg, sqrt, log^2, none) and optional endpoint (target
paper) down-weighting, and report honest held-out single-feature macro-F1 and
the j+X blend on val_random.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import scipy.sparse as sp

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


def _eval(score, y, seeds=(0, 1, 2, 3, 4)):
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
    authors = pairs[:, 0].astype(np.int64)
    papers = pairs[:, 1].astype(np.int64)

    base = BASELINES["metapath_aa"](); base.fit(raw, train_pos)
    R, Cite = base.R, base.Cite
    deg = base.paper_citedeg

    jb = BASELINES["jaccard"](); jb.fit(raw, train_pos)
    jac = _minmax(np.asarray(jb.score(pairs), dtype=np.float64))

    weights = {
        "none(=cite2)": np.ones_like(deg),
        "aa 1/log":     1.0 / np.log(np.clip(deg, np.e, None)),
        "ra 1/deg":     1.0 / np.clip(deg, 1.0, None),
        "sqrt 1/√deg":  1.0 / np.sqrt(np.clip(deg, 1.0, None)),
        "log^2":        1.0 / np.log(np.clip(deg, np.e, None)) ** 2,
    }

    def score_variant(w_mid, w_end=None):
        out = np.zeros(len(pairs), dtype=np.float64)
        order = np.argsort(authors, kind="stable")
        a_sorted = authors[order]
        uniq, starts = np.unique(a_sorted, return_index=True)
        ends = np.append(starts[1:], len(a_sorted))
        for a, s, e in zip(uniq.tolist(), starts, ends):
            idx = order[s:e]
            r1 = R[a] @ Cite
            r1 = r1.multiply(w_mid)
            ci = np.asarray((r1 @ Cite).todense()).ravel()
            if w_end is not None:
                ci = ci * w_end
            out[idx] = ci[papers[idx]]
        return out

    print(f"val_random n={len(y)} pos_rate={y.mean():.3f}\n")
    print(f"{'mid-weight':16s} {'endpt':6s} | {'single_mF1':>10s} {'auc':>7s} | {'j+X blend':>9s}")
    print("-" * 56)
    deg_end = 1.0 / np.log(np.clip(base.n_referencers, np.e, None))  # target-paper popularity penalty
    for end_name, w_end in (("no", None), ("1/log", deg_end)):
        for wname, w in weights.items():
            s = score_variant(w, w_end)
            sn = _minmax(s)
            single = _eval(sn, y)
            auc = ranking_metrics(y, s)["roc_auc"]
            blend = _eval(_minmax(0.5 * jac + 0.5 * sn), y)
            print(f"{wname:16s} {end_name:6s} | {single:>10.4f} {auc:>7.4f} | {blend:>9.4f}")


if __name__ == "__main__":
    main()

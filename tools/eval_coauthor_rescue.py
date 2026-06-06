"""Honest test: does the coauthor metapath (A-coauthor-A-cite-P) lift macro-F1?

diag_rescue_features.py showed the coauthor signal is ~90-100% precise on the
structurally-invisible subset (where the citation blend is blind). Here we check, on
the honest 3-way held-out (threshold + cutoff chosen ONLY on `select`, reported on the
untouched `test`), whether it actually raises macro-F1 over the pure citation blend:

  (A) blend only                       -- the v10/v11 citation blend baseline
  (B) gated RESCUE                      -- blend decision, but flip invisible pairs whose
                                           coauthor score >= cutoff to positive
  (C) global blend + w * coauthor       -- add coauthor as a 4th weighted feature

A win on TEST that is a sharp, low-capacity STRUCTURAL signal should transfer to the
public board the way the blend does (unlike the high-capacity GNN).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config  # noqa: E402
from src.baselines import BASELINES  # noqa: E402
from src.data import load_raw  # noqa: E402
from src.metrics import _best_macro_f1_threshold, ranking_metrics  # noqa: E402
from src.splits import NegativeSampler  # noqa: E402
from tools.eval_fusion_holdout import three_way_split, FEATS, INIT_W  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    for seed in args.seeds:
        cfg = config.Config(seed=seed)
        config.set_seed(cfg.seed)
        raw = load_raw()
        train_pos, sel_pos, tst_pos = three_way_split(raw, seed=seed)
        sampler = NegativeSampler(raw, raw.train_refs, seed=cfg.seed)
        sel_neg = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])
        sel_pairs = np.concatenate([sel_pos, sel_neg]); sel_y = np.r_[np.ones(len(sel_pos)), np.zeros(len(sel_neg))]
        tst_pairs = np.concatenate([tst_pos, tst_neg]); tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))]

        feats = FEATS + ["metapath_coauthor"]
        fitted = {n: BASELINES[n]().fit(raw, train_pos) for n in feats}
        fmat = lambda pr: {n: np.asarray(fitted[n].score(pr), dtype=np.float64) for n in feats}
        sel_f = fmat(sel_pairs); tst_f = fmat(tst_pairs)

        # min-max norm fit on SELECT (mirrors the submission pipeline)
        norm = {}
        for n in feats:
            lo, hi = sel_f[n].min(), sel_f[n].max()
            norm[n] = (lo, hi - lo if hi > lo else 1.0)
        nz = lambda d, n: np.clip((d[n] - norm[n][0]) / norm[n][1], 0, 1)

        def blend(d):
            return sum(w * nz(d, n) for w, n in zip(INIT_W, FEATS))

        sel_b, tst_b = blend(sel_f), blend(tst_f)
        sel_inv = np.maximum.reduce([sel_f[n] for n in FEATS]) <= args.eps
        tst_inv = np.maximum.reduce([tst_f[n] for n in FEATS]) <= args.eps

        # (A) blend only
        thr = _best_macro_f1_threshold(sel_y, sel_b).threshold
        a_sel = f1_score(sel_y, (sel_b >= thr).astype(int), average="macro")
        a_test = f1_score(tst_y, (tst_b >= thr).astype(int), average="macro")

        # (B) gated rescue: tune coauthor cutoff on SELECT (bar = SELECT baseline)
        best = (a_sel, None)
        cand = np.unique(np.quantile(sel_f["metapath_coauthor"][sel_inv], np.linspace(0.5, 0.9999, 60)))
        cand = cand[cand > 0]
        for c in cand:
            sp = (sel_b >= thr).astype(int)
            sp[sel_inv & (sel_f["metapath_coauthor"] >= c)] = 1
            m = f1_score(sel_y, sp, average="macro")
            if m > best[0]:
                best = (m, c)
        cutoff = best[1]
        if cutoff is not None:
            tp = (tst_b >= thr).astype(int)
            tp[tst_inv & (tst_f["metapath_coauthor"] >= cutoff)] = 1
            b_test = f1_score(tst_y, tp, average="macro")
            n_flip = int((tst_inv & (tst_f["metapath_coauthor"] >= cutoff)).sum())
            flip_prec = tst_y[tst_inv & (tst_f["metapath_coauthor"] >= cutoff)].mean()
        else:
            b_test, n_flip, flip_prec = a_test, 0, float("nan")

        # (C) global add: tune weight w on SELECT
        bestc = (-1, 0.0, 0.0)
        for w in np.linspace(0, 1.0, 21):
            s = sel_b + w * nz(sel_f, "metapath_coauthor")
            t = _best_macro_f1_threshold(sel_y, s).threshold
            m = f1_score(sel_y, (s >= t).astype(int), average="macro")
            if m > bestc[0]:
                bestc = (m, w, t)
        _, wbest, tbest = bestc
        c_test = f1_score(tst_y, ((tst_b + wbest * nz(tst_f, "metapath_coauthor")) >= tbest).astype(int), average="macro")

        print(f"seed {seed}: (A) blend={a_test:.4f}  "
              f"(B) rescue={b_test:.4f} [+{b_test-a_test:+.4f}, flip {n_flip} @prec {flip_prec:.2f}]  "
              f"(C) global w={wbest:.2f}={c_test:.4f} [{c_test-a_test:+.4f}]")


if __name__ == "__main__":
    main()

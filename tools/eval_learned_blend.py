"""Does a LEARNED combiner over an EXPANDED structural metapath set beat the fixed
3-feature blend on the honest held-out TEST?

The leaderboard champion is 0.2*jaccard + 0.4*metapath_ra + 0.4*metapath_cocite with a
global threshold. Two untested questions:
  1. do the OTHER structural metapaths (aa, cite2, bibcoup, common_neighbors, pref,
     popularity, feature_sim) carry visible-pair signal the fixed blend misses?
  2. does LEARNING the combination (logistic = low-capacity/transferable; GBDT/MLP =
     higher-capacity reference) beat the hand-set linear weights?
All weights/thresholds are chosen on `select`; macro-F1 reported on the untouched
`test`. A linear (logistic) win should transfer to public like the blend (no free
per-node embeddings to overfit), unlike the concat-fusion GNN.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config  # noqa: E402
from src.baselines import BASELINES  # noqa: E402
from src.data import load_raw  # noqa: E402
from src.metrics import _best_macro_f1_threshold  # noqa: E402
from src.splits import NegativeSampler  # noqa: E402
from tools.eval_fusion_holdout import three_way_split, FEATS, INIT_W  # noqa: E402

EXPANDED = ["jaccard", "metapath_ra", "metapath_cocite", "metapath_aa",
            "metapath_cite2", "metapath_bibcoup", "common_neighbors",
            "adamic_adar", "resource_allocation", "pref_attach",
            "popularity", "feature_sim"]


def best_thr_macro(y, s):
    t = _best_macro_f1_threshold(y, s).threshold
    return t, f1_score(y, (s >= t).astype(int), average="macro")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--gbdt", action="store_true", help="also try a GBDT reference")
    args = ap.parse_args()

    rows = {"blend": [], "logistic": [], "gbdt": []}
    for seed in args.seeds:
        cfg = config.Config(seed=seed); config.set_seed(cfg.seed)
        raw = load_raw()
        train_pos, sel_pos, tst_pos = three_way_split(raw, seed=seed)
        sampler = NegativeSampler(raw, raw.train_refs, seed=cfg.seed)
        # train negatives (2x), select/test negatives (1x)
        tr_neg = sampler.sample_random(np.repeat(train_pos[:, 0], 2))
        sel_neg = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])
        tr_pairs = np.concatenate([train_pos, tr_neg]); tr_y = np.r_[np.ones(len(train_pos)), np.zeros(len(tr_neg))]
        sel_pairs = np.concatenate([sel_pos, sel_neg]); sel_y = np.r_[np.ones(len(sel_pos)), np.zeros(len(sel_neg))]
        tst_pairs = np.concatenate([tst_pos, tst_neg]); tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))]

        fitted = {n: BASELINES[n]().fit(raw, train_pos) for n in EXPANDED}

        def mat(pairs):
            return np.stack([np.asarray(fitted[n].score(pairs), dtype=np.float64) for n in EXPANDED], axis=1)

        Xtr, Xsel, Xtst = mat(tr_pairs), mat(sel_pairs), mat(tst_pairs)
        lo = Xtr.min(0); hi = Xtr.max(0); rng = np.where(hi > lo, hi - lo, 1.0)
        nz = lambda X: np.clip((X - lo) / rng, 0, 1)
        Xtr, Xsel, Xtst = nz(Xtr), nz(Xsel), nz(Xtst)
        idx = {n: i for i, n in enumerate(EXPANDED)}

        # baseline: fixed 3-feature blend
        wfix = np.zeros(len(EXPANDED))
        for w, n in zip(INIT_W, FEATS):
            wfix[idx[n]] = w
        sb = Xsel @ wfix; tb = Xtst @ wfix
        t, _ = best_thr_macro(sel_y, sb)
        rows["blend"].append(f1_score(tst_y, (tb >= t).astype(int), average="macro"))

        # logistic (low-capacity, transferable)
        clf = LogisticRegression(max_iter=2000, C=1.0)
        clf.fit(Xtr, tr_y)
        sp = clf.predict_proba(Xsel)[:, 1]; tp = clf.predict_proba(Xtst)[:, 1]
        t, _ = best_thr_macro(sel_y, sp)
        rows["logistic"].append(f1_score(tst_y, (tp >= t).astype(int), average="macro"))

        if args.gbdt:
            from sklearn.ensemble import HistGradientBoostingClassifier
            g = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                               max_depth=4, l2_regularization=1.0)
            g.fit(Xtr, tr_y)
            sp = g.predict_proba(Xsel)[:, 1]; tp = g.predict_proba(Xtst)[:, 1]
            t, _ = best_thr_macro(sel_y, sp)
            rows["gbdt"].append(f1_score(tst_y, (tp >= t).astype(int), average="macro"))

        msg = f"seed {seed}: blend={rows['blend'][-1]:.4f}  logistic={rows['logistic'][-1]:.4f}"
        if args.gbdt:
            msg += f"  gbdt={rows['gbdt'][-1]:.4f}"
        print(msg, flush=True)

    print("\nMEAN over seeds:")
    for k, v in rows.items():
        if v:
            print(f"  {k:9s} TEST macro-F1 = {np.mean(v):.4f}  (delta vs blend {np.mean(v)-np.mean(rows['blend']):+.4f})")


if __name__ == "__main__":
    main()

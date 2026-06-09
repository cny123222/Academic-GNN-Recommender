"""Does a user-based-CF "co-citing author" signal rescue structurally-invisible positives?

v14's coauthor channel rescues invisibles via SOCIAL ties (a's coauthors who cite p).
A distinct, orthogonal signal is BEHAVIORAL: authors a'' who cite the SAME papers as a
(citation-similar, not necessarily coauthors) and who also cite p -- classic user-based
collaborative filtering for citation rec. We test, training-free, on the honest held-out
TEST split's invisible subset (no jaccard/metapath_ra/metapath_cocite overlap). If the
top-k precision clears ~0.5 (vs coauthor's AUC 0.5 here), a sharp co-citing-author INSTANCE
channel is worth building; if it stays near base-rate, the invisible ceiling holds.
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config  # noqa: E402
from src.baselines import BASELINES  # noqa: E402
from src.data import load_raw  # noqa: E402
from src.metrics import ranking_metrics  # noqa: E402
from src.splits import NegativeSampler  # noqa: E402
from tools.eval_fusion_holdout import three_way_split, FEATS  # noqa: E402


def topk_precision(y, score, fracs=(0.02, 0.05, 0.1, 0.2)):
    rng = np.random.default_rng(0)
    order = np.lexsort((rng.random(len(score)), -score))
    return {f: y[order[:max(1, int(len(order) * f))]].mean() for f in fracs}


def main():
    cfg = config.Config(seed=0); config.set_seed(0)
    raw = load_raw()
    train_pos, _, tst_pos = three_way_split(raw, seed=0)
    sampler = NegativeSampler(raw, raw.train_refs, seed=cfg.seed)
    tst_neg = sampler.sample_random(tst_pos[:, 0])
    tst_pairs = np.concatenate([tst_pos, tst_neg])
    tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))]

    fitted = {n: BASELINES[n]().fit(raw, train_pos) for n in FEATS}
    fmat = lambda pr: np.stack([np.asarray(fitted[n].score(pr), dtype=np.float64) for n in FEATS], axis=1)
    invisible = fmat(tst_pairs).max(axis=1) <= 1e-6
    yi = tst_y[invisible]; inv = tst_pairs[invisible]
    base = yi.mean()
    print(f"invisible subset: {invisible.sum()} pairs, base positive rate={base:.4f}", flush=True)

    # train-only author->ref-set and paper->citing-authors
    a_refs = defaultdict(set); p_authors = defaultdict(list)
    for a, p in train_pos:
        a_refs[int(a)].add(int(p)); p_authors[int(p)].append(int(a))

    n_cnt = np.zeros(len(inv)); n_jac = np.zeros(len(inv)); n_maxj = np.zeros(len(inv))
    for i, (a, p) in enumerate(inv):
        a = int(a); p = int(p)
        ar = a_refs.get(a)
        if not ar:
            continue
        best = 0.0; jsum = 0.0; cnt = 0
        for a2 in p_authors.get(p, ()):           # authors who cite p (train)
            if a2 == a:
                continue
            r2 = a_refs.get(a2)
            if not r2:
                continue
            inter = len(ar & r2)
            if inter > 0:
                j = inter / len(ar | r2)
                cnt += 1; jsum += j; best = max(best, j)
        n_cnt[i] = cnt; n_jac[i] = jsum; n_maxj[i] = best

    for name, sc in [("CO-CITE-AUTHOR count (sharing>=1 ref)", n_cnt),
                     ("CO-CITE-AUTHOR sum-jaccard", n_jac),
                     ("CO-CITE-AUTHOR max-jaccard", n_maxj)]:
        try:
            auc = ranking_metrics(yi, sc)["roc_auc"]
        except Exception:
            auc = float("nan")
        tp = topk_precision(yi, sc)
        ptxt = "  ".join(f"top{int(f*100)}%={v:.3f}" for f, v in tp.items())
        nz = np.mean(sc > 0)
        print(f"\n{name}\n  AUC={auc:.4f} (base={base:.3f}) nonzero={nz:.3f}  precision: {ptxt}", flush=True)
    print("\n(>0.5 top-k precision on the nonzero head would justify a sharp co-citing-author "
          "instance channel; ~base-rate means the invisible ceiling holds.)", flush=True)


if __name__ == "__main__":
    main()

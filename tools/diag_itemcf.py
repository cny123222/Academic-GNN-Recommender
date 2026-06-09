"""Item-based-CF complement to the co-citing-author (user-CF) channel.

v19's co-citing-author channel rescues invisibles via SIMILAR AUTHORS (users who cite like a,
who also cite p). The symmetric, orthogonal signal is item-based CF: papers q that a already
references which are CO-CITED with p (i.e. share many citers with p). If a cites q and q~p,
a likely cites p. We test training-free on the honest TEST invisible subset, and crucially
ALSO on the slice v19 still can't see (no co-citing author), to confirm the signal is additive.

For each unique target p: cocite_count[q] = #authors citing BOTH q and p (from train). Then
score(a,p) = max_{q in refs(a)} jaccard(citers(q), citers(p)) and a count variant. If top-k
precision on the v19-blind slice clears ~0.5, a 4th sharp instance channel is worth building.
"""
from __future__ import annotations

import os
import sys
import time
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


def report(name, yi, sc, base):
    try:
        auc = ranking_metrics(yi, sc)["roc_auc"]
    except Exception:
        auc = float("nan")
    tp = topk_precision(yi, sc)
    ptxt = "  ".join(f"top{int(f*100)}%={v:.3f}" for f, v in tp.items())
    print(f"{name}\n  AUC={auc:.4f} (base={base:.3f}) nonzero={np.mean(sc > 0):.3f}  precision: {ptxt}",
          flush=True)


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

    # train-only: author->ref-set, paper->citing-authors (citers)
    a_refs = defaultdict(set); p_cit = defaultdict(set)
    for a, p in train_pos:
        a_refs[int(a)].add(int(p)); p_cit[int(p)].add(int(a))

    # ---- v19 co-citing-author (user-CF) max-jaccard, to identify the slice v19 still misses ----
    t0 = time.time()
    usercf = np.zeros(len(inv))
    for i, (a, p) in enumerate(inv):
        a = int(a); ar = a_refs.get(a)
        if not ar:
            continue
        best = 0.0
        for a2 in p_cit.get(int(p), ()):
            if a2 == a:
                continue
            r2 = a_refs.get(a2)
            if r2:
                inter = len(ar & r2)
                if inter:
                    best = max(best, inter / len(ar | r2))
        usercf[i] = best
    blind = usercf <= 0.0                      # pairs with NO co-citing author -> v19 still blind
    print(f"user-CF (v19) computed {time.time()-t0:.1f}s; v19-blind slice = {blind.mean():.3f} of invisible "
          f"({int(blind.sum())} pairs, base pos={yi[blind].mean():.4f})", flush=True)

    # ---- item-CF: papers a references that are co-cited with p (share citers) ----
    t0 = time.time()
    icf_maxj = np.zeros(len(inv)); icf_cnt = np.zeros(len(inv))
    cap = 4000                                 # cap citer-set size for the popular-paper jaccard
    for i, (a, p) in enumerate(inv):
        a = int(a); p = int(p)
        ar = a_refs.get(a); cp = p_cit.get(p)
        if not ar or not cp:
            continue
        ncp = len(cp)
        best = 0.0; cnt = 0
        for q in ar:
            cq = p_cit.get(q)
            if not cq:
                continue
            inter = len(cq & cp)
            if inter:
                cnt += 1
                j = inter / (len(cq) + ncp - inter)
                if j > best:
                    best = j
        icf_maxj[i] = best; icf_cnt[i] = cnt
    print(f"item-CF computed {time.time()-t0:.1f}s\n", flush=True)

    print("=== on FULL invisible subset ===", flush=True)
    report("ITEM-CF max co-citation jaccard", yi, icf_maxj, base)
    report("ITEM-CF co-cited-ref count", yi, icf_cnt, base)
    print("\n=== on v19-BLIND slice (no co-citing author) -- this is what a 4th channel must rescue ===",
          flush=True)
    yb = yi[blind]; bb = yb.mean()
    report("ITEM-CF max co-citation jaccard", yb, icf_maxj[blind], bb)
    report("ITEM-CF co-cited-ref count", yb, icf_cnt[blind], bb)
    print("\n(>0.5 top-k precision on the v19-blind slice -> build a sharp item-CF instance channel.)",
          flush=True)


if __name__ == "__main__":
    main()

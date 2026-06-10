"""Coauthor-graph user-CF: citers of p who share many COAUTHORS with a (same community).

v19's co-citing-author channel weights citers of p by shared REFERENCES (behavioural CF). This tests
the orthogonal social-structural variant: citers a2 of p weighted by jaccard(coauthors(a), coauthors(a2))
-- "would-be collaborators" in the same community who cite p. Distinct from the DIRECT 1-hop coauthor
channel (a2 need not be a's coauthor) and from ref-jaccard. Apply the v19-predictive bar: top-2%
precision > 0.5 on the FULL invisible subset means it's worth building as a sharp instance channel.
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

    a_refs = defaultdict(set); p_cit = defaultdict(list)
    for a, p in train_pos:
        a_refs[int(a)].add(int(p)); p_cit[int(p)].append(int(a))
    coauth = defaultdict(set)
    for u, v in raw.coauthor:
        coauth[int(u)].add(int(v)); coauth[int(v)].add(int(u))

    t0 = time.time()
    usercf = np.zeros(len(inv), bool); co1 = np.zeros(len(inv), bool)
    ca_max = np.zeros(len(inv), np.float32)
    for i, (a, p) in enumerate(inv):
        a = int(a); p = int(p)
        ar = a_refs.get(a); citers = p_cit.get(p, [])
        ca = coauth.get(a, set())
        if ca.intersection(citers):
            co1[i] = True
        best = 0.0; seen_ref = False
        for a2 in citers:
            if a2 == a:
                continue
            r2 = a_refs.get(a2)
            if r2 and ar and (ar & r2):
                seen_ref = True
            c2 = coauth.get(a2)
            if c2 and ca:
                inter = len(ca & c2)
                if inter:
                    j = inter / len(ca | c2)
                    if j > best:
                        best = j
        ca_max[i] = best
        usercf[i] = seen_ref
    v19blind = (~usercf) & (~co1)
    print(f"computed {time.time()-t0:.1f}s; v19-blind = {v19blind.mean():.3f} of invisible "
          f"({int(v19blind.sum())} pairs, base pos={yi[v19blind].mean():.4f})", flush=True)

    print("\n=== coauthor-jaccard-citer on FULL invisible subset ===", flush=True)
    report("COAUTHOR-CITER max jaccard", yi, ca_max, base)
    yb = yi[v19blind]; bb = yb.mean()
    print("\n=== coauthor-jaccard-citer on v19-BLIND slice ===", flush=True)
    report("COAUTHOR-CITER max jaccard", yb, ca_max[v19blind], bb)
    print("\n(top-2% > 0.5 on FULL invisible -> build it; ~base on blind -> redundant with v19.)",
          flush=True)


if __name__ == "__main__":
    main()

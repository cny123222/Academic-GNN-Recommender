"""Does a CONTENT-similar citer of p rescue the slice v19 still misses?

v19's co-citing-author channel finds citers of p that share REFERENCES with a (behavioural CF).
On the v19-blind slice (invisible AND no co-citing-author AND no 1-hop coauthor) there are still
citers of p -- they just share no refs with a. But some may be CONTENT-similar to a (similar research
profile) even with zero ref overlap -> an orthogonal signal. Connector = author a2 citing p, weighted
by cosine(a_prof[a], a_prof[a2]) where a_prof = mean feature of the author's referenced papers.
Training-free test on the honest TEST invisible subset and the v19-blind slice; if top-k precision on
the blind slice clears ~0.5, build a sharp content-citer instance channel; else content is exhausted.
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

    # L2-normalized author content profile (mean of referenced paper features)
    pf = raw.paper_feature.numpy() if hasattr(raw.paper_feature, "numpy") else np.asarray(raw.paper_feature)
    a_prof = np.zeros((raw.num_authors, pf.shape[1]), dtype=np.float32)
    for a, ps in a_refs.items():
        a_prof[a] = pf[list(ps)].mean(0)
    nrm = np.linalg.norm(a_prof, axis=1, keepdims=True)
    a_prof = a_prof / np.clip(nrm, 1e-8, None)

    t0 = time.time()
    usercf = np.zeros(len(inv), bool); co1 = np.zeros(len(inv), bool)
    cc_max = np.zeros(len(inv), np.float32)
    for i, (a, p) in enumerate(inv):
        a = int(a); p = int(p)
        ar = a_refs.get(a); citers = p_cit.get(p, [])
        c1 = coauth.get(a, set())
        if c1.intersection(citers):
            co1[i] = True
        va = a_prof[a]
        best = 0.0; seen_ref = False
        for a2 in citers:
            if a2 == a:
                continue
            r2 = a_refs.get(a2)
            if r2 and ar and (ar & r2):
                seen_ref = True
            sim = float(va @ a_prof[a2])
            if sim > best:
                best = sim
        cc_max[i] = best
        usercf[i] = seen_ref
    v19blind = (~usercf) & (~co1)
    print(f"computed {time.time()-t0:.1f}s; v19-blind = {v19blind.mean():.3f} of invisible "
          f"({int(v19blind.sum())} pairs, base pos={yi[v19blind].mean():.4f})", flush=True)

    print("\n=== content-similar-citer on FULL invisible subset ===", flush=True)
    report("CONTENT-CITER max cosine", yi, cc_max, base)
    yb = yi[v19blind]; bb = yb.mean()
    print("\n=== content-similar-citer on v19-BLIND slice (what a 4th channel must rescue) ===", flush=True)
    report("CONTENT-CITER max cosine", yb, cc_max[v19blind], bb)
    print("\n(>0.5 top-k precision on the v19-blind slice -> build a sharp content-citer channel.)",
          flush=True)


if __name__ == "__main__":
    main()

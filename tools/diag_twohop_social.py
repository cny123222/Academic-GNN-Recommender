"""Does a 2-hop SOCIAL signal (a's coauthor's-coauthor who cites p) rescue the slice v19 misses?

v19 channels: citation (A-ref-P-cite-P), 1-hop coauthor (A-coauthor-A-cite-P), co-citing-author
(citation-behaviour CF). All exhausted on the "v19-blind" slice = structurally invisible AND no
co-citing author AND no 1-hop coauthor citing p. A 2-hop social tie is INDEPENDENT of citation
behaviour, so it may be nonzero exactly where the CF channels are zero. Training-free test on the
honest TEST invisible subset; if top-k precision on the v19-blind slice clears ~0.5, build a 4th
sharp instance channel; if it's ~base-rate, the remaining invisibles are genuinely unrecoverable.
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

    a_refs = defaultdict(set); p_cit = defaultdict(set)
    for a, p in train_pos:
        a_refs[int(a)].add(int(p)); p_cit[int(p)].add(int(a))
    coauth = defaultdict(set)
    for u, v in raw.coauthor:
        coauth[int(u)].add(int(v)); coauth[int(v)].add(int(u))

    t0 = time.time()
    usercf = np.zeros(len(inv), bool); co1 = np.zeros(len(inv), bool)
    tw_cnt = np.zeros(len(inv)); tw_str = np.zeros(len(inv))
    for i, (a, p) in enumerate(inv):
        a = int(a); p = int(p)
        ar = a_refs.get(a); citers = p_cit.get(p, set())
        # co-citing-author present? (v19 user-CF channel)
        if ar:
            for a2 in citers:
                if a2 != a and a_refs.get(a2) and (ar & a_refs[a2]):
                    usercf[i] = True; break
        c1 = coauth.get(a, set())
        # 1-hop coauthor citing p? (v19 social channel)
        if c1 & citers:
            co1[i] = True
        # 2-hop coauthors (coauthor-of-coauthor), excluding self + 1-hop
        two = set()
        for c in c1:
            two |= coauth.get(c, set())
        two -= c1; two.discard(a)
        hit = two & citers
        tw_cnt[i] = len(hit)
        # strength = sum over 2-hop hits of #bridges (how many of a's coauthors link to that citer)
        if hit:
            s = 0
            for h in hit:
                s += len(coauth.get(h, set()) & c1)
            tw_str[i] = s
    blind = invisible.copy()  # placeholder; compute v19-blind mask on the invisible array
    v19blind = (~usercf) & (~co1)
    print(f"computed {time.time()-t0:.1f}s; v19-blind (no co-citing-author AND no 1-hop coauthor) = "
          f"{v19blind.mean():.3f} of invisible ({int(v19blind.sum())} pairs, base pos={yi[v19blind].mean():.4f})",
          flush=True)

    print("\n=== 2-hop social on FULL invisible subset ===", flush=True)
    report("TWO-HOP count (2-hop coauthors citing p)", yi, tw_cnt, base)
    report("TWO-HOP bridge-strength", yi, tw_str, base)
    yb = yi[v19blind]; bb = yb.mean()
    print("\n=== 2-hop social on v19-BLIND slice (what a 4th channel must rescue) ===", flush=True)
    report("TWO-HOP count", yb, tw_cnt[v19blind], bb)
    report("TWO-HOP bridge-strength", yb, tw_str[v19blind], bb)
    print("\n(>0.5 top-k precision on the v19-blind slice -> build a 2-hop social instance channel.)",
          flush=True)


if __name__ == "__main__":
    main()

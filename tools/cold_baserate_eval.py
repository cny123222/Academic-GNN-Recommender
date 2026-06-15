"""DECISIVE test: does content injection on the cold region help GLOBAL macro-F1
at the BOARD's realistic base rates?

My earlier cold_holdout.py built a 50/50 cold subgroup, where content (auc 0.843)
beats CNS (auc 0.802). But the teammate's experiments.md proved content RESCUE
hurts board macro-F1 because the disconnected region is mostly NEGATIVE -- under a
global threshold, lifting cold negatives off the floor drags in false positives.

The truth is in between. Reconstruct the holdout at the board's real mix:
  - overall pos rate ~0.495, ~58.5% disconnected (diag_board_dist.py)
  - => disconnected pos rate ~0.20, connected pos rate ~0.91
and ask the only question that matters: starting from a CNS-like structural score,
does blending content on the disconnected region RAISE or LOWER the single-threshold
global macro-F1?
"""
from __future__ import annotations

import dataclasses
import sys
import time
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, ".")
from src.data import load_raw                       # noqa: E402
from src.baselines import BASELINES                 # noqa: E402
from src.metrics import thresholded_metrics, ranking_metrics, threshold_for_pos_rate  # noqa: E402

SEED = 0
COLD_PAPER_FRAC = 0.10
WARM_FRAC = 0.06
COLD_POS_RATE = 0.20      # board-realistic disconnected positive rate
WARM_POS_RATE = 0.91      # => overall ~0.495 at 58.5% disconnected
DISC_SHARE = 0.585


def main():
    rng = np.random.default_rng(SEED)
    raw = load_raw()
    refs = raw.train_refs.astype(np.int64)
    P = raw.num_papers
    refcnt = np.bincount(refs[:, 1], minlength=P)
    eligible = np.where(refcnt >= 2)[0]
    cold_papers = rng.choice(eligible, size=int(len(eligible) * COLD_PAPER_FRAC), replace=False)
    cold_set = np.zeros(P, dtype=bool); cold_set[cold_papers] = True

    is_cold_edge = cold_set[refs[:, 1]]
    cold_pos_all = refs[is_cold_edge]
    graph_refs = refs[~is_cold_edge]

    # warm holdout (connected positives)
    order = np.argsort(graph_refs[:, 0], kind="stable")
    gr = graph_refs[order]
    _, starts, counts = np.unique(gr[:, 0], return_index=True, return_counts=True)
    warm_mask = np.zeros(len(gr), dtype=bool)
    for s, c in zip(starts, counts):
        if c < 3:
            continue
        k = max(1, int(round(c * WARM_FRAC))); k = min(k, c - 1)
        warm_mask[s + rng.permutation(c)[:k]] = True
    warm_pos = gr[warm_mask]
    train_pos = gr[~warm_mask]

    # mask citation edges touching cold papers
    cit = np.asarray(raw.citation).astype(np.int64)
    keep = ~(cold_set[cit[:, 0]] | cold_set[cit[:, 1]])
    raw_masked = dataclasses.replace(raw, citation=cit[keep])

    # ---- size the subgroups to board proportions & base rates ----
    # warm fixed by available warm positives; derive the rest
    n_warm_pos = len(warm_pos)
    n_warm = int(round(n_warm_pos / WARM_POS_RATE))
    n_warm_neg = n_warm - n_warm_pos
    n_total = int(round(n_warm / (1 - DISC_SHARE)))
    n_cold = n_total - n_warm
    n_cold_pos = int(round(n_cold * COLD_POS_RATE))
    n_cold_neg = n_cold - n_cold_pos
    n_cold_pos = min(n_cold_pos, len(cold_pos_all))
    cold_pos = cold_pos_all[rng.permutation(len(cold_pos_all))[:n_cold_pos]]

    known = set((refs[:, 0] * P + refs[:, 1]).tolist())

    def rand_neg(n, author_pool):
        a = author_pool[rng.integers(0, len(author_pool), size=n)].astype(np.int64)
        p = rng.integers(0, P, size=n)
        for _ in range(6):
            bad = np.array([(aa * P + pp) in known for aa, pp in zip(a, p)])
            if not bad.any():
                break
            p[bad] = rng.integers(0, P, size=int(bad.sum()))
        return np.stack([a, p], axis=1)

    cold_neg = rand_neg(n_cold_neg, cold_pos[:, 0] if len(cold_pos) else refs[:, 0])
    warm_neg = rand_neg(n_warm_neg, warm_pos[:, 0])

    pairs = np.concatenate([cold_pos, cold_neg, warm_pos, warm_neg])
    y = np.concatenate([np.ones(len(cold_pos)), np.zeros(len(cold_neg)),
                        np.ones(len(warm_pos)), np.zeros(len(warm_neg))]).astype(int)
    print(f"cold: {len(cold_pos)}+/{len(cold_neg)}- (pos={len(cold_pos)/max(len(cold_pos)+len(cold_neg),1):.2f})  "
          f"warm: {len(warm_pos)}+/{len(warm_neg)}- (pos={len(warm_pos)/(len(warm_pos)+len(warm_neg)):.2f})", flush=True)
    print(f"overall pos={y.mean():.3f}  disc_share={(len(cold_pos)+len(cold_neg))/len(y):.3f}\n", flush=True)

    # ---- board-computable connectivity detector ----
    a2p = defaultdict(set)
    for a, p in train_pos:
        a2p[int(a)].add(int(p))
    pnb = defaultdict(set)
    for x, yy in cit[keep]:
        pnb[int(x)].add(int(yy)); pnb[int(yy)].add(int(x))

    def connected(a, p):
        refs_a = a2p.get(a)
        if not refs_a:
            return False
        if p in refs_a:
            return True
        nb = pnb.get(p)
        return bool(nb) and len(refs_a & nb) > 0

    disc = np.array([not connected(int(a), int(p)) for a, p in pairs], dtype=bool)
    print(f"detector: disc_detected={disc.mean():.3f}\n", flush=True)

    # ---- scores ----
    S = np.asarray(BASELINES["metapath_ra"]().fit(raw_masked, train_pos).score(pairs), dtype=np.float64)
    C = np.asarray(BASELINES["feat_sim_max"]().fit(raw_masked, train_pos).score(pairs), dtype=np.float64)

    def rn(s, m=None):
        out = np.zeros(len(s)); idx = np.arange(len(s)) if m is None else np.where(m)[0]
        if len(idx): out[idx] = (rankdata(s[idx]) - 1) / max(len(idx) - 1, 1)
        return out

    def gmf1(score):
        thr = threshold_for_pos_rate(score, y.mean())
        return thresholded_metrics(y, score, threshold=thr)["macro_f1"]

    Sg = rn(S)
    base = gmf1(Sg)
    print(f"{'method':40s} {'GLOBAL_mF1':>10s}  delta", flush=True)
    print(f"{'CNS-proxy (structural) only':40s} {base:10.4f}   --", flush=True)
    print(f"{'content only':40s} {gmf1(rn(C)):10.4f}", flush=True)

    # regime-split: keep structural on connected; blend content into disconnected
    for w in [0.2, 0.4, 0.6, 0.8, 1.0]:
        sc = Sg.copy()
        # within disconnected region, blend rank(struct) and rank(content)
        sd = (1 - w) * rn(S, disc)[disc] + w * rn(C, disc)[disc]
        sc[disc] = sd
        m = gmf1(sc)
        print(f"{'split: struct|(1-w)struct+w*content w='+str(w):40s} {m:10.4f}   {m-base:+.4f}", flush=True)


if __name__ == "__main__":
    main()

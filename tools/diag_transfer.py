"""Diagnose the held-out -> board attenuation (held-out +0.0009 -> board +0.00001).

Compares the CHAMPION's behaviour on the held-out test split vs the board test set (raw.test_refs):
  1. connectivity mix (connected vs disconnected) -- is the board structurally easier?
  2. score distribution + boundary mass -- how many pairs are actually 'swingable' (near 0.5)?
  3. F1 sensitivity -- how much does flipping N boundary pairs move F1 on the held-out set, and what
     fraction of the board that N corresponds to.
If the board's swingable mass is a tiny fraction (vs held-out), boundary-level model gains can't move
the board F1 and we must change predictions on a LARGE population (new method), not reshuffle the edge.
"""
from __future__ import annotations
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from collections import defaultdict
from src import config  # noqa: E402
from src.data import load_raw  # noqa: E402
from src.splits import NegativeSampler  # noqa: E402
from src.metrics import threshold_for_pos_rate  # noqa: E402
from tools.eval_cnsgnn import build_overlap, build_coauthor, build_cociteauthor  # noqa: E402
from tools.eval_fusion_holdout import three_way_split  # noqa: E402


def connectivity(pairs, a2p, p2p, cite_deg, coauth, refdeg, p2a):
    _, ov = build_overlap(pairs, a2p, p2p, cite_deg)
    _, co = build_coauthor(pairs, coauth, a2p, refdeg)
    _, cca, _ = build_cociteauthor(pairs, a2p, p2a)
    return (ov + co + cca) > 0


def f1_at(y, score, thr):
    pred = (score >= thr).astype(int)
    tp = np.sum((pred == 1) & (y == 1)); fp = np.sum((pred == 1) & (y == 0))
    fn = np.sum((pred == 0) & (y == 1)); tn = np.sum((pred == 0) & (y == 0))
    f1p = 2 * tp / (2 * tp + fp + fn + 1e-9)
    f1n = 2 * tn / (2 * tn + fp + fn + 1e-9)
    return 0.5 * (f1p + f1n)


def main():
    cfg = config.Config(seed=0); config.set_seed(0)
    raw = load_raw()
    train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)

    a2p = defaultdict(set)
    for a, p in train_pos:
        a2p[int(a)].add(int(p))
    a2p = dict(a2p)
    p2a = defaultdict(list)
    for a, ps in a2p.items():
        for p in ps:
            p2a[int(p)].append(a)
    p2a = dict(p2a)
    p2p = defaultdict(list)
    for u, v in raw.citation:
        p2p[int(u)].append(int(v)); p2p[int(v)].append(int(u))
    p2p = {k: np.array(sorted(set(v))) for k, v in p2p.items()}
    cite_deg = np.ones(raw.num_papers)
    for k, v in p2p.items():
        cite_deg[k] = len(v)
    coauth = defaultdict(set)
    for u, v in raw.coauthor:
        coauth[int(u)].add(int(v)); coauth[int(v)].add(int(u))
    coauth = {k: np.array(sorted(v)) for k, v in coauth.items()}
    refdeg = np.ones(raw.num_authors)
    for a, ps in a2p.items():
        refdeg[a] = len(ps)

    # ---- held-out test pairs (random negs, 50/50) ----
    sampler = NegativeSampler(raw, raw.train_refs, seed=cfg.seed)
    sampler.sample_random(sel_pos[:, 0])
    tst_neg = sampler.sample_random(tst_pos[:, 0])
    ho_pairs = np.concatenate([tst_pos, tst_neg])
    ho_conn = connectivity(ho_pairs, a2p, p2p, cite_deg, coauth, refdeg, p2a)
    ho = np.load("logs/cv_ref.npz")
    ho_score = ho["tst"].mean(0)            # champion held-out score (3-seed mean)
    ho_y = ho["tst_y"]

    # ---- board test pairs (raw.test_refs, no labels) ----
    bd_pairs = np.asarray(raw.test_refs)
    bd_conn = connectivity(bd_pairs, a2p, p2p, cite_deg, coauth, refdeg, p2a)
    bd_score = np.load("logs/pool_cv.npz")["seed_scores"].mean(0)

    print("================= CONNECTIVITY MIX =================", flush=True)
    print(f"held-out: n={len(ho_conn)}  connected={ho_conn.mean():.3f}", flush=True)
    print(f"board:    n={len(bd_conn)}  connected={bd_conn.mean():.3f}", flush=True)
    # connectivity within positives vs the board (held-out splits 50/50 pos)
    print(f"held-out positives connected={ho_conn[ho_y == 1].mean():.3f}  "
          f"negatives connected={ho_conn[ho_y == 0].mean():.3f}", flush=True)

    print("\n================= SCORE / BOUNDARY MASS =================", flush=True)
    for nm, sc in (("held-out", ho_score), ("board", bd_score)):
        near = np.mean((sc > 0.4) & (sc < 0.6))
        near2 = np.mean((sc > 0.45) & (sc < 0.55))
        print(f"{nm}: mean={sc.mean():.3f}  sharp[0.4,0.6]={near:.4f}  tight[0.45,0.55]={near2:.4f}  "
              f"frac>0.5={np.mean(sc > 0.5):.3f}", flush=True)

    print("\n================= F1 SENSITIVITY (held-out, flip K boundary wrong->right) =================",
          flush=True)
    thr_ho = threshold_for_pos_rate(ho_score, 0.4952)
    base_f1 = f1_at(ho_y, ho_score, thr_ho)
    wrong = (ho_score >= thr_ho) != (ho_y == 1)
    idx = np.where(wrong)[0]
    for N in (200, 1000, 1584):
        order = idx[np.argsort(np.abs(ho_score[idx] - thr_ho))][:N]
        sc2 = ho_score.copy()
        sc2[order] = np.where(ho_y[order] == 1, thr_ho + 0.5, thr_ho - 0.5)
        d = f1_at(ho_y, sc2, thr_ho) - base_f1
        print(f"flip {N} -> dF1={d:+.5f}   (that N = {N/len(bd_conn)*100:.4f}% of the board's "
              f"{len(bd_conn)} pairs)", flush=True)
    print(f"\nholdout base F1={base_f1:.4f}  board is {len(bd_conn)/len(ho_conn):.1f}x larger", flush=True)


if __name__ == "__main__":
    main()

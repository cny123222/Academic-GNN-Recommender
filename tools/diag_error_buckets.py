"""Bucket the champion's held-out errors by pair connectivity.

Reconstructs the exact 3-way test split + random negatives used by tools/eval_cnsgnn.py
(seed 0), recomputes each test pair's connector counts (citation overlap, coauthor,
cociteauthor), loads a dumped held-out score (default cv_ref = champion crossview+struct,
3-seed mean), and reports where the macro-F1 errors live:

  - CONNECTED   = has >=1 connector on any channel (the model's "sharp" support)
  - DISCONNECTED = empty connector set on every channel (relies on the content branch only)

For each bucket: count, positive rate, AUC, and error rate at the global select-tuned
threshold. Tells us whether the residual gap is connected-pair MISRANKING (targetable by a
stronger connected-pair model) or DISCONNECTED positives (structurally unrecoverable).
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from collections import defaultdict

from src import config  # noqa: E402
from src.data import load_raw  # noqa: E402
from src.metrics import _best_macro_f1_threshold, ranking_metrics, thresholded_metrics  # noqa: E402
from src.splits import NegativeSampler  # noqa: E402
from tools.eval_cnsgnn import build_overlap, build_coauthor, build_cociteauthor  # noqa: E402
from tools.eval_fusion_holdout import three_way_split  # noqa: E402


def main():
    dump = sys.argv[1] if len(sys.argv) > 1 else "cv_ref"
    cfg = config.Config(seed=0); config.set_seed(0)
    raw = load_raw()
    train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)

    sampler = NegativeSampler(raw, raw.train_refs, seed=cfg.seed)
    sampler.sample_random(sel_pos[:, 0])                       # consume sel stream (match eval order)
    tst_neg = sampler.sample_random(tst_pos[:, 0])
    tst_pairs = np.concatenate([tst_pos, tst_neg])
    tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))]

    # graph dicts from TRAIN positives only (matches eval)
    a2p = defaultdict(set)
    for a, p in train_pos:
        a2p[int(a)].add(int(p))
    a2p = dict(a2p)
    p2a = defaultdict(list)
    for a, ps in a2p.items():
        for p in ps:
            p2a[p].append(a)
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
    author_refdeg = np.ones(raw.num_authors)
    for a, ps in a2p.items():
        author_refdeg[a] = len(ps)

    _, ov_cnt = build_overlap(tst_pairs, a2p, p2p, cite_deg)
    _, co_cnt = build_coauthor(tst_pairs, coauth, a2p, author_refdeg)
    _, cca_cnt, _ = build_cociteauthor(tst_pairs, a2p, p2a)
    n_conn = ov_cnt + co_cnt + cca_cnt                         # any-channel connector count
    connected = n_conn > 0

    d = np.load(f"logs/{dump}.npz")
    tst = d["tst"].mean(0)                                     # 3-seed mean test scores
    sel = d["sel"].mean(0); sel_y = d["sel_y"]
    thr = _best_macro_f1_threshold(sel_y, sel).threshold
    pred = (tst >= thr).astype(int)

    print(f"dump={dump}  thr={thr:.4f}  n_test={len(tst_y)}", flush=True)
    print(f"overall mF1={thresholded_metrics(tst_y, tst, threshold=thr)['macro_f1']:.4f} "
          f"auc={ranking_metrics(tst_y, tst)['roc_auc']:.4f}", flush=True)
    print(f"connected fraction={connected.mean():.4f}", flush=True)

    for name, m in (("CONNECTED", connected), ("DISCONNECTED", ~connected)):
        y = tst_y[m]; s = tst[m]; pr = pred[m]
        if len(y) == 0:
            continue
        err = (pr != y)
        fp = int(((pr == 1) & (y == 0)).sum()); fn = int(((pr == 0) & (y == 1)).sum())
        auc = ranking_metrics(y, s)["roc_auc"] if 0 < y.mean() < 1 else float("nan")
        print(f"\n[{name}] n={len(y)} ({len(y)/len(tst_y):.1%})  pos_rate={y.mean():.3f}  "
              f"auc={auc:.4f}", flush=True)
        print(f"   errors={err.sum()} ({err.mean():.3%})  FP={fp}  FN={fn}  "
              f"share_of_all_errors={err.sum()/max((pred!=tst_y).sum(),1):.1%}", flush=True)

    # among CONNECTED, split by connector count to see if MORE connectors => better ranked
    print("\n--- CONNECTED, by connector-count bucket ---", flush=True)
    for lo, hi in [(1, 1), (2, 3), (4, 7), (8, 1000)]:
        m = (n_conn >= lo) & (n_conn <= hi)
        y = tst_y[m]; s = tst[m]; pr = pred[m]
        if len(y) < 50:
            continue
        err = (pr != y)
        auc = ranking_metrics(y, s)["roc_auc"] if 0 < y.mean() < 1 else float("nan")
        print(f"  conn in [{lo},{hi}]: n={len(y)} pos={y.mean():.3f} auc={auc:.4f} err={err.mean():.3%}",
              flush=True)


if __name__ == "__main__":
    main()

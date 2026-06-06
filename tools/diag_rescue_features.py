"""Can ANY cheap signal rescue structurally-invisible positives with HIGH precision?

diag_invisible.py showed the GNN ranks invisible-positives (AUC 0.915) but only at
42% precision in its top-5% -- too low, so flipping lowers macro-F1. The only way to
gain leaderboard score is a signal that gives nonzero, HIGH-PRECISION evidence on
invisible pairs (no 2-hop citation path, no common neighbour). We test, training-free:
  - CONTENT: cosine(paper_feature[p], centroid of papers author a cites)
  - COAUTHOR: fraction of a's coauthors who cite p
on the invisible subset of the honest held-out TEST split. If either gives clearly
higher top-k precision than the GNN's 42%, a high-precision rescue feature is feasible
(and can be fed into the blend/GNN). If all stay ~base-rate, the ceiling is fundamental.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config  # noqa: E402
from src.baselines import BASELINES  # noqa: E402
from src.data import load_raw  # noqa: E402
from src.metrics import ranking_metrics  # noqa: E402
from src.splits import NegativeSampler  # noqa: E402
from tools.eval_fusion_holdout import three_way_split, FEATS, INIT_W  # noqa: E402


def topk_precision(y, score, fracs=(0.02, 0.05, 0.1, 0.2)):
    # RANDOM tie-breaking: ranking by argsort alone leaks when many scores tie
    # (e.g. all-zero) because positives are concatenated first -> argsort returns
    # them first and fakes high precision (same leak class as the RRF tie-break).
    rng = np.random.default_rng(0)
    order = np.lexsort((rng.random(len(score)), -score))
    out = {}
    for f in fracs:
        k = max(1, int(len(order) * f))
        out[f] = y[order[:k]].mean()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = config.Config(seed=args.seed)
    config.set_seed(cfg.seed)
    raw = load_raw()
    train_pos, _, tst_pos = three_way_split(raw, seed=args.seed)
    sampler = NegativeSampler(raw, raw.train_refs, seed=cfg.seed)
    tst_neg = sampler.sample_random(tst_pos[:, 0])
    tst_pairs = np.concatenate([tst_pos, tst_neg])
    tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))]

    fitted = {n: BASELINES[n]().fit(raw, train_pos) for n in FEATS}
    fmat = lambda pr: np.stack([np.asarray(fitted[n].score(pr), dtype=np.float64) for n in FEATS], axis=1)
    tst_raw = fmat(tst_pairs)
    invisible = tst_raw.max(axis=1) <= args.eps
    yi = tst_y[invisible]
    inv_pairs = tst_pairs[invisible]
    base = yi.mean()
    print(f"invisible subset: {invisible.sum()} pairs, base positive rate={base:.4f}")

    # author cited-paper centroid (from TRAIN positives only -- no leakage)
    pf = raw.paper_feature.numpy() if torch.is_tensor(raw.paper_feature) else np.asarray(raw.paper_feature)
    cent = np.zeros((raw.num_authors, pf.shape[1]), dtype=np.float64)
    cnt = np.zeros(raw.num_authors)
    np.add.at(cent, train_pos[:, 0], pf[train_pos[:, 1]])
    np.add.at(cnt, train_pos[:, 0], 1.0)
    cent /= np.maximum(cnt[:, None], 1.0)
    cn = cent / (np.linalg.norm(cent, axis=1, keepdims=True) + 1e-9)
    pn = pf / (np.linalg.norm(pf, axis=1, keepdims=True) + 1e-9)
    content = (cn[inv_pairs[:, 0]] * pn[inv_pairs[:, 1]]).sum(1)

    # coauthor signal: fraction of a's coauthors who cite p (from train refs).
    # NOTE: raw exposes `coauthor` (not `coauthor_edges`); using the wrong name
    # silently leaves this all-zero and the old argsort then leaked positives.
    from collections import defaultdict
    coauth = defaultdict(set)
    ce = np.asarray(raw.coauthor)
    for u, v in ce:
        coauth[int(u)].add(int(v)); coauth[int(v)].add(int(u))
    cites = defaultdict(set)
    for a, p in train_pos:
        cites[int(a)].add(int(p))
    co_score = np.zeros(len(inv_pairs))
    for i, (a, p) in enumerate(inv_pairs):
        cos = coauth.get(int(a))
        if not cos:
            continue
        hit = sum(1 for c in cos if int(p) in cites.get(c, ()))
        co_score[i] = hit / len(cos)

    for name, sc in [("CONTENT (cos to cited centroid)", content),
                     ("COAUTHOR (frac coauthors citing p)", co_score)]:
        try:
            auc = ranking_metrics(yi, sc)["roc_auc"]
        except Exception:
            auc = float("nan")
        tp = topk_precision(yi, sc)
        ptxt = "  ".join(f"top{int(f*100)}%={v:.3f}" for f, v in tp.items())
        print(f"\n{name}\n  AUC={auc:.4f} (base={base:.3f})  precision: {ptxt}")
    print("\n(>0.42 top-5% precision would beat the GNN; precision must clear ~0.5+ to "
          "make a rescue flip net-positive for macro-F1.)")


if __name__ == "__main__":
    main()

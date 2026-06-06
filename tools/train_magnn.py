"""Honest training harness for the MAGNN-style metapath GNN.

Protocol (identical in spirit to tools/train_residual_gnn.py):
  * message-passing graph = val_random's REDUCED train graph (held-out val
    positives excluded -> no leakage),
  * train BCE on train positives + random negatives (test-matched),
  * model selection on val_random MACRO-F1 (the leaderboard metric), 5 seeds.

This is a GNN-DOMINANT model: the decoder runs purely on learned embeddings
(no structural residual head). Goal of Phase 1: beat the old HGNN's ~0.905 on
val_random and get as close to the heuristic (~0.94) as a learned GNN can.
"""
from __future__ import annotations

import argparse
import copy
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config  # noqa: E402
from src.data import build_hetero_data, load_raw  # noqa: E402
from src.metrics import _best_macro_f1_threshold, ranking_metrics, thresholded_metrics  # noqa: E402
from src.models.magnn import MetapathGNN  # noqa: E402
from src.splits import NegativeSampler, make_val_random  # noqa: E402


def _edge(pairs, device):
    return torch.as_tensor(pairs.T, dtype=torch.long, device=device)


def _author_feat_init(raw, train_pos):
    feat = torch.zeros(raw.num_authors, raw.feat_dim)
    cnt = torch.zeros(raw.num_authors, 1)
    a = torch.as_tensor(train_pos[:, 0], dtype=torch.long)
    p = torch.as_tensor(train_pos[:, 1], dtype=torch.long)
    feat.index_add_(0, a, raw.paper_feature[p])
    cnt.index_add_(0, a, torch.ones(len(a), 1))
    return feat / cnt.clamp(min=1.0)


def run_seed(args, seed):
    cfg = config.Config(seed=seed)
    config.set_seed(cfg.seed)
    device = cfg.resolved_device()
    raw = load_raw()

    train_pos, vr_pairs, vr_y = make_val_random(raw, cfg)
    data = build_hetero_data(raw, ref_edges=train_pos, device=device)

    sampler = NegativeSampler(raw, train_pos, seed=cfg.seed)
    anchor = np.repeat(train_pos[:, 0], args.neg_ratio)
    # mix hard (structurally-close) negatives so the GNN learns to separate
    # warm false-positives from warm true-positives -- the region where the
    # macro-F1 threshold sits (LightGCN/SGL/Paths2Pair-style hard negatives).
    n_hard = int(round(len(anchor) * args.hard_frac))
    parts = []
    if n_hard > 0:
        parts.append(sampler.sample_hard(anchor[:n_hard]))
    if n_hard < len(anchor):
        parts.append(sampler.sample_random(anchor[n_hard:]))
    train_neg = np.concatenate(parts, axis=0)

    if args.loss == "bpr":
        # pairwise: align one negative per positive (anchor order == positives)
        pos_rep = np.repeat(train_pos, args.neg_ratio, axis=0)
        bpr_pos = torch.as_tensor(pos_rep.T, dtype=torch.long, device=device)
        bpr_neg = torch.as_tensor(train_neg.T, dtype=torch.long, device=device)
    train_pairs = np.concatenate([train_pos, train_neg], axis=0)
    train_y = np.concatenate(
        [np.ones(len(train_pos)), np.zeros(len(train_neg))]
    ).astype(np.float32)

    model = MetapathGNN(
        num_authors=raw.num_authors, num_papers=raw.num_papers,
        paper_in_dim=raw.feat_dim, hidden=args.hidden, out_dim=args.out_dim,
        author_in_dim=256, cite_hops=args.cite_hops, heads=args.heads,
        dropout=args.dropout, use_degree=not args.no_degree,
        use_coauthor=args.coauthor, l2_normalize=args.l2norm,
        author_feat_init=_author_feat_init(raw, train_pos),
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    tr_edge = _edge(train_pairs, device)
    tr_yt = torch.as_tensor(train_y, dtype=torch.float, device=device)
    vr_edge = _edge(vr_pairs, device)

    best = (-1.0, -1, -1.0)
    for ep in range(args.epochs):
        model.train(); opt.zero_grad()
        z = model.encode(data)
        if args.loss == "bpr":
            diff = model.score(z, bpr_pos) - model.score(z, bpr_neg)
            loss = -F.logsigmoid(diff).mean()
        else:
            loss = F.binary_cross_entropy_with_logits(model.score(z, tr_edge), tr_yt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()

        model.eval()
        with torch.no_grad():
            zz = model.encode(data)
            s = torch.sigmoid(model.score(zz, vr_edge)).cpu().numpy()
        thr = _best_macro_f1_threshold(vr_y, s).threshold
        mf1 = thresholded_metrics(vr_y, s, threshold=thr)["macro_f1"]
        auc = ranking_metrics(vr_y, s)["roc_auc"]
        if mf1 > best[0]:
            best = (mf1, ep, auc)
        if args.verbose and (ep % 5 == 0 or mf1 >= best[0]):
            mark = "  *" if (mf1, ep, auc) == best else ""
            print(f"  ep {ep:03d} loss={loss.item():.4f} vr_mF1={mf1:.4f} "
                  f"vr_auc={auc:.4f}{mark}")
        if ep - best[1] >= args.patience:
            break
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--out-dim", type=int, default=128)
    ap.add_argument("--cite-hops", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--neg-ratio", type=int, default=2)
    ap.add_argument("--hard-frac", type=float, default=0.0,
                    help="fraction of training negatives drawn as hard (neighbourhood) negatives")
    ap.add_argument("--loss", choices=["bce", "bpr"], default="bce")
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--no-degree", action="store_true",
                    help="disable the learnable hub-degree attention term")
    ap.add_argument("--coauthor", action="store_true",
                    help="Phase 2: add A-coauthor-A metapath + semantic attention")
    ap.add_argument("--l2norm", action="store_true",
                    help="L2-normalize author/paper embeddings before the decoder")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    print(f"MAGNN cite_hops={args.cite_hops} heads={args.heads} hidden={args.hidden} "
          f"dropout={args.dropout} wd={args.wd} degree={not args.no_degree} "
          f"coauthor={args.coauthor} neg_ratio={args.neg_ratio} "
          f"hard_frac={args.hard_frac} loss={args.loss}")
    results = []
    for seed in args.seeds:
        mf1, ep, auc = run_seed(args, seed)
        print(f"seed {seed}: best vr_macroF1={mf1:.4f} @ep{ep} (auc={auc:.4f})")
        results.append(mf1)
    arr = np.array(results)
    print(f"\nval_random macro_f1: mean={arr.mean():.4f} std={arr.std():.4f} "
          f"min={arr.min():.4f} max={arr.max():.4f}  (old HGNN ~0.905, heuristic ~0.94)")


if __name__ == "__main__":
    main()

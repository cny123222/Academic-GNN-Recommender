"""Heuristic-into-GNN fusion: train the MAGNN with the explicit structural
metapath scores fed INTO the model, so the GNN drives the prediction while
preserving the heuristic's macro-F1.

Two fusion modes (--mode):
  * residual: logit = struct_head(feats, init to v10 blend) + gate*MLP(GNN emb),
    gate init 0 -> starts at the heuristic (~0.942), GNN adds a correction.
  * concat:   decoder MLP sees [GNN emb parts, BN(struct feats)] jointly and can
    combine them NON-linearly (a convex blend cannot) -- use the heuristic's sharp
    boundary where it helps and the GNN's superior ranking (AUC ~0.978) elsewhere.

Honest protocol: features + graph fit on val_random's reduced (held-out) train
graph; selection on val_random MACRO-F1. Reports the GNN's contribution.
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
from src.baselines import BASELINES  # noqa: E402
from src.data import build_hetero_data, load_raw  # noqa: E402
from src.metrics import _best_macro_f1_threshold, ranking_metrics, thresholded_metrics  # noqa: E402
from src.models.magnn import MetapathGNN  # noqa: E402
from src.splits import NegativeSampler, make_val_random  # noqa: E402

FEATS = ["jaccard", "metapath_ra", "metapath_cocite"]
INIT_W = [0.2, 0.4, 0.4]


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["residual", "concat"], default="concat")
    ap.add_argument("--epochs", type=int, default=700)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--cite-hops", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--neg-ratio", type=int, default=2)
    ap.add_argument("--coauthor", action="store_true")
    ap.add_argument("--l2norm", action="store_true")
    ap.add_argument("--patience", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    cfg = config.Config(seed=args.seed)
    config.set_seed(cfg.seed)
    device = cfg.resolved_device()
    print(f"device={device} mode={args.mode} l2norm={args.l2norm} coauthor={args.coauthor}")
    raw = load_raw()
    train_pos, vr_pairs, vr_y = make_val_random(raw, cfg)
    data = build_hetero_data(raw, ref_edges=train_pos, device=device)

    fitted = {n: BASELINES[n]().fit(raw, train_pos) for n in FEATS}
    sampler = NegativeSampler(raw, train_pos, seed=cfg.seed)
    anchor = np.repeat(train_pos[:, 0], args.neg_ratio)
    train_neg = sampler.sample_random(anchor)
    train_pairs = np.concatenate([train_pos, train_neg], axis=0)
    train_y = np.concatenate([np.ones(len(train_pos)), np.zeros(len(train_neg))]).astype(np.float32)

    def fmat(pairs):
        return np.stack([np.asarray(fitted[n].score(pairs), dtype=np.float64) for n in FEATS], axis=1)

    tr_raw = fmat(train_pairs)
    lo = tr_raw.min(axis=0); hi = tr_raw.max(axis=0)
    rng = np.where(hi > lo, hi - lo, 1.0)
    norm = lambda m: np.clip((m - lo) / rng, 0.0, 1.0)
    tr_feat = norm(tr_raw)
    vr_feat = norm(fmat(vr_pairs))

    blend = (vr_feat * np.array(INIT_W)).sum(axis=1)
    thr0 = _best_macro_f1_threshold(vr_y, blend).threshold
    base_mf1 = thresholded_metrics(vr_y, blend, threshold=thr0)["macro_f1"]
    print(f"structural blend (init) val_random macro_f1={base_mf1:.4f} "
          f"auc={ranking_metrics(vr_y, blend)['roc_auc']:.4f}\n")

    residual = args.mode == "residual"
    model = MetapathGNN(
        num_authors=raw.num_authors, num_papers=raw.num_papers,
        paper_in_dim=raw.feat_dim, hidden=args.hidden, out_dim=args.hidden,
        author_in_dim=256, cite_hops=args.cite_hops, heads=args.heads,
        dropout=args.dropout, use_degree=True, use_coauthor=args.coauthor,
        l2_normalize=args.l2norm, author_feat_init=_author_feat_init(raw, train_pos),
        extra_feat_dim=len(FEATS), feat_residual=residual,
        feat_init_weights=INIT_W if residual else None,
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    tr_edge = _edge(train_pairs, device)
    tr_ft = torch.as_tensor(tr_feat, dtype=torch.float, device=device)
    tr_yt = torch.as_tensor(train_y, dtype=torch.float, device=device)
    vr_edge = _edge(vr_pairs, device)
    vr_ft = torch.as_tensor(vr_feat, dtype=torch.float, device=device)

    best = (-1.0, -1)
    for ep in range(args.epochs):
        model.train(); opt.zero_grad()
        z = model.encode(data)
        loss = F.binary_cross_entropy_with_logits(model.score(z, tr_edge, extra_feat=tr_ft), tr_yt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()

        model.eval()
        with torch.no_grad():
            s = torch.sigmoid(model.score(model.encode(data), vr_edge, extra_feat=vr_ft)).cpu().numpy()
        thr = _best_macro_f1_threshold(vr_y, s).threshold
        mf1 = thresholded_metrics(vr_y, s, threshold=thr)["macro_f1"]
        auc = ranking_metrics(vr_y, s)["roc_auc"]
        if mf1 > best[0]:
            best = (mf1, ep)
        if args.verbose and (ep % 10 == 0 or (mf1, ep) == best):
            extra = f" gate={float(model.gnn_gate):+.3f}" if residual else ""
            print(f"  ep {ep:03d} loss={loss.item():.4f} vr_mF1={mf1:.4f} vr_auc={auc:.4f}{extra}"
                  f"{'  *' if (mf1, ep) == best else ''}", flush=True)
        if ep - best[1] >= args.patience:
            print(f"early stop @ {ep}")
            break

    print(f"\nBEST val_random macro_f1={best[0]:.4f} @ep{best[1]}  "
          f"(structural init={base_mf1:.4f}, delta={best[0]-base_mf1:+.4f})")


if __name__ == "__main__":
    main()

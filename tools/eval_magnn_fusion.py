"""Honest Phase-3 check: does fusing the MAGNN's learned ranking with the
structural blend beat the blend alone on val_random macro-F1?

The MAGNN reaches AUC ~0.97 (> the structural blend's ~0.94) but lower macro-F1
because its scores are smooth (no sharp disconnected-pair boundary). If its
ranking signal is genuinely complementary near the decision boundary, a convex
blend ``(1-w)*struct + w*magnn`` could push macro-F1 above the blend-only
heuristic (v11's ~0.9412) -- the only honest way a GNN solution beats v11.

Protocol (no leakage): MAGNN graph + structural features fit on val_random's
reduced train graph; MAGNN scores taken at its best val_random-macro-F1 epoch;
both signals min-max normalized on the val pairs; fusion weight + threshold
searched on val_random (same selection protocol as v9/v10/v11). Reports the
blend-only baseline and the best fused macro-F1 with its weight.
"""
from __future__ import annotations

import argparse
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
INIT_W = np.array([0.2, 0.4, 0.4])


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


def _minmax(x):
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def macro_at_best(y, s):
    thr = _best_macro_f1_threshold(y, s).threshold
    return thresholded_metrics(y, s, threshold=thr)["macro_f1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=450)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--cite-hops", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--neg-ratio", type=int, default=2)
    ap.add_argument("--coauthor", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = config.Config(seed=args.seed)
    config.set_seed(cfg.seed)
    device = cfg.resolved_device()
    raw = load_raw()
    train_pos, vr_pairs, vr_y = make_val_random(raw, cfg)
    data = build_hetero_data(raw, ref_edges=train_pos, device=device)

    # ---- structural blend on val_random (fit on reduced train graph) ----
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
    vr_feat = np.clip((fmat(vr_pairs) - lo) / rng, 0.0, 1.0)
    blend = (vr_feat * INIT_W).sum(axis=1)
    blend_mf1 = macro_at_best(vr_y, blend)
    blend_auc = ranking_metrics(vr_y, blend)["roc_auc"]
    print(f"structural blend (v11-style): val_random mF1={blend_mf1:.4f} auc={blend_auc:.4f}")

    # ---- train MAGNN, keep scores at best val_random macro-F1 epoch ----
    model = MetapathGNN(
        num_authors=raw.num_authors, num_papers=raw.num_papers,
        paper_in_dim=raw.feat_dim, hidden=args.hidden, out_dim=args.hidden,
        author_in_dim=256, cite_hops=args.cite_hops, heads=args.heads,
        dropout=args.dropout, use_degree=True, use_coauthor=args.coauthor,
        author_feat_init=_author_feat_init(raw, train_pos),
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    tr_edge = _edge(train_pairs, device)
    tr_yt = torch.as_tensor(train_y, dtype=torch.float, device=device)
    vr_edge = _edge(vr_pairs, device)

    best_mf1, best_scores = -1.0, None
    for ep in range(args.epochs):
        model.train(); opt.zero_grad()
        z = model.encode(data)
        loss = F.binary_cross_entropy_with_logits(model.score(z, tr_edge), tr_yt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        model.eval()
        with torch.no_grad():
            s = torch.sigmoid(model.score(model.encode(data), vr_edge)).cpu().numpy()
        mf1 = macro_at_best(vr_y, s)
        if mf1 > best_mf1:
            best_mf1, best_scores = mf1, s.copy()

    magnn = best_scores
    magnn_auc = ranking_metrics(vr_y, magnn)["roc_auc"]
    print(f"MAGNN (coauthor={args.coauthor}): val_random mF1={best_mf1:.4f} auc={magnn_auc:.4f}")

    # ---- fusion search: (1-w)*blend_norm + w*magnn_norm ----
    bn, mn = _minmax(blend), _minmax(magnn)
    print("\nfusion search:")
    best = (blend_mf1, 0.0)
    for w in np.linspace(0.0, 0.6, 31):
        fused = (1 - w) * bn + w * mn
        mf1 = macro_at_best(vr_y, fused)
        if mf1 > best[0]:
            best = (mf1, w)
        if abs(w * 100 % 5) < 1e-6 or w in (0.0,):
            print(f"  w={w:.2f}  fused mF1={mf1:.4f}")
    print(f"\nBEST fused mF1={best[0]:.4f} @w={best[1]:.3f}  "
          f"(blend-only={blend_mf1:.4f}, delta={best[0]-blend_mf1:+.4f})")


if __name__ == "__main__":
    main()

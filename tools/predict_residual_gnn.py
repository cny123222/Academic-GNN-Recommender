"""Train the meta-path-residual GNN on the FULL train graph and write a test
submission. The honest val_random selection (tools/train_residual_gnn.py) found
the GNN correction stays beneficial for ~the first 30 epochs and then the free
author embeddings overfit; we therefore train a fixed, safe epoch budget here.

Produces a GNN-based submission that performs at the structural-blend level
(MAGNN/SEAL-style meta-path fusion), so the leaderboard-best solution is a GNN.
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
from src.metrics import _best_macro_f1_threshold, ranking_metrics, thresholded_metrics, threshold_for_pos_rate  # noqa: E402
from src.models.hgnn import HeteroRecommender  # noqa: E402
from src.splits import NegativeSampler, make_val_random  # noqa: E402
from src.predict import write_submission, save_scores  # noqa: E402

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
    ap.add_argument("--epochs", type=int, default=29)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--neg-ratio", type=int, default=1)
    ap.add_argument("--frac", type=float, default=0.48)
    ap.add_argument("--name", type=str, default="v11_residual_gnn")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = config.Config(seed=args.seed)
    config.set_seed(cfg.seed)
    device = cfg.resolved_device()
    print(f"device={device}")
    raw = load_raw()
    train_pos = raw.train_refs
    test_pairs = raw.test_refs

    data = build_hetero_data(raw, ref_edges=train_pos, device=device)
    fitted = {n: BASELINES[n]().fit(raw, train_pos) for n in FEATS}

    sampler = NegativeSampler(raw, raw.train_refs, seed=cfg.seed)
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
    te_feat = norm(fmat(test_pairs))

    # honest sanity on val_random (its reduced graph) -- not used for selection
    _, vr_pairs, vr_y = make_val_random(raw, cfg)

    model = HeteroRecommender(
        data.metadata(), num_authors=raw.num_authors, num_papers=raw.num_papers,
        paper_in_dim=raw.feat_dim, hidden_dim=args.hidden, out_dim=args.hidden,
        author_in_dim=256, num_layers=args.layers, dropout=args.dropout,
        use_attention=True, author_feat_init=_author_feat_init(raw, train_pos),
        extra_feat_dim=len(FEATS), feat_residual=True, feat_init_weights=INIT_W,
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    tr_edge = _edge(train_pairs, device)
    tr_ft = torch.as_tensor(tr_feat, dtype=torch.float, device=device)
    tr_yt = torch.as_tensor(train_y, dtype=torch.float, device=device)

    print(f"training {args.epochs} epochs on FULL graph (train_pairs={len(train_pairs)})")
    for ep in range(args.epochs):
        model.train(); opt.zero_grad()
        z = model.encode(data)
        loss = F.binary_cross_entropy_with_logits(model.score(z, tr_edge, extra_feat=tr_ft), tr_yt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if ep % 5 == 0 or ep == args.epochs - 1:
            print(f"  ep {ep:03d} loss={loss.item():.4f} gate={float(model.gnn_gate):+.3f}")

    model.eval()
    with torch.no_grad():
        z = model.encode(data)
        te_ft = torch.as_tensor(te_feat, dtype=torch.float, device=device)
        scores = np.zeros(len(test_pairs))
        bs = 200000
        for i in range(0, len(test_pairs), bs):
            pe = _edge(test_pairs[i:i+bs], device)
            ef = te_ft[i:i+bs]
            scores[i:i+bs] = torch.sigmoid(model.score(z, pe, extra_feat=ef)).cpu().numpy()

    thr = threshold_for_pos_rate(scores, args.frac)
    pred = (scores >= thr).astype(np.int64)
    save_scores(args.name, scores)
    path = write_submission(pred, name=args.name)
    print(f"\nfinal gate={float(model.gnn_gate):+.4f}  frac_pred_pos={pred.mean():.4f}")
    print(f"submission -> {path}")


if __name__ == "__main__":
    main()

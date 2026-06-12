"""Train the MAGNN-style metapath GNN on the FULL train graph and write a test
submission. This is the GNN-DOMINANT model (the GNN produces the embeddings that
drive the score), intended as the report centerpiece and a reproducible,
from-scratch heterogeneous GNN.

Honest val_random selection (tools/train_magnn.py, tools/eval_magnn_fusion.py)
shows the pure GNN reaches ~0.92 macro-F1 / 0.974 AUC -- it beats the old HGNN
(~0.905) but stays below the structural heuristic on the boundary-bound macro-F1
metric, and fusing it into the blend does not help. We therefore keep v11 as the
leaderboard best and only generate a MAGNN submission on request.

Use ``--residual`` to additionally fuse the v10 structural blend via a residual
head (Phase-3 fusion); off by default so the GNN drives the prediction.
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
from src.metrics import threshold_for_pos_rate  # noqa: E402
from src.models.magnn import MetapathGNN  # noqa: E402
from src.splits import NegativeSampler  # noqa: E402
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
    ap.add_argument("--epochs", type=int, default=700)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--cite-hops", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--neg-ratio", type=int, default=2)
    ap.add_argument("--coauthor", action="store_true")
    ap.add_argument("--l2norm", action="store_true")
    ap.add_argument("--fusion", choices=["none", "concat", "residual"], default="none",
                    help="heuristic-into-GNN fusion: concat (decoder sees struct feats) "
                         "beats the heuristic offline; residual = v11-style additive head")
    ap.add_argument("--frac", type=float, default=0.48)
    ap.add_argument("--name", type=str, default="magnn_gnn")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ens-seeds", type=int, nargs="+", default=None,
                    help="train one model per seed and average probabilities (overrides --seed)")
    ap.add_argument("--save-seed-scores", type=str, default=None,
                    help="save per-seed test probabilities to this npz (build_v22_pool.py member)")
    args = ap.parse_args()

    cfg = config.Config(seed=args.seed)
    config.set_seed(cfg.seed)
    device = cfg.resolved_device()
    print(f"device={device}")
    raw = load_raw()
    train_pos = raw.train_refs
    test_pairs = raw.test_refs
    data = build_hetero_data(raw, ref_edges=train_pos, device=device)

    sampler = NegativeSampler(raw, raw.train_refs, seed=cfg.seed)
    anchor = np.repeat(train_pos[:, 0], args.neg_ratio)
    train_neg = sampler.sample_random(anchor)
    train_pairs = np.concatenate([train_pos, train_neg], axis=0)
    train_y = np.concatenate([np.ones(len(train_pos)), np.zeros(len(train_neg))]).astype(np.float32)

    # optional structural features for fusion (concat or residual)
    tr_ft = te_ft = None
    extra_dim = 0
    residual = args.fusion == "residual"
    if args.fusion != "none":
        fitted = {n: BASELINES[n]().fit(raw, train_pos) for n in FEATS}

        def fmat(pairs):
            return np.stack([np.asarray(fitted[n].score(pairs), dtype=np.float64) for n in FEATS], axis=1)

        tr_raw = fmat(train_pairs)
        lo = tr_raw.min(axis=0); hi = tr_raw.max(axis=0)
        rng = np.where(hi > lo, hi - lo, 1.0)
        norm = lambda m: np.clip((m - lo) / rng, 0.0, 1.0)
        tr_ft = torch.as_tensor(norm(tr_raw), dtype=torch.float, device=device)
        te_ft = torch.as_tensor(norm(fmat(test_pairs)), dtype=torch.float, device=device)
        extra_dim = len(FEATS)

    tr_edge = _edge(train_pairs, device)
    tr_yt = torch.as_tensor(train_y, dtype=torch.float, device=device)
    seeds = args.ens_seeds if args.ens_seeds is not None else [args.seed]
    author_feat = _author_feat_init(raw, train_pos)

    seed_scores = []
    for sd in seeds:
        config.set_seed(sd)
        model = MetapathGNN(
            num_authors=raw.num_authors, num_papers=raw.num_papers,
            paper_in_dim=raw.feat_dim, hidden=args.hidden, out_dim=args.hidden,
            author_in_dim=256, cite_hops=args.cite_hops, heads=args.heads,
            dropout=args.dropout, use_degree=True, use_coauthor=args.coauthor,
            l2_normalize=args.l2norm, author_feat_init=author_feat,
            extra_feat_dim=extra_dim, feat_residual=residual,
            feat_init_weights=INIT_W if residual else None,
        ).to(device)

        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

        print(f"seed {sd}: training {args.epochs} epochs on FULL graph (train_pairs={len(train_pairs)}, "
              f"coauthor={args.coauthor}, fusion={args.fusion})", flush=True)
        for ep in range(args.epochs):
            model.train(); opt.zero_grad()
            z = model.encode(data)
            loss = F.binary_cross_entropy_with_logits(model.score(z, tr_edge, extra_feat=tr_ft), tr_yt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            if ep % 50 == 0 or ep == args.epochs - 1:
                print(f"  ep {ep:03d} loss={loss.item():.4f}", flush=True)

        model.eval()
        with torch.no_grad():
            z = model.encode(data)
            sc = np.zeros(len(test_pairs))
            bs = 200000
            for i in range(0, len(test_pairs), bs):
                pe = _edge(test_pairs[i:i + bs], device)
                ef = te_ft[i:i + bs] if te_ft is not None else None
                sc[i:i + bs] = torch.sigmoid(model.score(z, pe, extra_feat=ef)).cpu().numpy()
        seed_scores.append(sc)
        del model
        torch.cuda.empty_cache()

    scores = np.mean(seed_scores, axis=0)
    if args.save_seed_scores:
        np.savez(args.save_seed_scores, seed_scores=np.stack(seed_scores), bfrac=args.frac)
        print(f"saved {len(seed_scores)} seed scores -> {args.save_seed_scores}", flush=True)
    thr = threshold_for_pos_rate(scores, args.frac)
    pred = (scores >= thr).astype(np.int64)
    save_scores(args.name, scores)
    path = write_submission(pred, name=args.name)
    print(f"\nfrac_pred_pos={pred.mean():.4f}  submission -> {path}")


if __name__ == "__main__":
    main()

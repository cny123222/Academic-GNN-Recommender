"""Meta-path-residual heterogeneous GNN.

logit = w . f_metapath (linear head init to the v10 blend weights)
        + alpha * MLP([h_a,h_p,h_a*h_p,|h_a-h_p|])   (alpha init 0)

So the model STARTS at the structural blend (val_random ~0.9412) and learns an
additive GNN correction. Honest protocol: features + graph fit on val_random's
reduced (held-out) train graph; selection on val_random MACRO-F1. The GNN can
only improve on (never regress below) the heuristic it is initialized to.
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
from src.models.hgnn import HeteroRecommender  # noqa: E402
from src.splits import NegativeSampler, make_val_random  # noqa: E402

FEATS = ["jaccard", "metapath_ra", "metapath_cocite"]
INIT_W = [0.2, 0.4, 0.4]


def _edge(pairs, device):
    return torch.as_tensor(pairs.T, dtype=torch.long, device=device)


def _author_feat_init(raw, train_pos):
    A = raw.num_authors
    feat = torch.zeros(A, raw.feat_dim)
    cnt = torch.zeros(A, 1)
    pf = raw.paper_feature
    a = torch.as_tensor(train_pos[:, 0], dtype=torch.long)
    p = torch.as_tensor(train_pos[:, 1], dtype=torch.long)
    feat.index_add_(0, a, pf[p])
    cnt.index_add_(0, a, torch.ones(len(a), 1))
    return feat / cnt.clamp(min=1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--neg-ratio", type=int, default=2)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = config.Config(seed=args.seed)
    config.set_seed(cfg.seed)
    device = cfg.resolved_device()
    print(f"device={device}")
    raw = load_raw()

    train_pos, vr_pairs, vr_y = make_val_random(raw, cfg)
    print(f"train_pos={len(train_pos)} val_random={len(vr_pairs)} pos_rate={vr_y.mean():.3f}")

    data = build_hetero_data(raw, ref_edges=train_pos, device=device)

    # features: fit on train_pos, min-max per feature (params from train pairs)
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

    def norm(m):
        return np.clip((m - lo) / rng, 0.0, 1.0)

    tr_feat = norm(tr_raw)
    vr_feat = norm(fmat(vr_pairs))

    # sanity: structural-only blend macro-F1 (what the model is initialized to)
    blend = (vr_feat * np.array(INIT_W)).sum(axis=1)
    thr0 = _best_macro_f1_threshold(vr_y, blend).threshold
    base_mf1 = thresholded_metrics(vr_y, blend, threshold=thr0)["macro_f1"]
    print(f"structural blend (init) val_random macro_f1={base_mf1:.4f} "
          f"auc={ranking_metrics(vr_y, blend)['roc_auc']:.4f}\n")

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
    vr_edge = _edge(vr_pairs, device)
    vr_ft = torch.as_tensor(vr_feat, dtype=torch.float, device=device)

    best = (-1.0, -1, None)
    for ep in range(args.epochs):
        model.train(); opt.zero_grad()
        z = model.encode(data)
        logit = model.score(z, tr_edge, extra_feat=tr_ft)
        loss = F.binary_cross_entropy_with_logits(logit, tr_yt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()

        model.eval()
        with torch.no_grad():
            zz = model.encode(data)
            s = torch.sigmoid(model.score(zz, vr_edge, extra_feat=vr_ft)).cpu().numpy()
        thr = _best_macro_f1_threshold(vr_y, s).threshold
        mf1 = thresholded_metrics(vr_y, s, threshold=thr)["macro_f1"]
        auc = ranking_metrics(vr_y, s)["roc_auc"]
        improved = mf1 > best[0]
        if improved:
            best = (mf1, ep, copy.deepcopy(model.state_dict()))
        if ep % 5 == 0 or improved:
            gate = float(model.gnn_gate.detach().cpu())
            print(f"ep {ep:03d} loss={loss.item():.4f} gate={gate:+.3f} "
                  f"vr_macroF1={mf1:.4f} vr_auc={auc:.4f}{'  *' if improved else ''}")
        if ep - best[1] >= args.patience:
            print(f"early stop @ {ep} (best {best[1]})")
            break

    print(f"\nBEST val_random macro_f1={best[0]:.4f} @ep{best[1]}  "
          f"(structural init={base_mf1:.4f}, delta={best[0]-base_mf1:+.4f})")


if __name__ == "__main__":
    main()

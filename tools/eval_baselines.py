"""Classic external baselines evaluated on OUR held-out split, directly comparable
to the main table (M0-M4) and the TA baseline.

Currently supports LightGCN (He et al., 2020): bipartite ID-embedding GNN with no
feature transforms, trained with BPR, scored by dot-product sigmoid. The message-
passing graph + positives use the held-out TRAIN split (three_way_split seed 0);
scoring/labels use the identical select/test pairs as the main experiment.

Usage:
  python tools/eval_baselines.py --model lightgcn --ens-seeds 0 1 2 --dump lgcn_baseline
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config  # noqa: E402
from src.data import load_raw, build_hetero_data  # noqa: E402
from src.splits import NegativeSampler  # noqa: E402
from src.models.lightgcn import LightGCN, build_norm_adj  # noqa: E402
from src.models.hgnn import HeteroRecommender  # noqa: E402
from src.models.magnn import MetapathGNN  # noqa: E402
from tools.eval_fusion_holdout import three_way_split, _author_feat_init  # noqa: E402
from tools.run_experiments import report_full, fmt_metrics  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"

# per-model default hyperparameters (used when not overridden on the CLI)
DEFAULTS = {
    "lightgcn": {"epochs": 100, "lr": 1e-3, "wd": 1e-4},
    "hgnn": {"epochs": 400, "lr": 2e-3, "wd": 1e-4},
    "magnn": {"epochs": 400, "lr": 2e-3, "wd": 1e-4},
}


def run_lightgcn(raw, train_pos, sel_pairs, tst_pairs, sel_y, tst_y, args):
    adj = build_norm_adj(train_pos, raw.num_authors, raw.num_papers).to(DEV)
    sampler = NegativeSampler(raw, raw.train_refs, seed=args.split_seed)
    pos = torch.as_tensor(train_pos, dtype=torch.long, device=DEV)
    n_pos = pos.size(0)
    bs = min(args.batch, n_pos)
    sel_scores, tst_scores = [], []
    for sd in args.ens_seeds:
        config.set_seed(sd)
        model = LightGCN(raw.num_authors, raw.num_papers, dim=args.dim, num_layers=args.layers).to(DEV)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
        rng = np.random.default_rng(sd)
        t0 = time.time()
        for ep in range(args.epochs):
            model.train()
            perm = torch.as_tensor(rng.permutation(n_pos), dtype=torch.long, device=DEV)
            for st in range(0, n_pos, bs):
                opt.zero_grad()
                batch = pos[perm[st:st + bs]]
                neg_p = torch.as_tensor(rng.integers(0, raw.num_papers, size=batch.size(0)),
                                        dtype=torch.long, device=DEV)
                alle = model.propagate(adj)
                ae, pe = model.author_paper(alle)
                ea = ae[batch[:, 0]]
                ps = (ea * pe[batch[:, 1]]).sum(-1)
                ns = (ea * pe[neg_p]).sum(-1)
                loss = -F.logsigmoid(ps - ns).mean()
                loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            alle = model.propagate(adj)
            ae, pe = model.author_paper(alle)

            def score(pairs):
                a = torch.as_tensor(pairs[:, 0], dtype=torch.long, device=DEV)
                p = torch.as_tensor(pairs[:, 1], dtype=torch.long, device=DEV)
                return torch.sigmoid((ae[a] * pe[p]).sum(-1)).cpu().numpy()

            ss, ts = score(sel_pairs), score(tst_pairs)
        m = report_full(sel_y, tst_y, ss, ts)
        print(f"  seed {sd}: " + fmt_metrics(m) + f"  ({time.time()-t0:.1f}s)", flush=True)
        sel_scores.append(ss); tst_scores.append(ts)
    return sel_scores, tst_scores


def _run_feature_gnn(make_model, raw, train_pos, sel_pairs, tst_pairs, sel_y, tst_y, args):
    """Shared BCE trainer for feature-based heterogeneous GNNs (HGNN / MAGNN).

    ``make_model(data, base_feat)`` returns a model whose ``encode(data)`` and
    ``score(z, edge)`` follow the project convention (extra_feat_dim=0)."""
    data = build_hetero_data(raw, ref_edges=train_pos, device=DEV)
    base_feat = _author_feat_init(raw, train_pos).to(DEV)
    sampler = NegativeSampler(raw, raw.train_refs, seed=args.split_seed)

    def edge(pairs):
        return torch.as_tensor(pairs.T, dtype=torch.long, device=DEV)

    sel_e, tst_e = edge(sel_pairs), edge(tst_pairs)
    anchors = np.repeat(train_pos[:, 0], args.neg_ratio)
    sel_scores, tst_scores = [], []
    for sd in args.ens_seeds:
        config.set_seed(sd)
        model = make_model(data, base_feat).to(DEV)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        tr_neg = sampler.sample_random(anchors)
        tr_pairs = np.concatenate([train_pos, tr_neg])
        tr_y = torch.as_tensor(np.r_[np.ones(len(train_pos)), np.zeros(len(tr_neg))],
                               dtype=torch.float, device=DEV)
        tr_e = edge(tr_pairs)
        t0 = time.time()
        for ep in range(args.epochs):
            model.train(); opt.zero_grad()
            logit = model.score(model.encode(data), tr_e)
            loss = F.binary_cross_entropy_with_logits(logit, tr_y)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
        model.eval()
        with torch.no_grad():
            z = model.encode(data)
            ss = torch.sigmoid(model.score(z, sel_e)).cpu().numpy()
            ts = torch.sigmoid(model.score(z, tst_e)).cpu().numpy()
        m = report_full(sel_y, tst_y, ss, ts)
        print(f"  seed {sd}: " + fmt_metrics(m) + f"  ({time.time()-t0:.1f}s)", flush=True)
        sel_scores.append(ss); tst_scores.append(ts)
    return sel_scores, tst_scores


def run_hgnn(raw, train_pos, sel_pairs, tst_pairs, sel_y, tst_y, args):
    def make(data, base_feat):
        return HeteroRecommender(
            data.metadata(), raw.num_authors, raw.num_papers, paper_in_dim=raw.feat_dim,
            hidden_dim=args.dim, out_dim=args.dim, author_in_dim=256, num_layers=2,
            dropout=0.2, use_attention=True, author_feat_init=base_feat, extra_feat_dim=0)
    return _run_feature_gnn(make, raw, train_pos, sel_pairs, tst_pairs, sel_y, tst_y, args)


def run_magnn(raw, train_pos, sel_pairs, tst_pairs, sel_y, tst_y, args):
    def make(data, base_feat):
        return MetapathGNN(
            num_authors=raw.num_authors, num_papers=raw.num_papers, paper_in_dim=raw.feat_dim,
            hidden=args.dim, out_dim=args.dim, author_in_dim=256, cite_hops=2, heads=4,
            dropout=0.2, use_degree=True, use_coauthor=True, l2_normalize=True,
            author_feat_init=base_feat, extra_feat_dim=0)
    return _run_feature_gnn(make, raw, train_pos, sel_pairs, tst_pairs, sel_y, tst_y, args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lightgcn", choices=["lightgcn", "hgnn", "magnn"])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--wd", type=float, default=None)
    ap.add_argument("--dim", type=int, default=64, help="lightgcn emb dim / hgnn hidden+out dim")
    ap.add_argument("--layers", type=int, default=3, help="lightgcn propagation layers")
    ap.add_argument("--neg-ratio", type=int, default=2, help="hgnn training negatives per positive")
    ap.add_argument("--batch", type=int, default=100_000)
    ap.add_argument("--ens-seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--dump", type=str, default=None)
    args = ap.parse_args()
    d = DEFAULTS[args.model]
    if args.epochs is None:
        args.epochs = d["epochs"]
    if args.lr is None:
        args.lr = d["lr"]
    if args.wd is None:
        args.wd = d["wd"]

    raw = load_raw()
    train_pos, sel_pos, tst_pos = three_way_split(raw, seed=args.split_seed)
    sampler = NegativeSampler(raw, raw.train_refs, seed=args.split_seed)
    sel_neg = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])
    sel_pairs = np.concatenate([sel_pos, sel_neg]); sel_y = np.r_[np.ones(len(sel_pos)), np.zeros(len(sel_neg))].astype(int)
    tst_pairs = np.concatenate([tst_pos, tst_neg]); tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)
    print(f"[{args.model}] train={len(train_pos)} select={len(sel_pairs)} test={len(tst_pairs)} | device={DEV}", flush=True)

    if args.model == "lightgcn":
        sel_scores, tst_scores = run_lightgcn(raw, train_pos, sel_pairs, tst_pairs, sel_y, tst_y, args)
    elif args.model == "hgnn":
        sel_scores, tst_scores = run_hgnn(raw, train_pos, sel_pairs, tst_pairs, sel_y, tst_y, args)
    elif args.model == "magnn":
        sel_scores, tst_scores = run_magnn(raw, train_pos, sel_pairs, tst_pairs, sel_y, tst_y, args)

    sel_ens = np.mean(sel_scores, axis=0); tst_ens = np.mean(tst_scores, axis=0)
    m = report_full(sel_y, tst_y, sel_ens, tst_ens)
    print(f"\n{args.model} ENSEMBLE({len(args.ens_seeds)}): " + fmt_metrics(m), flush=True)
    if args.dump:
        os.makedirs("logs", exist_ok=True)
        np.savez(f"logs/{args.dump}.npz", sel=np.stack(sel_scores), tst=np.stack(tst_scores),
                 sel_y=sel_y, tst_y=tst_y)
        print(f"dumped -> logs/{args.dump}.npz", flush=True)


if __name__ == "__main__":
    main()

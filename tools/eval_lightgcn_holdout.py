"""LightGCN/BPR bipartite-embedding member for the diverse pool, honest 3-way held-out.

Classic LightGCN (arXiv:2002.02126) over the author-paper TRAIN bipartite graph:
pure collaborative-filtering inductive bias, completely different from the
meta-path-instance CNS-GNN family and from the full-graph MAGNN -- so its errors
should be decorrelated, which is what the v22 diverse pool needs (a member does
NOT have to win standalone, cf. fusion5 0.944 lifting the pool to 0.954).

Same split + same negative-sample sequence as tools/eval_cnsgnn.py /
tools/eval_fusion_holdout.py, so the dump is combine_ens.py-compatible.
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
from src.data import load_raw  # noqa: E402
from src.metrics import _best_macro_f1_threshold, ranking_metrics, thresholded_metrics  # noqa: E402
from src.models.lightgcn import LightGCN, build_norm_adj  # noqa: E402
from src.splits import NegativeSampler  # noqa: E402
from tools.eval_fusion_holdout import three_way_split  # noqa: E402


def macro(y, s, thr):
    return thresholded_metrics(y, s, threshold=thr)["macro_f1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--wd", type=float, default=1e-6)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--neg-ratio", type=int, default=2)
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--ens-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--dump", type=str, default=None)
    args = ap.parse_args()

    cfg = config.Config(seed=0); config.set_seed(0)
    device = cfg.resolved_device()
    raw = load_raw()
    train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
    print(f"train={len(train_pos)} select={len(sel_pos)} test={len(tst_pos)} device={device}", flush=True)

    # identical sampler sequence to eval_cnsgnn.py -> identical sel/tst pairs
    sampler = NegativeSampler(raw, raw.train_refs, seed=cfg.seed)
    sel_neg = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])
    sel_pairs = np.concatenate([sel_pos, sel_neg]); sel_y = np.r_[np.ones(len(sel_pos)), np.zeros(len(sel_neg))]
    tst_pairs = np.concatenate([tst_pos, tst_neg]); tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))]

    adj = build_norm_adj(train_pos, raw.num_authors, raw.num_papers).to(device)
    pos = torch.as_tensor(train_pos, dtype=torch.long, device=device)
    n_pos = pos.size(0)
    sel_a = torch.as_tensor(sel_pairs[:, 0], dtype=torch.long, device=device)
    sel_p = torch.as_tensor(sel_pairs[:, 1], dtype=torch.long, device=device)
    tst_a = torch.as_tensor(tst_pairs[:, 0], dtype=torch.long, device=device)
    tst_p = torch.as_tensor(tst_pairs[:, 1], dtype=torch.long, device=device)

    sel_list, tst_list = [], []
    for sd in args.ens_seeds:
        config.set_seed(sd)
        rng = np.random.default_rng(sd)
        model = LightGCN(raw.num_authors, raw.num_papers, args.dim, args.layers).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
        best = (-1.0, None, -1)
        for ep in range(args.epochs):
            model.train(); opt.zero_grad()
            neg_p = torch.as_tensor(rng.integers(0, raw.num_papers, size=(n_pos, args.neg_ratio)),
                                    dtype=torch.long, device=device)
            all_emb = model.propagate(adj)
            a_emb, p_emb = model.author_paper(all_emb)
            ea = a_emb[pos[:, 0]]
            pos_s = (ea * p_emb[pos[:, 1]]).sum(-1, keepdim=True)
            neg_s = (ea.unsqueeze(1) * p_emb[neg_p]).sum(-1)
            loss = -F.logsigmoid(pos_s - neg_s).mean()
            loss.backward(); opt.step()
            if ep % 5 == 0 or ep == args.epochs - 1:
                model.eval()
                with torch.no_grad():
                    all_emb = model.propagate(adj)
                    a_emb, p_emb = model.author_paper(all_emb)
                    ss = torch.sigmoid((a_emb[sel_a] * p_emb[sel_p]).sum(-1)).cpu().numpy()
                m = macro(sel_y, ss, _best_macro_f1_threshold(sel_y, ss).threshold)
                if m > best[0]:
                    with torch.no_grad():
                        ts = torch.sigmoid((a_emb[tst_a] * p_emb[tst_p]).sum(-1)).cpu().numpy()
                    best = (m, (ss.copy(), ts.copy()), ep)
                elif ep - best[2] >= args.patience:
                    break
        sel_s, tst_s = best[1]
        thr = _best_macro_f1_threshold(sel_y, sel_s).threshold
        print(f"  seed {sd}: best_ep={best[2]} select_mF1={best[0]:.4f} "
              f"TEST_mF1={macro(tst_y, tst_s, thr):.4f} "
              f"test_auc={ranking_metrics(tst_y, tst_s)['roc_auc']:.4f}", flush=True)
        sel_list.append(sel_s); tst_list.append(tst_s)

    ens = np.mean(tst_list, axis=0)
    thr = _best_macro_f1_threshold(sel_y, np.mean(sel_list, axis=0)).threshold
    print(f"ENSEMBLE({len(sel_list)}) TEST_mF1={macro(tst_y, ens, thr):.4f} "
          f"auc={ranking_metrics(tst_y, ens)['roc_auc']:.4f}", flush=True)
    if args.dump:
        np.savez(f"logs/{args.dump}.npz", sel=np.stack(sel_list), tst=np.stack(tst_list),
                 sel_y=sel_y, tst_y=tst_y)
        print(f"dumped {len(sel_list)} seeds -> logs/{args.dump}.npz", flush=True)


if __name__ == "__main__":
    main()

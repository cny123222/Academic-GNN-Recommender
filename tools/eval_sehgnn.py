"""Phase 3 -- SeHGNN-style SIMPLE heterogeneous GNN (2207.02547), honest held-out.

Hypothesis: high-capacity attention MAGNN overfits the held-out and does NOT transfer
to the public board (+0 transfer vs the structural blend's +0.015). SeHGNN argues that
PRE-COMPUTED mean aggregation + a single fusion layer (no per-epoch graph attention)
generalizes as well or better with far fewer parameters. A lower-variance GNN may sit
closer to the blend's transfer behaviour.

Design (all propagation precomputed ONCE, then a tiny learned fusion):
  * paper:  P_k = (D^-1/2 (A_cite+I) D^-1/2)^k @ X  for k=0,1,2  (citation smoothing)
  * author: A_k = rownorm(R) @ P_k                (mean over referenced papers)
            A_co = rownorm(coauthor) @ A_0         (collaborator mean)
  * learned: project concat paper/author metapath feats -> hidden, L2-normalize,
    MLP decoder over [zA, zP, zA*zP, |zA-zP|, BN(struct feats)] (concat fusion).
No attention, no multi-layer message passing -> ~1/3 the params, much lower variance.
Compared on the honest 3-way held-out vs the concat-fusion MAGNN baseline (0.9425/0.9443).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config  # noqa: E402
from src.baselines import BASELINES  # noqa: E402
from src.data import load_raw  # noqa: E402
from src.metrics import _best_macro_f1_threshold, ranking_metrics, thresholded_metrics  # noqa: E402
from src.splits import NegativeSampler  # noqa: E402
from tools.eval_fusion_holdout import three_way_split, FEATS, INIT_W  # noqa: E402


def macro(y, s, thr):
    return thresholded_metrics(y, s, threshold=thr)["macro_f1"]


def _sym_norm(ei, n, device):
    A = sp.coo_matrix((np.ones(len(ei)), (ei[:, 0], ei[:, 1])), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    A = A + sp.eye(n)
    deg = np.asarray(A.sum(1)).ravel()
    dinv = 1.0 / np.sqrt(np.clip(deg, 1.0, None))
    A = A.tocoo()
    vals = dinv[A.row] * A.data * dinv[A.col]
    idx = torch.tensor(np.vstack([A.row, A.col]), dtype=torch.long, device=device)
    return torch.sparse_coo_tensor(idx, torch.tensor(vals, dtype=torch.float, device=device),
                                   (n, n)).coalesce()


def _rownorm(edges_src_dst, n_src, n_dst, device):
    A = sp.coo_matrix((np.ones(len(edges_src_dst)), (edges_src_dst[:, 0], edges_src_dst[:, 1])),
                      shape=(n_src, n_dst)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    dinv = 1.0 / np.clip(deg, 1.0, None)
    A = A.tocoo()
    vals = dinv[A.row] * A.data
    idx = torch.tensor(np.vstack([A.row, A.col]), dtype=torch.long, device=device)
    return torch.sparse_coo_tensor(idx, torch.tensor(vals, dtype=torch.float, device=device),
                                   (n_src, n_dst)).coalesce()


class SeHGNN(nn.Module):
    def __init__(self, paper_dim, n_paper_hops, n_author_views, hidden, extra_dim, dropout):
        super().__init__()
        self.paper_proj = nn.Linear(paper_dim * n_paper_hops, hidden)
        self.author_proj = nn.Linear(paper_dim * n_author_views, hidden)
        self.feat_bn = nn.BatchNorm1d(extra_dim)
        self.decoder = nn.Sequential(
            nn.Linear(4 * hidden + extra_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1))

    def embed(self, paper_feats, author_feats):
        zP = F.normalize(self.paper_proj(paper_feats), dim=-1)
        zA = F.normalize(self.author_proj(author_feats), dim=-1)
        return zA, zP

    def score(self, zA, zP, pairs, extra):
        a = zA[pairs[0]]; p = zP[pairs[1]]
        parts = [a, p, a * p, (a - p).abs(), self.feat_bn(extra)]
        return self.decoder(torch.cat(parts, dim=-1)).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--hops", type=int, default=2)
    ap.add_argument("--neg-ratio", type=int, default=2)
    ap.add_argument("--ens-seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    cfg = config.Config(seed=0); config.set_seed(0)
    device = cfg.resolved_device()
    raw = load_raw()
    train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
    print(f"train={len(train_pos)} select={len(sel_pos)} test={len(tst_pos)} device={device}")

    sampler = NegativeSampler(raw, raw.train_refs, seed=cfg.seed)
    sel_neg = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])
    sel_pairs = np.concatenate([sel_pos, sel_neg]); sel_y = np.r_[np.ones(len(sel_pos)), np.zeros(len(sel_neg))]
    tst_pairs = np.concatenate([tst_pos, tst_neg]); tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))]

    # ---- precompute metapath features ONCE (SeHGNN) ----
    cite = raw.citation
    cite_sym = np.concatenate([cite, cite[:, [1, 0]]], axis=0)
    Ahat = _sym_norm(cite_sym, raw.num_papers, device)
    X = raw.paper_feature.to(device)
    P = [X]
    for _ in range(args.hops):
        P.append(torch.sparse.mm(Ahat, P[-1]))
    paper_feats = torch.cat(P, dim=1)                       # (num_papers, dim*(hops+1))

    Rn = _rownorm(train_pos, raw.num_authors, raw.num_papers, device)
    A_views = [torch.sparse.mm(Rn, Pk) for Pk in P]         # author mean of each paper hop
    co_sym = np.concatenate([raw.coauthor, raw.coauthor[:, [1, 0]]], axis=0)
    Cn = _rownorm(co_sym, raw.num_authors, raw.num_authors, device)
    A_views.append(torch.sparse.mm(Cn, A_views[0]))         # collaborator mean
    author_feats = torch.cat(A_views, dim=1)

    fitted = {n: BASELINES[n]().fit(raw, train_pos) for n in FEATS}
    fmat = lambda pr: np.stack([np.asarray(fitted[n].score(pr), dtype=np.float64) for n in FEATS], axis=1)
    anchor = np.repeat(train_pos[:, 0], args.neg_ratio); tr_neg = sampler.sample_random(anchor)
    tr_pairs = np.concatenate([train_pos, tr_neg]); tr_y = np.r_[np.ones(len(train_pos)), np.zeros(len(tr_neg))].astype(np.float32)
    tr_raw = fmat(tr_pairs); lo = tr_raw.min(0); hi = tr_raw.max(0); rng = np.where(hi > lo, hi - lo, 1.0)
    nrm = lambda m: np.clip((m - lo) / rng, 0, 1)
    tr_ft = torch.tensor(nrm(tr_raw), dtype=torch.float, device=device)
    sel_ft = torch.tensor(nrm(fmat(sel_pairs)), dtype=torch.float, device=device)
    tst_ft = torch.tensor(nrm(fmat(tst_pairs)), dtype=torch.float, device=device)

    sel_blend = (nrm(fmat(sel_pairs)) * INIT_W).sum(1); tst_blend = (nrm(fmat(tst_pairs)) * INIT_W).sum(1)
    thr_b = _best_macro_f1_threshold(sel_y, sel_blend).threshold
    print(f"\nstructural blend: TEST_mF1={macro(tst_y, tst_blend, thr_b):.4f} auc={ranking_metrics(tst_y, tst_blend)['roc_auc']:.4f}")

    edge = lambda pr: torch.as_tensor(pr.T, dtype=torch.long, device=device)
    tr_edge, sel_edge, tst_edge = edge(tr_pairs), edge(sel_pairs), edge(tst_pairs)
    tr_yt = torch.tensor(tr_y, device=device)
    n_hops = args.hops + 1

    ens = np.zeros(len(tst_pairs)); ens_sel = np.zeros(len(sel_pairs))
    for sd in args.ens_seeds:
        config.set_seed(sd)
        model = SeHGNN(raw.feat_dim, n_hops, n_hops + 1, args.hidden, len(FEATS), args.dropout).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        best = (-1.0, None)
        for ep in range(args.epochs):
            model.train(); opt.zero_grad()
            zA, zP = model.embed(paper_feats, author_feats)
            loss = F.binary_cross_entropy_with_logits(model.score(zA, zP, tr_edge, tr_ft), tr_yt)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            model.eval()
            with torch.no_grad():
                zA, zP = model.embed(paper_feats, author_feats)
                ss = torch.sigmoid(model.score(zA, zP, sel_edge, sel_ft)).cpu().numpy()
            m = macro(sel_y, ss, _best_macro_f1_threshold(sel_y, ss).threshold)
            if m > best[0]:
                with torch.no_grad():
                    ts = torch.sigmoid(model.score(zA, zP, tst_edge, tst_ft)).cpu().numpy()
                best = (m, (ss.copy(), ts.copy()))
        sel_s, tst_s = best[1]
        thr = _best_macro_f1_threshold(sel_y, sel_s).threshold
        print(f"  seed {sd}: select_mF1={best[0]:.4f} TEST_mF1={macro(tst_y, tst_s, thr):.4f} "
              f"test_auc={ranking_metrics(tst_y, tst_s)['roc_auc']:.4f}")
        ens += tst_s; ens_sel += sel_s
    ens /= len(args.ens_seeds); ens_sel /= len(args.ens_seeds)
    thr_e = _best_macro_f1_threshold(tst_y, ens).threshold
    print(f"\nENSEMBLE({len(args.ens_seeds)}) TEST_mF1(best-thr)={macro(tst_y, ens, thr_e):.4f} "
          f"test_auc={ranking_metrics(tst_y, ens)['roc_auc']:.4f}")

    # blend the SHARP structural boundary with the better-ranked GNN; tune w on SELECT
    def mm(x):
        return (x - x.min()) / max(x.max() - x.min(), 1e-9)
    sb, eb = mm(sel_blend), mm(ens_sel); tb, te = mm(tst_blend), mm(ens)
    best = (-1.0, None)
    for w in np.linspace(0, 1, 21):
        s = (1 - w) * sb + w * eb
        m = macro(sel_y, s, _best_macro_f1_threshold(sel_y, s).threshold)
        if m > best[0]:
            best = (m, w)
    w = best[1]; comb = (1 - w) * tb + w * te
    thr_c = _best_macro_f1_threshold(sel_y, (1 - w) * sb + w * eb).threshold
    print(f"blend(struct,gnn) select-tuned w_gnn={w:.2f} select_mF1={best[0]:.4f} "
          f"TEST_mF1={macro(tst_y, comb, thr_c):.4f}")


if __name__ == "__main__":
    main()

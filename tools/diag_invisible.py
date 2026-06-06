"""Diagnostic: can the GNN RESCUE structurally-invisible positives?

The structural blend assigns ~0 to pairs with no 2-hop citation path / no common
neighbour ("invisible" pairs) and predicts them all negative. On the public test this
rule is near-optimal (blend 0.954). To BEAT the blend, the GNN must correctly re-
classify pairs where the blend is wrong -- chiefly invisible pairs that are actually
positive. This script measures, on the honest held-out TEST split:
  - what fraction of positives are invisible (blend below eps),
  - whether the trained GNN ranks invisible-positives above invisible-negatives
    (AUC on the invisible subset) -- i.e. the rescue potential,
  - the macro-F1 if we keep the blend decision on visible pairs and let the GNN flip
    the top-k invisible pairs to positive (a surgical, blend-faithful fusion).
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
from src.splits import NegativeSampler  # noqa: E402
from tools.eval_fusion_holdout import three_way_split, _author_feat_init, _edge, FEATS, INIT_W  # noqa: E402


def macro(y, s, thr):
    return thresholded_metrics(y, s, threshold=thr)["macro_f1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=450)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = config.Config(seed=args.seed)
    config.set_seed(cfg.seed)
    device = cfg.resolved_device()
    raw = load_raw()
    train_pos, sel_pos, tst_pos = three_way_split(raw, seed=args.seed)
    sampler = NegativeSampler(raw, raw.train_refs, seed=cfg.seed)
    sel_neg = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])
    sel_pairs = np.concatenate([sel_pos, sel_neg]); sel_y = np.r_[np.ones(len(sel_pos)), np.zeros(len(sel_neg))]
    tst_pairs = np.concatenate([tst_pos, tst_neg]); tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))]

    data = build_hetero_data(raw, ref_edges=train_pos, device=device)
    fitted = {n: BASELINES[n]().fit(raw, train_pos) for n in FEATS}
    fmat = lambda pr: np.stack([np.asarray(fitted[n].score(pr), dtype=np.float64) for n in FEATS], axis=1)

    nr = 2
    anchor = np.repeat(train_pos[:, 0], nr); tr_neg = sampler.sample_random(anchor)
    tr_pairs = np.concatenate([train_pos, tr_neg]); tr_y = np.r_[np.ones(len(train_pos)), np.zeros(len(tr_neg))].astype(np.float32)
    tr_raw = fmat(tr_pairs); lo = tr_raw.min(0); hi = tr_raw.max(0); rng = np.where(hi > lo, hi - lo, 1.0)
    nrm = lambda m: np.clip((m - lo) / rng, 0, 1)
    tr_ft = torch.tensor(nrm(tr_raw), dtype=torch.float, device=device)
    tst_ft = torch.tensor(nrm(fmat(tst_pairs)), dtype=torch.float, device=device)
    sel_ft = torch.tensor(nrm(fmat(sel_pairs)), dtype=torch.float, device=device)

    # blend (raw, unnormalized for invisibility test) on TEST
    tst_raw = fmat(tst_pairs)
    tst_blend = (nrm(tst_raw) * INIT_W).sum(1)
    invisible = tst_raw.max(axis=1) <= args.eps  # no structural signal at all
    n_inv = invisible.sum()
    inv_pos = (tst_y[invisible] == 1).sum()
    print(f"TEST pairs={len(tst_y)} positives={int(tst_y.sum())}")
    print(f"invisible (all feats<=eps): {n_inv} ({n_inv/len(tst_y)*100:.1f}%), "
          f"of which positive: {inv_pos} ({inv_pos/max(n_inv,1)*100:.1f}%)")
    print(f"=> invisible-positives are {inv_pos}/{int(tst_y.sum())} = "
          f"{inv_pos/tst_y.sum()*100:.1f}% of ALL positives (the blend MUST miss these)")

    # train GNN (concat fusion, best config)
    model = MetapathGNN(
        num_authors=raw.num_authors, num_papers=raw.num_papers, paper_in_dim=raw.feat_dim,
        hidden=args.hidden, out_dim=args.hidden, author_in_dim=256, cite_hops=2,
        heads=args.heads, dropout=args.dropout, use_degree=True, use_coauthor=True,
        l2_normalize=True, author_feat_init=_author_feat_init(raw, train_pos),
        extra_feat_dim=len(FEATS), feat_residual=False,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    tr_edge = _edge(tr_pairs, device); tr_yt = torch.tensor(tr_y, device=device)
    tst_edge = _edge(tst_pairs, device)
    for ep in range(args.epochs):
        model.train(); opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model.score(model.encode(data), tr_edge, extra_feat=tr_ft), tr_yt)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
    model.eval()
    with torch.no_grad():
        tst_g = torch.sigmoid(model.score(model.encode(data), tst_edge, extra_feat=tst_ft)).cpu().numpy()

    # rescue potential: GNN AUC on the invisible subset
    if inv_pos > 0 and inv_pos < n_inv:
        auc_inv = ranking_metrics(tst_y[invisible], tst_g[invisible])["roc_auc"]
        print(f"\nGNN AUC on the INVISIBLE subset = {auc_inv:.4f} "
              f"(0.5=no rescue signal, >0.5=GNN can rank invisible-positives up)")

    # baseline: blend-only macro-F1 (best thr on TEST as upper bound)
    thr_b = _best_macro_f1_threshold(tst_y, tst_blend).threshold
    mf_blend = macro(tst_y, tst_blend, thr_b)
    print(f"\nblend-only TEST macro-F1 (best-thr) = {mf_blend:.4f}")

    # surgical rescue: keep blend decision; among invisible pairs flip top-k by GNN score
    print("\nsurgical rescue (flip top-k invisible pairs to POS by GNN score):")
    base_pred = (tst_blend >= thr_b).astype(int)
    inv_idx = np.where(invisible)[0]
    inv_order = inv_idx[np.argsort(-tst_g[inv_idx])]
    for frac in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]:
        k = int(len(inv_order) * frac)
        pred = base_pred.copy()
        pred[inv_order[:k]] = 1
        from sklearn.metrics import f1_score
        mf = f1_score(tst_y, pred, average="macro")
        # precision of the flipped set
        flipped = inv_order[:k]
        prec = tst_y[flipped].mean() if k > 0 else float("nan")
        print(f"  flip {frac*100:4.0f}% of invisible (k={k:6d}): macro-F1={mf:.4f}  flip-precision={prec:.3f}")


if __name__ == "__main__":
    main()

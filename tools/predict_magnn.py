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
from src.metrics import _best_macro_f1_threshold, thresholded_metrics  # noqa: E402
from tools.eval_fusion_holdout import three_way_split  # noqa: E402


def _macro(y, s, thr):
    return thresholded_metrics(y, s, threshold=thr)["macro_f1"]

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
    ap.add_argument("--edge-chunk", type=int, default=0,
                    help="if >0, accumulate the train-edge loss in chunks of this many edges "
                         "(memory-safe full-batch GD: one graph encode/epoch, per-chunk backward). "
                         "Needed for full-board deploy at large hidden (avoids OOM on ~6M edges).")
    ap.add_argument("--select-frac", type=float, default=0.0,
                    help="if >0, carve a per-author select split from train_refs and keep the BOARD "
                         "test predictions at the BEST-select-mF1 epoch (mirrors eval_fusion_holdout "
                         "early stopping; prevents the fixed-epoch overfit that decorrelates the model).")
    args = ap.parse_args()

    cfg = config.Config(seed=args.seed)
    config.set_seed(cfg.seed)
    device = cfg.resolved_device()
    print(f"device={device}")
    raw = load_raw()
    test_pairs = raw.test_refs
    sampler = NegativeSampler(raw, raw.train_refs, seed=cfg.seed)
    sel_pairs = sel_y = sel_ft = sel_edge = None
    if args.select_frac > 0:
        # carve a per-author select split; train+graph from the remaining refs (inductive, same as
        # eval_fusion_holdout) and keep board-test preds at the best select-mF1 epoch.
        tr_refs, sel_refs, tst_refs = three_way_split(raw, seed=0)
        train_pos = np.concatenate([tr_refs, tst_refs], axis=0)   # only `select` is withheld
        sel_neg = sampler.sample_random(sel_refs[:, 0])
        sel_pairs = np.concatenate([sel_refs, sel_neg], axis=0)
        sel_y = np.concatenate([np.ones(len(sel_refs)), np.zeros(len(sel_neg))])
        print(f"select-early-stop: train_pos={len(train_pos)} select={len(sel_refs)}", flush=True)
    else:
        train_pos = raw.train_refs
    data = build_hetero_data(raw, ref_edges=train_pos, device=device)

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
        if sel_pairs is not None:
            sel_ft = torch.as_tensor(norm(fmat(sel_pairs)), dtype=torch.float, device=device)
        extra_dim = len(FEATS)
    if sel_pairs is not None:
        sel_edge = _edge(sel_pairs, device)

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
              f"coauthor={args.coauthor}, fusion={args.fusion}, select_es={sel_pairs is not None})", flush=True)
        ne = tr_edge.shape[1]
        best_sel = (-1.0, -1, None)                      # (select_mF1, epoch, cpu state_dict)
        for ep in range(args.epochs):
            model.train(); opt.zero_grad()
            z = model.encode(data)
            if args.edge_chunk and args.edge_chunk < ne:
                # memory-safe exact full-batch GD: per-chunk backward, retain the shared encode
                # graph until the last chunk; chunk losses are size-weighted to sum to the mean.
                ch = args.edge_chunk; nch = (ne + ch - 1) // ch; tot = 0.0
                for c in range(nch):
                    sl = slice(c * ch, min((c + 1) * ch, ne))
                    w = (sl.stop - sl.start) / ne
                    ef = tr_ft[sl] if tr_ft is not None else None
                    lc = F.binary_cross_entropy_with_logits(
                        model.score(z, tr_edge[:, sl], extra_feat=ef), tr_yt[sl])
                    (lc * w).backward(retain_graph=(c < nch - 1))
                    tot += lc.item() * w
                loss_val = tot
            else:
                loss = F.binary_cross_entropy_with_logits(
                    model.score(z, tr_edge, extra_feat=tr_ft), tr_yt)
                loss.backward(); loss_val = loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            if sel_pairs is not None:                    # select-mF1 early stopping (mirror holdout)
                model.eval()
                with torch.no_grad():
                    zz = model.encode(data)
                    ss = torch.sigmoid(model.score(zz, sel_edge, extra_feat=sel_ft)).cpu().numpy()
                m = _macro(sel_y, ss, _best_macro_f1_threshold(sel_y, ss).threshold)
                if m > best_sel[0]:
                    best_sel = (m, ep, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            if ep % 50 == 0 or ep == args.epochs - 1:
                extra = f" select_mF1={best_sel[0]:.4f}@{best_sel[1]}" if sel_pairs is not None else ""
                print(f"  ep {ep:03d} loss={loss_val:.4f}{extra}", flush=True)

        if best_sel[2] is not None:                      # restore best-select-epoch weights
            model.load_state_dict(best_sel[2])
            print(f"  -> restored best select epoch {best_sel[1]} (select_mF1={best_sel[0]:.4f})", flush=True)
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

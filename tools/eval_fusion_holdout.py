"""Honest 3-way (train / select / test) generalization check for the fusion GNN.

v12 taught us that selecting the epoch on the SAME val_random the model can overfit
is optimistic (val 0.946 -> public 0.944). Here we split each author's positives
into train(80%) / select(10%) / test(10%), all disjoint and all excluded from the
message-passing graph except train. The epoch + threshold are chosen on `select`;
the reported macro-F1 is on `test` (never seen by selection). The gap between
select-mF1 and test-mF1 quantifies overfitting; comparing models on TEST-mF1 is the
trustworthy signal for what will transfer to the leaderboard.

Compares: structural blend (no training, can't overfit) vs concat-fusion MAGNN vs an
N-seed ENSEMBLE of the fusion (variance reduction), all on the same test holdout.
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
from src.ssl_aug import ssl_loss  # noqa: E402
from src.nodedup import make_nodedup_graph  # noqa: E402

FEATS = ["jaccard", "metapath_ra", "metapath_cocite"]
INIT_W = np.array([0.2, 0.4, 0.4])


def three_way_split(raw, seed=0, f_select=0.1, f_test=0.1):
    """Per-author disjoint train/select/test positive split."""
    rng = np.random.default_rng(seed)
    refs = raw.train_refs
    order = np.argsort(refs[:, 0], kind="stable")
    refs = refs[order]
    authors = refs[:, 0]
    _, starts, counts = np.unique(authors, return_index=True, return_counts=True)
    role = np.zeros(len(refs), dtype=np.int8)  # 0=train,1=select,2=test
    for s, c in zip(starts, counts):
        if c < 3:
            continue
        perm = rng.permutation(c)
        n_sel = max(1, int(round(c * f_select)))
        n_tst = max(1, int(round(c * f_test)))
        n_sel = min(n_sel, c - 1); n_tst = min(n_tst, c - 1 - n_sel)
        role[s + perm[:n_sel]] = 1
        role[s + perm[n_sel:n_sel + n_tst]] = 2
    return refs[role == 0], refs[role == 1], refs[role == 2]


def _author_feat_init(raw, train_pos):
    feat = torch.zeros(raw.num_authors, raw.feat_dim)
    cnt = torch.zeros(raw.num_authors, 1)
    a = torch.as_tensor(train_pos[:, 0], dtype=torch.long)
    p = torch.as_tensor(train_pos[:, 1], dtype=torch.long)
    feat.index_add_(0, a, raw.paper_feature[p])
    cnt.index_add_(0, a, torch.ones(len(a), 1))
    return feat / cnt.clamp(min=1.0)


def _edge(pairs, device):
    return torch.as_tensor(pairs.T, dtype=torch.long, device=device)


def macro(y, s, thr):
    return thresholded_metrics(y, s, threshold=thr)["macro_f1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=450)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--cite-hops", type=int, default=2)
    ap.add_argument("--neg-ratio", type=int, default=2)
    ap.add_argument("--ens-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--split-seed", type=int, default=0)
    # SGL self-supervised contrastive (0 -> off, identical to before)
    ap.add_argument("--ssl-weight", type=float, default=0.0)
    ap.add_argument("--ssl-drop", type=float, default=0.15)
    ap.add_argument("--ssl-batch", type=int, default=4096)
    ap.add_argument("--ssl-tau", type=float, default=0.2)
    # NodeDup cold-start augmentation (0 -> off): twin authors with 1..tau refs
    ap.add_argument("--nodedup-tau", type=int, default=0)
    ap.add_argument("--dump", type=str, default=None,
                    help="save per-seed select/test probabilities to logs/<dump>.npz "
                         "(combine_ens.py-compatible; same split as eval_cnsgnn dumps)")
    ap.add_argument("--board-name", type=str, default=None,
                    help="ALSO score the full board test set (raw.test_refs) with each seed at its "
                         "best-select epoch and save the ensemble to outputs/scores/<board-name>.npy "
                         "+ logs/pool_<board-name>.npz. This deploys the EXACT held-out fusion model "
                         "to the leaderboard (for the gated-injection submission).")
    args = ap.parse_args()

    cfg = config.Config(seed=args.split_seed)
    config.set_seed(cfg.seed)
    device = cfg.resolved_device()
    raw = load_raw()
    train_pos, sel_pos, tst_pos = three_way_split(raw, seed=args.split_seed)
    print(f"train={len(train_pos)} select={len(sel_pos)} test={len(tst_pos)}")

    sampler = NegativeSampler(raw, raw.train_refs, seed=cfg.seed)
    sel_neg = sampler.sample_random(sel_pos[:, 0])
    tst_neg = sampler.sample_random(tst_pos[:, 0])
    sel_pairs = np.concatenate([sel_pos, sel_neg]); sel_y = np.r_[np.ones(len(sel_pos)), np.zeros(len(sel_neg))]
    tst_pairs = np.concatenate([tst_pos, tst_neg]); tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))]

    data = build_hetero_data(raw, ref_edges=train_pos, device=device)
    base_feat = _author_feat_init(raw, train_pos)
    gnn_num_authors = raw.num_authors
    gnn_author_feat = base_feat
    if args.nodedup_tau > 0:
        data, gnn_num_authors, gnn_author_feat = make_nodedup_graph(
            raw, train_pos, base_feat, args.nodedup_tau, device=device)
        print(f"NodeDup tau={args.nodedup_tau}: authors {raw.num_authors} -> {gnn_num_authors} "
              f"(+{gnn_num_authors - raw.num_authors} twins)")
    fitted = {n: BASELINES[n]().fit(raw, train_pos) for n in FEATS}

    def fmat(pairs):
        return np.stack([np.asarray(fitted[n].score(pairs), dtype=np.float64) for n in FEATS], axis=1)

    anchor = np.repeat(train_pos[:, 0], args.neg_ratio)
    tr_neg = sampler.sample_random(anchor)
    tr_pairs = np.concatenate([train_pos, tr_neg]); tr_y = np.r_[np.ones(len(train_pos)), np.zeros(len(tr_neg))].astype(np.float32)
    tr_raw = fmat(tr_pairs); lo = tr_raw.min(0); hi = tr_raw.max(0); rng = np.where(hi > lo, hi - lo, 1.0)
    nrm = lambda m: np.clip((m - lo) / rng, 0, 1)
    tr_ft = torch.tensor(nrm(tr_raw), dtype=torch.float, device=device)
    sel_ft = torch.tensor(nrm(fmat(sel_pairs)), dtype=torch.float, device=device)
    tst_ft = torch.tensor(nrm(fmat(tst_pairs)), dtype=torch.float, device=device)

    # baseline: structural blend (can't overfit) -- select thr on `select`, report on `test`
    sel_blend = (nrm(fmat(sel_pairs)) * INIT_W).sum(1)
    tst_blend = (nrm(fmat(tst_pairs)) * INIT_W).sum(1)
    thr_b = _best_macro_f1_threshold(sel_y, sel_blend).threshold
    print(f"\nstructural blend: select_mF1={macro(sel_y, sel_blend, thr_b):.4f} "
          f"TEST_mF1={macro(tst_y, tst_blend, thr_b):.4f} test_auc={ranking_metrics(tst_y, tst_blend)['roc_auc']:.4f}")

    tr_edge = _edge(tr_pairs, device); tr_yt = torch.tensor(tr_y, device=device)
    sel_edge = _edge(sel_pairs, device); tst_edge = _edge(tst_pairs, device)

    # full board test set (deploy the exact held-out model to the leaderboard)
    board_pairs = board_ft = None
    board_scores = []
    if args.board_name:
        board_pairs = raw.test_refs
        board_ft = torch.tensor(nrm(fmat(board_pairs)), dtype=torch.float, device=device)
        print(f"board deploy: scoring {len(board_pairs)} test_refs at best-select epoch", flush=True)

    ens_tst = np.zeros(len(tst_pairs))
    sel_list, tst_list = [], []
    for sd in args.ens_seeds:
        config.set_seed(sd)
        model = MetapathGNN(
            num_authors=gnn_num_authors, num_papers=raw.num_papers, paper_in_dim=raw.feat_dim,
            hidden=args.hidden, out_dim=args.hidden, author_in_dim=256, cite_hops=args.cite_hops,
            heads=args.heads, dropout=args.dropout, use_degree=True, use_coauthor=True,
            l2_normalize=True, author_feat_init=gnn_author_feat,
            extra_feat_dim=len(FEATS), feat_residual=False,
        ).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        best = (-1.0, None, -1, None)
        for ep in range(args.epochs):
            model.train(); opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model.score(model.encode(data), tr_edge, extra_feat=tr_ft), tr_yt)
            if args.ssl_weight > 0.0:
                loss = loss + args.ssl_weight * ssl_loss(model, data, args.ssl_drop, args.ssl_batch, args.ssl_tau)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            model.eval()
            with torch.no_grad():
                ss = torch.sigmoid(model.score(model.encode(data), sel_edge, extra_feat=sel_ft)).cpu().numpy()
            m = macro(sel_y, ss, _best_macro_f1_threshold(sel_y, ss).threshold)
            if m > best[0]:
                with torch.no_grad():
                    ts = torch.sigmoid(model.score(model.encode(data), tst_edge, extra_feat=tst_ft)).cpu().numpy()
                st = ({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                      if args.board_name else None)
                best = (m, (ss.copy(), ts.copy()), ep, st)
        sel_s, tst_s = best[1]
        thr = _best_macro_f1_threshold(sel_y, sel_s).threshold
        print(f"  seed {sd}: select_mF1={best[0]:.4f}@{best[2]} TEST_mF1={macro(tst_y, tst_s, thr):.4f} "
              f"test_auc={ranking_metrics(tst_y, tst_s)['roc_auc']:.4f}")
        ens_tst += tst_s
        sel_list.append(sel_s.copy()); tst_list.append(tst_s.copy())
        if args.board_name:                              # deploy this seed's best model to the board
            model.load_state_dict(best[3]); model.eval()
            bs_sc = np.zeros(len(board_pairs))
            with torch.no_grad():
                z = model.encode(data); BS = 200000
                for i in range(0, len(board_pairs), BS):
                    pe = _edge(board_pairs[i:i + BS], device)
                    bs_sc[i:i + BS] = torch.sigmoid(
                        model.score(z, pe, extra_feat=board_ft[i:i + BS])).cpu().numpy()
            board_scores.append(bs_sc)
            print(f"    board scored (seed {sd})", flush=True)
    ens_tst /= len(args.ens_seeds)
    if args.dump:
        np.savez(f"logs/{args.dump}.npz", sel=np.stack(sel_list), tst=np.stack(tst_list),
                 sel_y=sel_y, tst_y=tst_y)
        print(f"dumped {len(sel_list)} seeds -> logs/{args.dump}.npz")
    # ensemble: pick threshold on test's own best (upper bound) AND via blend-thr proxy
    thr_e = _best_macro_f1_threshold(tst_y, ens_tst).threshold
    print(f"\nENSEMBLE({len(args.ens_seeds)}) TEST_mF1(best-thr)={macro(tst_y, ens_tst, thr_e):.4f} "
          f"test_auc={ranking_metrics(tst_y, ens_tst)['roc_auc']:.4f}")

    if args.board_name:
        from src.predict import save_scores
        board_ens = np.mean(board_scores, axis=0)
        np.savez(f"logs/pool_{args.board_name}.npz", seed_scores=np.stack(board_scores))
        save_scores(args.board_name, board_ens)
        print(f"BOARD: saved {len(board_scores)}-seed ensemble -> outputs/scores/{args.board_name}.npy "
              f"(pos_rate@0.5={np.mean(board_ens>0.5):.4f})", flush=True)


if __name__ == "__main__":
    main()

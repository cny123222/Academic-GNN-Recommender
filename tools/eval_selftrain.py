"""Transductive self-training (graph augmentation) held-out A/B for the v19 CNS-GNN.

Mechanism: round-1 model predicts the eval (test) pairs; its HIGH-CONFIDENCE positives are added back
to the support graph as pseudo-reference edges (a -> p). This densifies a2p / p2a, so previously
structurally-invisible pairs may gain connectors in round 2. Honest: pseudo-labels come ONLY from the
model's own round-1 scores (never the true labels); true tst labels are used solely to MEASURE macro-F1.
Mirrors the real submission (support=train_refs, predict test, add confident test-positives, re-predict).

Baseline (no self-train) should reproduce v19's ~0.9517 held-out; a real win needs macro-F1 up WITHOUT
blurring the boundary (frac in [0.4,0.6] staying ~0.021).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config  # noqa: E402
from src.data import load_raw  # noqa: E402
from src.metrics import _best_macro_f1_threshold, ranking_metrics  # noqa: E402
from src.splits import NegativeSampler  # noqa: E402
from tools.eval_cnsgnn import CNSGNN  # noqa: E402
from tools.eval_fusion_holdout import three_way_split, FEATS  # noqa: E402
from tools.predict_cnsgnn import Harness, train_loop, macro  # noqa: E402


def run_round(raw, support_refs, device, seeds, sel_pairs, sel_y, tst_pairs, epochs, args):
    """Build channels on support_refs, train `seeds` models, return mean sel/tst scores."""
    h = Harness(raw, support_refs, device, args.neg_ratio, seed=0,
                use_coauthor=True, use_cociteauthor=True)
    tr_pairs, tr_y = h.make_train(support_refs); h.fit_norm(tr_pairs)
    srcTr, srcSel, srcTst = h.pack(tr_pairs), h.pack(sel_pairs), h.pack(tst_pairs)
    sel_list, tst_list = [], []
    for sd in seeds:
        config.set_seed(sd)
        model = CNSGNN(raw.feat_dim, args.hidden, args.dropout, n_struct=len(FEATS),
                       use_coauthor=True, n_extra=2).to(device)
        _, pred = train_loop(h, model, srcTr, tr_y, epochs, args.lr, args.wd, args.batch, device,
                             src_val=srcSel, y_val=sel_y)
        sel_list.append(pred(srcSel)); tst_list.append(pred(srcTst))
    return np.mean(sel_list, 0), np.mean(tst_list, 0)


def report(tag, sel_y, sel_s, tst_y, tst_s):
    thr = _best_macro_f1_threshold(sel_y, sel_s).threshold
    mf1 = macro(tst_y, tst_s, thr)
    auc = ranking_metrics(tst_y, tst_s)["roc_auc"]
    sharp = float(((tst_s >= 0.4) & (tst_s <= 0.6)).mean())
    print(f"[{tag}] TEST_mF1={mf1:.4f} auc={auc:.4f} sharp[0.4,0.6]={sharp:.3f} thr={thr:.3f}", flush=True)
    return mf1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--neg-ratio", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--ens-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--thresh", type=float, nargs="+", default=[0.95, 0.99],
                    help="confidence cutoffs on round-1 scores for pseudo-positive edges")
    args = ap.parse_args()

    cfg = config.Config(seed=0); config.set_seed(0)
    device = cfg.resolved_device()
    raw = load_raw()
    train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
    print(f"train={len(train_pos)} select={len(sel_pos)} test={len(tst_pos)} device={device}", flush=True)
    sampler = NegativeSampler(raw, raw.train_refs, seed=cfg.seed)
    sel_pairs = np.concatenate([sel_pos, sampler.sample_random(sel_pos[:, 0])])
    sel_y = np.r_[np.ones(len(sel_pos)), np.zeros(len(sel_pos))]
    tst_pairs = np.concatenate([tst_pos, sampler.sample_random(tst_pos[:, 0])])
    tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_pos))]

    # ---- round 1 (baseline = v19) ----
    sel_s0, tst_s0 = run_round(raw, train_pos, device, args.ens_seeds, sel_pairs, sel_y,
                               tst_pairs, args.epochs, args)
    base = report("baseline", sel_y, sel_s0, tst_y, tst_s0)

    # ---- round 2 per confidence threshold: add confident tst-positives as pseudo-edges ----
    for th in args.thresh:
        keep = tst_s0 >= th
        pseudo = tst_pairs[keep]
        true_prec = tst_y[keep].mean() if keep.any() else float("nan")
        print(f"\n--- self-train thresh={th}: {int(keep.sum())} pseudo-edges "
              f"(true precision={true_prec:.4f}) ---", flush=True)
        aug = np.concatenate([train_pos, pseudo]).astype(np.int64)
        sel_s1, tst_s1 = run_round(raw, aug, device, args.ens_seeds, sel_pairs, sel_y,
                                   tst_pairs, args.epochs, args)
        st = report(f"selftrain@{th}", sel_y, sel_s1, tst_y, tst_s1)
        print(f"  delta vs baseline = {st - base:+.4f}", flush=True)


if __name__ == "__main__":
    main()

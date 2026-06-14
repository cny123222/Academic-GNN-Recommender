#!/usr/bin/env python
"""Compare named pools on the board-predictive metric (DISC_mF1 / DISC_auc at a single
global threshold) vs the usual full-test mF1. Validates whether the cold-optimized pool
genuinely beats the v28 composition on the subgroup that decides the board."""
import os, sys, glob
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import load_raw
from src.splits import NegativeSampler
from src.metrics import _best_macro_f1_threshold, thresholded_metrics, ranking_metrics
from tools.eval_fusion_holdout import three_way_split

raw = load_raw()
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
sel_neg = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])
sel_pairs = np.concatenate([sel_pos, sel_neg]); sel_y = np.r_[np.ones(len(sel_pos)), np.zeros(len(sel_neg))].astype(int)
tst_pairs = np.concatenate([tst_pos, tst_neg]); tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)

a2p = defaultdict(set)
for a, p in train_pos:
    a2p[int(a)].add(int(p))
pnb = defaultdict(set)
for u, v in raw.citation:
    pnb[int(u)].add(int(v)); pnb[int(v)].add(int(u))
def conn_mask(pairs):
    out = np.zeros(len(pairs), dtype=bool)
    for i, (a, p) in enumerate(pairs):
        refs = a2p.get(int(a))
        if refs and (int(p) in refs or (pnb.get(int(p)) and len(refs & pnb[int(p)]) > 0)):
            out[i] = True
    return out
tst_dis = ~conn_mask(tst_pairs)

SEL, TST = {}, {}
for d in sorted(glob.glob("logs/*.npz")):
    z = np.load(d)
    if "tst" not in z or "sel" not in z: continue
    if not np.array_equal(z["tst_y"].astype(int), tst_y): continue
    if not np.array_equal(z["sel_y"].astype(int), sel_y): continue
    nm = os.path.basename(d)[:-4]
    SEL[nm] = z["sel"].mean(0) if z["sel"].ndim == 2 else z["sel"]
    TST[nm] = z["tst"].mean(0) if z["tst"].ndim == 2 else z["tst"]

def rankn(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r / max(len(x) - 1, 1)

def evalp(members, agg="rank"):
    members = [m for m in members if m in TST]
    if agg == "rank":
        se = np.mean([rankn(SEL[m]) for m in members], 0); te = np.mean([rankn(TST[m]) for m in members], 0)
    else:
        se = np.mean([SEL[m] for m in members], 0); te = np.mean([TST[m] for m in members], 0)
    thr = _best_macro_f1_threshold(sel_y, se).threshold
    full = thresholded_metrics(tst_y, te, threshold=thr)["macro_f1"]
    disc = thresholded_metrics(tst_y[tst_dis], te[tst_dis], threshold=thr)["macro_f1"]
    dauc = ranking_metrics(tst_y[tst_dis], te[tst_dis])["roc_auc"]
    return full, disc, dauc, members

POOLS = {
    "v28-like (board 0.96217)": ["ab_base", "cv_ref", "meta3", "cv_bag3", "drop_bag3", "cv_sem20_3", "cv_ep", "cv_big"],
    "cold-greedy":              ["cv_ep", "fusion5_repro", "cv_hyper_ns", "cv_bag3", "cv_sem20_3"],
    "cold-greedy (no fusion)":  ["cv_ep", "cv_hyper_ns", "cv_bag3", "cv_sem20_3"],
    "v28+fusion+hyperns":       ["ab_base", "cv_ref", "meta3", "cv_bag3", "drop_bag3", "cv_sem20_3", "cv_ep", "cv_big", "fusion5_repro", "cv_hyper_ns"],
    "v28+fusion (DEPLOYABLE)":  ["ab_base", "cv_ref", "meta3", "cv_bag3", "drop_bag3", "cv_sem20_3", "cv_ep", "cv_big", "fusion5_repro"],
    "v28+2fusion":              ["ab_base", "cv_ref", "meta3", "cv_bag3", "drop_bag3", "cv_sem20_3", "cv_ep", "cv_big", "fusion5_repro", "fusion5b"],
}
print(f"{'pool':32s} {'full_mF1':>9s} {'DISC_mF1':>9s} {'DISC_auc':>9s}  n")
print("-" * 70)
for name, mem in POOLS.items():
    for agg in ("rank", "mean"):
        full, disc, dauc, used = evalp(mem, agg)
        print(f"{name+' ['+agg+']':32s} {full:9.4f} {disc:9.4f} {dauc:9.4f}  {len(used)}")

# ---- weighted blend of (deployable) v28-pool vs fusion5: w*fusion + (1-w)*v28 ----
print("\n=== weighted: w*fusion5 + (1-w)*v28pool  (mean-prob, board-faithful) ===")
v28mem = ["ab_base", "cv_ref", "meta3", "cv_bag3", "drop_bag3", "cv_sem20_3", "cv_ep", "cv_big"]
v28mem = [m for m in v28mem if m in TST]
v28_sel = np.mean([SEL[m] for m in v28mem], 0); v28_tst = np.mean([TST[m] for m in v28mem], 0)
fu_sel, fu_tst = SEL["fusion5_repro"], TST["fusion5_repro"]
for w in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
    se = (1 - w) * v28_sel + w * fu_sel; te = (1 - w) * v28_tst + w * fu_tst
    thr = _best_macro_f1_threshold(sel_y, se).threshold
    full = thresholded_metrics(tst_y, te, threshold=thr)["macro_f1"]
    disc = thresholded_metrics(tst_y[tst_dis], te[tst_dis], threshold=thr)["macro_f1"]
    dauc = ranking_metrics(tst_y[tst_dis], te[tst_dis])["roc_auc"]
    print(f"  w={w:.1f}  full_mF1={full:.4f}  DISC_mF1={disc:.4f}  DISC_auc={dauc:.4f}")

# ---- deployable lean cold pool {cv_ep, cv_bag3, cv_sem20_3} + fusion at weight w ----
print("\n=== lean {cv_ep,cv_bag3,cv_sem20_3} + w*fusion (deployable) ===")
lean = ["cv_ep", "cv_bag3", "cv_sem20_3"]
ln_sel = np.mean([SEL[m] for m in lean], 0); ln_tst = np.mean([TST[m] for m in lean], 0)
for w in [0.2, 0.3, 0.4, 0.5]:
    se = (1 - w) * ln_sel + w * fu_sel; te = (1 - w) * ln_tst + w * fu_tst
    thr = _best_macro_f1_threshold(sel_y, se).threshold
    full = thresholded_metrics(tst_y, te, threshold=thr)["macro_f1"]
    disc = thresholded_metrics(tst_y[tst_dis], te[tst_dis], threshold=thr)["macro_f1"]
    dauc = ranking_metrics(tst_y[tst_dis], te[tst_dis])["roc_auc"]
    print(f"  w={w:.1f}  full_mF1={full:.4f}  DISC_mF1={disc:.4f}  DISC_auc={dauc:.4f}")

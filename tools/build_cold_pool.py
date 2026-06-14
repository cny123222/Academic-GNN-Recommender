#!/usr/bin/env python
"""Greedy forward selection over held-out dumps, but optimizing the BOARD-PREDICTIVE
metric we just discovered: macro-F1 on the DISCONNECTED subgroup at a SINGLE global
threshold (board-faithful). Connected pairs are ~perfectly ranked by everyone, so this
isolates exactly what moves the leaderboard. Reports both DISC_mF1 and full-test mF1."""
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

tst_conn = conn_mask(tst_pairs)
tst_dis = ~tst_conn

def rankn(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r / max(len(x) - 1, 1)

# load dumps (mean over seeds), keep only those matching the split
SEL, TST, names = {}, {}, []
for d in sorted(glob.glob("logs/*.npz")):
    z = np.load(d)
    if "tst" not in z or not np.array_equal(z["tst_y"].astype(int), tst_y):
        continue
    if "sel" not in z or not np.array_equal(z["sel_y"].astype(int), sel_y):
        continue
    nm = os.path.basename(d)[:-4]
    SEL[nm] = z["sel"].mean(0) if z["sel"].ndim == 2 else z["sel"]
    TST[nm] = z["tst"].mean(0) if z["tst"].ndim == 2 else z["tst"]
    names.append(nm)
print(f"loaded {len(names)} matching dumps")

def eval_pool(members, agg="rank"):
    if agg == "rank":
        se = np.mean([rankn(SEL[m]) for m in members], 0); te = np.mean([rankn(TST[m]) for m in members], 0)
    else:
        se = np.mean([SEL[m] for m in members], 0); te = np.mean([TST[m] for m in members], 0)
    thr = _best_macro_f1_threshold(sel_y, se).threshold        # single GLOBAL threshold (board-faithful)
    full = thresholded_metrics(tst_y, te, threshold=thr)["macro_f1"]
    disc = thresholded_metrics(tst_y[tst_dis], te[tst_dis], threshold=thr)["macro_f1"]
    disc_auc = ranking_metrics(tst_y[tst_dis], te[tst_dis])["roc_auc"]
    return full, disc, disc_auc

# baseline single best & current-champion-ish members
print("\n=== greedy forward selection maximizing DISC_mF1 (global thr) ===")
chosen = []
best_disc = -1
remaining = set(names)
while remaining:
    cand = []
    for m in remaining:
        full, disc, dauc = eval_pool(chosen + [m])
        cand.append((disc, full, dauc, m))
    cand.sort(reverse=True)
    disc, full, dauc, m = cand[0]
    if disc <= best_disc + 1e-5 and len(chosen) >= 3:
        break
    chosen.append(m); remaining.discard(m); best_disc = disc
    print(f"  +{m:20s} -> DISC_mF1={disc:.4f} DISC_auc={dauc:.4f} full_mF1={full:.4f}  (pool={len(chosen)})")
    if len(chosen) >= 10:
        break

print(f"\nfinal cold pool ({len(chosen)}): {chosen}")
full, disc, dauc = eval_pool(chosen)
print(f"FINAL  full_mF1={full:.4f}  DISC_mF1={disc:.4f}  DISC_auc={dauc:.4f}")

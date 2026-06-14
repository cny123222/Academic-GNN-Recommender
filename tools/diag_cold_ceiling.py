#!/usr/bin/env python
"""Two cheap, decisive questions on held-out (no GPU):
 (1) CEILING: if disconnected-subgroup ranking were PERFECT, what full-test mF1 do we reach?
     -> upper bound of the cold-start-model lever. If small, a new cold model can't close the gap.
 (2) CALIBRATION: does a per-subgroup (connected vs disconnected) threshold beat one global
     threshold? -> a cheap board lever if yes.
Uses the best available pool (v28-like members) reconstructed from dumps."""
import os, sys, glob
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import load_raw
from src.splits import NegativeSampler
from src.metrics import _best_macro_f1_threshold, thresholded_metrics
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
sel_conn = conn_mask(sel_pairs); tst_conn = conn_mask(tst_pairs)
sel_dis, tst_dis = ~sel_conn, ~tst_conn

# load v28-like pool (mean prob)
v28names = ["ab_base", "cv_ref", "meta3", "cv_bag3", "drop_bag3", "cv_sem20_3", "cv_ep", "cv_big"]
SEL, TST = {}, {}
for d in sorted(glob.glob("logs/*.npz")):
    z = np.load(d)
    nm = os.path.basename(d)[:-4]
    if nm not in v28names: continue
    if not np.array_equal(z["tst_y"].astype(int), tst_y): continue
    SEL[nm] = z["sel"].mean(0) if z["sel"].ndim == 2 else z["sel"]
    TST[nm] = z["tst"].mean(0) if z["tst"].ndim == 2 else z["tst"]
se = np.mean([SEL[m] for m in SEL], 0); te = np.mean([TST[m] for m in TST], 0)
print(f"pool from {list(SEL.keys())}")

def mf1(y, s, thr): return thresholded_metrics(y, s, threshold=thr)["macro_f1"]

# baseline global threshold
thr_g = _best_macro_f1_threshold(sel_y, se).threshold
print(f"\n[0] baseline global-threshold full mF1 = {mf1(tst_y, te, thr_g):.4f}")

# (1) CEILING: perfect disconnected ranking (replace disc scores with labels, keep connected)
te_oracle = te.copy()
te_oracle[tst_dis] = tst_y[tst_dis].astype(float) * 0.5 + 0.25 + (te[tst_dis] - te[tst_dis].mean()) * 1e-6  # rank by label
# tune a fresh global threshold on a matching oracle-select
se_oracle = se.copy(); se_oracle[sel_dis] = sel_y[sel_dis].astype(float) * 0.5 + 0.25
thr_o = _best_macro_f1_threshold(sel_y, se_oracle).threshold
print(f"[1] CEILING (perfect disconnected ranking) full mF1 = {mf1(tst_y, te_oracle, thr_o):.4f}")
# also perfect connected ranking for reference
te_oc = te.copy(); te_oc[tst_conn] = tst_y[tst_conn].astype(float)
print(f"    (ref) perfect CONNECTED ranking full mF1        = {mf1(tst_y, te_oc, _best_macro_f1_threshold(tst_y, te_oc).threshold):.4f}")

# (2) CALIBRATION: per-subgroup thresholds tuned on select, applied to test
thr_c = _best_macro_f1_threshold(sel_y[sel_conn], se[sel_conn]).threshold
thr_d = _best_macro_f1_threshold(sel_y[sel_dis], se[sel_dis]).threshold
pred = np.zeros(len(tst_y), dtype=int)
pred[tst_conn] = (te[tst_conn] >= thr_c).astype(int)
pred[tst_dis] = (te[tst_dis] >= thr_d).astype(int)
from src.metrics import thresholded_metrics as _tm
# compute mF1 from pred directly
def mf1_from_pred(y, p):
    out = 0.0
    for c in (0, 1):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        prec = tp / (tp + fp + 1e-9); rec = tp / (tp + fn + 1e-9)
        out += 2 * prec * rec / (prec + rec + 1e-9)
    return out / 2
print(f"\n[2] per-subgroup thresholds (conn thr={thr_c:.3f}, disc thr={thr_d:.3f}) full mF1 = {mf1_from_pred(tst_y, pred):.4f}")
print(f"    global threshold for comparison                              full mF1 = {mf1(tst_y, te, thr_g):.4f}")

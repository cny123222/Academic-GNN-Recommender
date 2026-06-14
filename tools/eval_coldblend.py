#!/usr/bin/env python
"""Does blending the cold-start content ranker into the v28 pool RAISE held-out
disconnected-subgroup performance? (like fusion5 did, but a stronger decorrelated cold
signal). Sweeps blend weight; reports full mF1, DISC_mF1, DISC_auc at a single global thr."""
import os, sys, glob
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import load_raw
from src.splits import NegativeSampler
from src.metrics import _best_macro_f1_threshold, thresholded_metrics, ranking_metrics
from tools.eval_fusion_holdout import three_way_split

COLD = sys.argv[1] if len(sys.argv) > 1 else "coldrank1"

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
dis = np.ones(len(tst_pairs), dtype=bool)
for i, (a, p) in enumerate(tst_pairs):
    refs = a2p.get(int(a))
    if refs and (int(p) in refs or (pnb.get(int(p)) and len(refs & pnb[int(p)]) > 0)):
        dis[i] = False

v28names = ["ab_base", "cv_ref", "meta3", "cv_bag3", "drop_bag3", "cv_sem20_3", "cv_ep", "cv_big"]
SEL, TST = {}, {}
for d in sorted(glob.glob("logs/*.npz")):
    z = np.load(d); nm = os.path.basename(d)[:-4]
    if nm not in v28names: continue
    if not np.array_equal(z["tst_y"].astype(int), tst_y): continue
    SEL[nm] = z["sel"].mean(0) if z["sel"].ndim == 2 else z["sel"]
    TST[nm] = z["tst"].mean(0) if z["tst"].ndim == 2 else z["tst"]
v28_te = np.mean([TST[m] for m in TST], 0)
# v28 has no usable cold sel (coldrank sel is zeros); tune global thr on v28 sel only
v28_se = np.mean([SEL[m] for m in SEL], 0)

zc = np.load(f"logs/{COLD}.npz")
cold_te = zc["tst"].mean(0) if zc["tst"].ndim == 2 else zc["tst"]
assert np.array_equal(zc["tst_y"].astype(int), tst_y)

def report(tag, te, se):
    thr = _best_macro_f1_threshold(se, se).threshold if False else _best_macro_f1_threshold(sel_y, se).threshold
    full = thresholded_metrics(tst_y, te, threshold=thr)["macro_f1"]
    dmf1 = thresholded_metrics(tst_y[dis], te[dis], threshold=thr)["macro_f1"]
    dauc = ranking_metrics(tst_y[dis], te[dis])["roc_auc"]
    print(f"{tag:34s} full={full:.4f} DISC_mF1={dmf1:.4f} DISC_auc={dauc:.4f}")

print(f"cold model: {COLD}  (standalone DISC_auc={ranking_metrics(tst_y[dis], cold_te[dis])['roc_auc']:.4f})\n")
report("v28 alone", v28_te, v28_se)
# blend in PROB space; threshold tuned on v28 sel (cold sel unavailable). Use rank to be scale-safe.
def rankn(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r / max(len(x) - 1, 1)
v28_te_r = rankn(v28_te); cold_te_r = rankn(cold_te); v28_se_r = rankn(v28_se)
for w in [0.05, 0.1, 0.15, 0.2, 0.3]:
    te = (1 - w) * v28_te_r + w * cold_te_r
    # threshold: tune on v28 sel rank (cold has no sel) -> approximate; report at te's own oracle too
    thr = _best_macro_f1_threshold(sel_y, v28_se_r).threshold
    full = thresholded_metrics(tst_y, te, threshold=thr)["macro_f1"]
    dmf1 = thresholded_metrics(tst_y[dis], te[dis], threshold=thr)["macro_f1"]
    dauc = ranking_metrics(tst_y[dis], te[dis])["roc_auc"]
    print(f"v28 + {w:.2f}*cold (rank)            full={full:.4f} DISC_mF1={dmf1:.4f} DISC_auc={dauc:.4f}")

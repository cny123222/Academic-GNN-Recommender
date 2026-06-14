#!/usr/bin/env python
"""Does coldrank2 add value ON TOP of v28+fusion5 (two decorrelated cold signals)?
Held-out, rank-blend, single global threshold."""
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
for a, p in train_pos: a2p[int(a)].add(int(p))
pnb = defaultdict(set)
for u, v in raw.citation: pnb[int(u)].add(int(v)); pnb[int(v)].add(int(u))
dis = np.ones(len(tst_pairs), dtype=bool)
for i, (a, p) in enumerate(tst_pairs):
    refs = a2p.get(int(a))
    if refs and (int(p) in refs or (pnb.get(int(p)) and len(refs & pnb[int(p)]) > 0)): dis[i] = False

def rankn(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r / max(len(x)-1,1)

v28names=["ab_base","cv_ref","meta3","cv_bag3","drop_bag3","cv_sem20_3","cv_ep","cv_big"]
TST={}; SEL={}
for d in sorted(glob.glob("logs/*.npz")):
    z=np.load(d); nm=os.path.basename(d)[:-4]
    if nm not in v28names: continue
    if not np.array_equal(z["tst_y"].astype(int),tst_y): continue
    TST[nm]=z["tst"].mean(0) if z["tst"].ndim==2 else z["tst"]; SEL[nm]=z["sel"].mean(0) if z["sel"].ndim==2 else z["sel"]
v28=np.mean([rankn(TST[m]) for m in TST],0); v28s=np.mean([rankn(SEL[m]) for m in SEL],0)
fu=rankn(np.load("logs/fusion5_repro.npz")["tst"].mean(0))
cold=rankn(np.load("logs/coldrank2.npz")["tst"].mean(0))
thr=_best_macro_f1_threshold(sel_y,v28s).threshold

def rep(tag,te):
    full=thresholded_metrics(tst_y,te,threshold=thr)["macro_f1"]
    dm=thresholded_metrics(tst_y[dis],te[dis],threshold=thr)["macro_f1"]
    da=ranking_metrics(tst_y[dis],te[dis])["roc_auc"]
    print(f"{tag:40s} full={full:.4f} DISC_mF1={dm:.4f} DISC_auc={da:.4f}")

rep("v28",v28)
rep("v28 + .10 fusion",0.9*v28+0.1*fu)
rep("v28 + .05 cold",0.95*v28+0.05*cold)
rep("v28 + .10 fusion + .05 cold",0.85*v28+0.10*fu+0.05*cold)
rep("v28 + .10 fusion + .10 cold",0.80*v28+0.10*fu+0.10*cold)
rep("v28 + .15 fusion + .10 cold",0.75*v28+0.15*fu+0.10*cold)

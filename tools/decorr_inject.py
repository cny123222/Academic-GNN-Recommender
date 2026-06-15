"""Cross-architecture decorrelation injection: does a small weight of a structurally
DIFFERENT model (hgnn/lgcn/magnn/crossview/...) added to v39 raise the faithful-ruler
macro-F1? Split-validated; tries fractional weights the integer greedy can't.
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, ".")
from src.data import load_raw                       # noqa: E402
from src.splits import NegativeSampler              # noqa: E402
from src.metrics import threshold_for_pos_rate      # noqa: E402
from tools.eval_fusion_holdout import three_way_split  # noqa: E402
from sklearn.metrics import f1_score

raw = load_raw()
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(sel_pos[:, 0])
tst_neg = sampler.sample_random(tst_pos[:, 0])
tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)
N = len(tst_y)


def loadnz(f):
    z = np.load(f)
    if "tst" not in z.files or z["tst_y"].shape[0] != N or not np.array_equal(z["tst_y"].astype(int), tst_y):
        return None
    return (z["tst"].mean(0) if z["tst"].ndim == 2 else z["tst"]).astype(np.float64)


all_scores = {}
for f in sorted(glob.glob("logs/*.npz")):
    s = loadnz(f)
    if s is not None:
        all_scores[os.path.splitext(os.path.basename(f))[0]] = s

V39 = ["cv_sem20_3", "cv_ep", "drop_bag3", "fusion5_repro", "meta3", "cv_sem10_3"]
base = np.mean([all_scores[n] for n in V39], 0)
rng = np.random.default_rng(0); perm = rng.permutation(N); A, B = perm[:N // 2], perm[N // 2:]


def mf1(score, idx):
    thr = threshold_for_pos_rate(score[A], 0.4952)
    return f1_score(tst_y[idx], (score[idx] >= thr).astype(int), average="macro")


rb = rankdata(base)
base_b = mf1(base, B)
print(f"v39 base: halfB mF1={base_b:.4f}\n", flush=True)
print(f"{'member':16s} {'corr':>7s}  best-inject (w on A -> halfB)", flush=True)
cands = ["magnn3", "lgcn3", "crossview7", "sslw5_7", "focal7", "citonly3",
         "cociteauth7", "cociteauth3", "hgnn", "h192", "prop3", "relfusion5"]
for nm in cands:
    if nm not in all_scores:
        continue
    s = all_scores[nm]
    corr = np.corrcoef(base, s)[0, 1]
    rs = rankdata(s)
    bestA = None
    for w in (0.05, 0.1, 0.15, 0.2, 0.3):
        blend = (1 - w) * rb + w * rs
        mA = mf1(blend, A)
        if bestA is None or mA > bestA[0]:
            bestA = (mA, w, blend)
    bB = mf1(bestA[2], B)
    flag = "  <-- HELPS" if bB > base_b + 1e-4 else ""
    print(f"{nm:16s} {corr:7.3f}  w={bestA[1]:.2f} halfB={bB:.4f}{flag}", flush=True)

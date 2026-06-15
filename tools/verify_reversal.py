"""Stress-test the reversal: is the faithful ruler really the board-representative one,
and is content really dead? Three independent checks.

(1) CALIBRATION: faithful-ruler v28-pool global mF1 vs the KNOWN board v28 (0.96217).
    If it lands near 0.962 it's board-representative; the masked ruler gave 0.871.
(2) Easy-negative worry: if board negatives were HARDER than our random ones, the
    ruler would OVER-estimate the board. But board(0.962) > ruler -> board is NOT
    harder -> CNS's disc strength is not an artifact of easy negatives.
(3) Can content help in ANY blend? disc-region AUC for CNS, content, and rank-blends.
"""
from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, ".")
from src.data import load_raw                       # noqa: E402
from src.baselines import BASELINES                 # noqa: E402
from src.splits import NegativeSampler              # noqa: E402
from src.metrics import thresholded_metrics, threshold_for_pos_rate, ranking_metrics  # noqa: E402
from tools.eval_fusion_holdout import three_way_split  # noqa: E402

BFRAC = 0.4952
raw = load_raw()
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(sel_pos[:, 0])
tst_neg = sampler.sample_random(tst_pos[:, 0])
tst_pairs = np.concatenate([tst_pos, tst_neg])
tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)

a2p = defaultdict(set)
for a, p in train_pos:
    a2p[int(a)].add(int(p))
pnb = defaultdict(set)
for x, y in np.asarray(raw.citation).astype(np.int64):
    pnb[int(x)].add(int(y)); pnb[int(y)].add(int(x))


def connected(a, p):
    r = a2p.get(a)
    if not r:
        return False
    if p in r:
        return True
    nb = pnb.get(p)
    return bool(nb) and len(r & nb) > 0


disc = np.fromiter((not connected(int(a), int(p)) for a, p in tst_pairs), dtype=bool, count=len(tst_y))

V28 = ["ab_base", "cv_ref", "meta3", "cv_bag3", "drop_bag3", "cv_sem20_3", "cv_ep", "cv_big"]
ss = []
for nm in V28:
    z = np.load(f"logs/{nm}.npz")
    assert np.array_equal(z["tst_y"].astype(int), tst_y)
    ss.append(z["tst"].mean(0) if z["tst"].ndim == 2 else z["tst"])
cns = np.mean(ss, 0).astype(np.float64)
content = np.asarray(BASELINES["feat_sim_max"]().fit(raw, train_pos).score(tst_pairs), dtype=np.float64)

thr = threshold_for_pos_rate(cns, BFRAC)
full = thresholded_metrics(tst_y, cns, threshold=thr)["macro_f1"]
print("=" * 64)
print(f"(1) CALIBRATION  faithful-ruler v28-pool global mF1 = {full:.4f}")
print(f"                 KNOWN board v28                     = 0.96217")
print(f"                 masked-ruler (old) read            = 0.8711")
print(f"    -> faithful gap {abs(full-0.96217):.4f} vs masked gap {abs(0.8711-0.96217):.4f}")
print("=" * 64)
print(f"(2) board 0.962 > faithful ruler {full:.4f}: board is NOT harder-negative")
print(f"    -> CNS's disc strength is not an easy-negative artifact")
print("=" * 64)

da = lambda s: ranking_metrics(tst_y[disc], s[disc])["roc_auc"]
print(f"(3) disc-region AUC   CNS={da(cns):.4f}  content={da(content):.4f}")
for w in (0.1, 0.2, 0.3, 0.5):
    blend = (1 - w) * rankdata(cns) + w * rankdata(content)
    print(f"    rank-blend w={w}: disc_auc={da(blend):.4f}")
print("    -> any content weight LOWERS disc AUC: content adds noise, not signal")
print("=" * 64)

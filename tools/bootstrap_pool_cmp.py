"""Bootstrap: is v39 (tight decorr pool) > v28 on the faithful ruler robustly,
or is +0.0023 just ruler noise / greedy overfit? Resample pairs with replacement
and report win-rate and the delta distribution.
"""
from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, ".")
from src.data import load_raw                       # noqa: E402
from src.splits import NegativeSampler              # noqa: E402
from src.metrics import threshold_for_pos_rate, thresholded_metrics  # noqa: E402
from tools.eval_fusion_holdout import three_way_split  # noqa: E402

BFRAC = 0.4952
raw = load_raw()
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(sel_pos[:, 0])
tst_neg = sampler.sample_random(tst_pos[:, 0])
tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)
N = len(tst_y)


def load(n):
    z = np.load(f"logs/{n}.npz")
    assert np.array_equal(z["tst_y"].astype(int), tst_y)
    return z["tst"].mean(0) if z["tst"].ndim == 2 else z["tst"]


V28 = ["ab_base", "cv_ref", "meta3", "cv_bag3", "drop_bag3", "cv_sem20_3", "cv_ep", "cv_big"]
V39 = ["cv_sem20_3", "cv_ep", "drop_bag3", "fusion5_repro", "meta3", "cv_sem10_3"]
s28 = np.mean([load(n) for n in V28], 0)
s39 = np.mean([load(n) for n in V39], 0)


def gmf1(s, idx):
    yy = tst_y[idx]; ss = s[idx]
    thr = threshold_for_pos_rate(ss, BFRAC)
    return thresholded_metrics(yy, ss, threshold=thr)["macro_f1"]


full_idx = np.arange(N)
print(f"point estimate: v28={gmf1(s28, full_idx):.4f}  v39={gmf1(s39, full_idx):.4f}  delta={gmf1(s39, full_idx)-gmf1(s28, full_idx):+.4f}", flush=True)

rng = np.random.default_rng(0)
deltas = []
for b in range(300):
    idx = rng.integers(0, N, size=N)
    deltas.append(gmf1(s39, idx) - gmf1(s28, idx))
deltas = np.array(deltas)
print(f"\nbootstrap (300x): mean delta={deltas.mean():+.4f}  std={deltas.std():.4f}", flush=True)
print(f"  win-rate(v39>v28)={np.mean(deltas>0)*100:.1f}%  5th pct={np.percentile(deltas,5):+.4f}  95th={np.percentile(deltas,95):+.4f}", flush=True)

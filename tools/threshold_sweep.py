"""Free, deployable lever: is pos_rate=0.4952 the macro-F1-optimal predicted-positive
fraction? Split-validated sweep on the faithful ruler (select frac on halfA, report
halfB mF1). If a different frac robustly beats 0.4952, it transfers directly (just a
threshold choice on the board).
"""
from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, ".")
from src.data import load_raw                       # noqa: E402
from src.splits import NegativeSampler              # noqa: E402
from src.metrics import threshold_for_pos_rate, thresholded_metrics  # noqa: E402
from tools.eval_fusion_holdout import three_way_split  # noqa: E402

raw = load_raw()
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(sel_pos[:, 0])
tst_neg = sampler.sample_random(tst_pos[:, 0])
tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)
N = len(tst_y)


def load(n):
    z = np.load(f"logs/{n}.npz")
    return z["tst"].mean(0) if z["tst"].ndim == 2 else z["tst"]


V39 = ["cv_sem20_3", "cv_ep", "drop_bag3", "fusion5_repro", "meta3", "cv_sem10_3"]
s = np.mean([load(n) for n in V39], 0)

rng = np.random.default_rng(0)
perm = rng.permutation(N); A, B = perm[:N // 2], perm[N // 2:]


def mf1(idx, frac):
    thr = threshold_for_pos_rate(s[idx], frac)
    return thresholded_metrics(tst_y[idx], s[idx], threshold=thr)["macro_f1"]


fracs = np.arange(0.40, 0.56, 0.01)
print(f"{'frac':>6s} {'halfA':>8s} {'halfB':>8s}", flush=True)
bestA = None
for f in fracs:
    a, b = mf1(A, f), mf1(B, f)
    mark = ""
    if bestA is None or a > bestA[0]:
        bestA = (a, f)
    print(f"{f:6.2f} {a:8.4f} {b:8.4f}", flush=True)
print(f"\nbest frac on halfA = {bestA[1]:.2f} (mF1={bestA[0]:.4f}); its halfB = {mf1(B, bestA[1]):.4f}", flush=True)
print(f"baseline frac=0.4952 halfB = {mf1(B, 0.4952):.4f}", flush=True)

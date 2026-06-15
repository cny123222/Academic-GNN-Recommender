"""Push the pooling lever to its ceiling, honestly (split-validated).

Split the faithful-ruler pairs into halfA (select) / halfB (evaluate). Greedy
forward selection WITH REPLACEMENT (re-adding a member = up-weighting it) on
halfA, scored by global macro-F1; report the halfB macro-F1 of the resulting
weighted pool. Compare v28, v39, all-member greedy, and weighted. If weighted ~=
v39 on halfB, the pooling lever is maxed and further pooling won't climb.
"""
from __future__ import annotations

import glob
import os
import sys
from collections import Counter, defaultdict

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

scores = {}
for f in sorted(glob.glob("logs/*.npz")):
    nm = os.path.splitext(os.path.basename(f))[0]
    try:
        z = np.load(f)
        if "tst" not in z.files or "tst_y" not in z.files or z["tst_y"].shape[0] != N:
            continue
        if not np.array_equal(z["tst_y"].astype(int), tst_y):
            continue
        scores[nm] = (z["tst"].mean(0) if z["tst"].ndim == 2 else z["tst"]).astype(np.float64)
    except Exception:
        continue

rng = np.random.default_rng(0)
half = rng.permutation(N)
A, B = half[:N // 2], half[N // 2:]


def gmf1(s, idx):
    thr = threshold_for_pos_rate(s[idx], BFRAC)
    return thresholded_metrics(tst_y[idx], s[idx], threshold=thr)["macro_f1"]


def wpool(counter):
    tot = sum(counter.values())
    return sum(scores[n] * c for n, c in counter.items()) / tot


V28 = ["ab_base", "cv_ref", "meta3", "cv_bag3", "drop_bag3", "cv_sem20_3", "cv_ep", "cv_big"]
V39 = ["cv_sem20_3", "cv_ep", "drop_bag3", "fusion5_repro", "meta3", "cv_sem10_3"]
DEPLOY = {"ab_base", "cv_ref", "meta3", "cv_bag3", "drop_bag3", "cv_sem20_3", "cv_ep", "cv_big",
          "fusion5_repro", "cv_sem10_3", "meta_bag3"}

for name, mem in [("v28", V28), ("v39", V39)]:
    c = Counter(mem)
    print(f"{name:18s} halfB mF1={gmf1(wpool(c), B):.4f}", flush=True)


def greedy_weighted(cands, max_steps=12, label=""):
    chosen = Counter()
    best = -1
    for _ in range(max_steps):
        bestc = None
        for c in cands:
            t = chosen.copy(); t[c] += 1
            m = gmf1(wpool(t), A)
            if bestc is None or m > bestc[0]:
                bestc = (m, c)
        if bestc[0] <= best + 1e-5:
            break
        best = bestc[0]; chosen[bestc[1]] += 1
    print(f"\n[{label}] selected-on-A: {dict(chosen)}", flush=True)
    print(f"[{label}] halfA mF1={gmf1(wpool(chosen), A):.4f}  halfB mF1={gmf1(wpool(chosen), B):.4f}", flush=True)
    return chosen


greedy_weighted(sorted(DEPLOY), label="deployable weighted")
greedy_weighted(sorted(scores.keys()), label="ALL-members weighted")

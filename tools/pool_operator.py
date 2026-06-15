"""Does the pooling OPERATOR matter? v39 currently uses probability mean. Test
rank-mean, logit-mean, geometric-mean on the same 6 members (split-validated).
All are board-deployable.
"""
from __future__ import annotations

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


def load(n):
    z = np.load(f"logs/{n}.npz")
    return (z["tst"].mean(0) if z["tst"].ndim == 2 else z["tst"]).astype(np.float64)


V39 = ["cv_sem20_3", "cv_ep", "drop_bag3", "fusion5_repro", "meta3", "cv_sem10_3"]
M = np.stack([load(n) for n in V39])
eps = 1e-6
M_clip = np.clip(M, eps, 1 - eps)
ops = {
    "prob_mean": M.mean(0),
    "rank_mean": np.mean([rankdata(m) for m in M], 0),
    "logit_mean": np.mean(np.log(M_clip / (1 - M_clip)), 0),
    "geo_mean": np.exp(np.mean(np.log(M_clip), 0)),
}
rng = np.random.default_rng(0); perm = rng.permutation(N); A, B = perm[:N // 2], perm[N // 2:]


def mf1(score):
    thr = threshold_for_pos_rate(score[A], 0.4952)
    return f1_score(tst_y[B], (score[B] >= thr).astype(int), average="macro")


for nm, s in ops.items():
    print(f"{nm:12s} halfB mF1={mf1(s):.4f}", flush=True)

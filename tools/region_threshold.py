"""Free deployable lever: region-specific thresholds. Connected (pos~0.97) and
disconnected (pos~0.17) have very different score distributions; one global
threshold may be suboptimal for GLOBAL macro-F1. Connectivity is board-computable,
so two fixed thresholds are deployable.

Split-validated: pick (frac_conn, frac_disc) on halfA by global macro-F1, report
halfB. Compare to the single global threshold.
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

raw = load_raw()
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(sel_pos[:, 0])
tst_neg = sampler.sample_random(tst_pos[:, 0])
tst_pairs = np.concatenate([tst_pos, tst_neg])
tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)
N = len(tst_y)


def load(n):
    z = np.load(f"logs/{n}.npz")
    return z["tst"].mean(0) if z["tst"].ndim == 2 else z["tst"]


V39 = ["cv_sem20_3", "cv_ep", "drop_bag3", "fusion5_repro", "meta3", "cv_sem10_3"]
s = np.mean([load(n) for n in V39], 0).astype(np.float64)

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


disc = np.fromiter((not connected(int(a), int(p)) for a, p in tst_pairs), dtype=bool, count=N)
rng = np.random.default_rng(0); perm = rng.permutation(N); A, B = perm[:N // 2], perm[N // 2:]


def _mf1(y, pred):
    from sklearn.metrics import f1_score
    return f1_score(y, pred, average="macro")


# global single threshold baseline
tg = threshold_for_pos_rate(s[A], 0.4952)
print(f"single global thr: halfB mF1={_mf1(tst_y[B], (s[B]>=tg).astype(int)):.4f}", flush=True)

# region-specific: grid over per-region positive fractions, threshold computed on halfA region scores
conn_fracs = np.arange(0.90, 1.00, 0.01)
disc_fracs = np.arange(0.10, 0.30, 0.02)
best = None
for fc in conn_fracs:
    tc = threshold_for_pos_rate(s[A][~disc[A]], fc) if (~disc[A]).any() else np.inf
    for fd in disc_fracs:
        td = threshold_for_pos_rate(s[A][disc[A]], fd) if disc[A].any() else np.inf
        pred = np.where(disc[A], s[A] >= td, s[A] >= tc).astype(int)
        m = _mf1(tst_y[A], pred)
        if best is None or m > best[0]:
            best = (m, fc, fd, tc, td)
_, fc, fd, tc, td = best
predB = np.where(disc[B], s[B] >= td, s[B] >= tc).astype(int)
print(f"region thr: best halfA (conn_frac={fc:.2f} disc_frac={fd:.2f}) -> halfB mF1={_mf1(tst_y[B], predB):.4f}", flush=True)
print(f"  (global baseline halfB = {_mf1(tst_y[B], (s[B]>=tg).astype(int)):.4f})", flush=True)

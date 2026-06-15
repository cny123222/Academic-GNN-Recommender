"""Does PER-REGION thresholding beat a single global threshold?

Faithful-ruler finding: CNS disc-region AUC ~0.967 (ranking is good) yet errors
concentrate in disc FN. If disc scores sit systematically LOWER than conn scores,
a single global threshold under-predicts positives in the disc region -> FN.
Fix = lower the threshold (predict more positives) in the disc region only.

This is a pure POST-PROCESSING lever: if it helps on the rebalanced faithful
ruler (real labels, board proportions), it can be applied directly to ANY board
submission's raw scores (incl. the champion d13) with zero retraining.
"""
from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, ".")
from src.data import load_raw                       # noqa: E402
from src.splits import NegativeSampler              # noqa: E402
from src.metrics import threshold_for_pos_rate      # noqa: E402
from tools.eval_fusion_holdout import three_way_split  # noqa: E402

raw = load_raw()
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(sel_pos[:, 0])
tst_neg = sampler.sample_random(tst_pos[:, 0])
tst_pairs = np.concatenate([tst_pos, tst_neg])
tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)

dw = np.load("logs/cns_warm.npz")
assert np.array_equal(dw["tst_y"].astype(int), tst_y), "pair reconstruction mismatch"
cns = dw["tst"].mean(0).astype(np.float64)
print(f"reconstructed {len(tst_pairs)} pairs", flush=True)

# full-graph connectivity (train_pos only)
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


disc = np.fromiter((not connected(int(a), int(p)) for a, p in tst_pairs),
                   dtype=bool, count=len(tst_pairs))
print(f"raw disc_share={disc.mean():.3f} disc_pos={tst_y[disc].mean():.3f} "
      f"conn_pos={tst_y[~disc].mean():.3f}", flush=True)

# rebalance to board proportions (same as ruler_faithful)
DISC_SHARE = 0.585; BFRAC = 0.4952
COLD_POS = 0.20; WARM_POS = (BFRAC - DISC_SHARE * COLD_POS) / (1 - DISC_SHARE)
rng = np.random.default_rng(0)


def pick(mask, pos_rate, n, seed):
    r = np.random.default_rng(seed)
    pos = np.flatnonzero(mask & (tst_y == 1))
    neg = np.flatnonzero(mask & (tst_y == 0))
    npos = int(round(n * pos_rate)); nneg = n - npos
    pi = r.choice(pos, npos, replace=len(pos) < npos)
    ni = r.choice(neg, nneg, replace=len(neg) < nneg)
    return np.concatenate([pi, ni])


n_disc = int(disc.sum()); n_total = int(round(n_disc / DISC_SHARE))
ci = pick(disc, COLD_POS, n_disc, 1)
wi = pick(~disc, WARM_POS, n_total - n_disc, 2)
keep = np.concatenate([wi, ci])
y = tst_y[keep]
reg_disc = np.concatenate([np.zeros(len(wi), bool), np.ones(len(ci), bool)])
s = cns[keep]
print(f"rebalanced: {len(y)} pairs pos={y.mean():.3f} disc={reg_disc.mean():.3f}", flush=True)

# score distribution by region
print(f"\nscore medians: conn={np.median(s[~reg_disc]):.4f} disc={np.median(s[reg_disc]):.4f}", flush=True)
print(f"score means:   conn={s[~reg_disc].mean():.4f} disc={s[reg_disc].mean():.4f}", flush=True)

# baseline: single global threshold at board pos rate
thr_g = threshold_for_pos_rate(s, BFRAC)
pred_g = (s >= thr_g).astype(int)
base = f1_score(y, pred_g, average="macro")
print(f"\nGLOBAL thr={thr_g:.4f} posrate={pred_g.mean():.3f} macro_f1={base:.4f}", flush=True)
print(f"  conn region implied posrate={pred_g[~reg_disc].mean():.3f}  "
      f"disc region implied posrate={pred_g[reg_disc].mean():.3f}", flush=True)

# region-specific thresholds: sweep (conn_posrate, disc_posrate) grid
print(f"\n--- region-specific posrate sweep ---", flush=True)
best = (base, None, None)
conn_grid = np.round(np.arange(0.55, 0.86, 0.02), 3)
disc_grid = np.round(np.arange(0.05, 0.41, 0.02), 3)
for pc in conn_grid:
    for pd in disc_grid:
        pred = np.zeros(len(y), int)
        thr_c = threshold_for_pos_rate(s[~reg_disc], pc)
        thr_d = threshold_for_pos_rate(s[reg_disc], pd)
        pred[~reg_disc] = (s[~reg_disc] >= thr_c).astype(int)
        pred[reg_disc] = (s[reg_disc] >= thr_d).astype(int)
        m = f1_score(y, pred, average="macro")
        if m > best[0]:
            best = (m, pc, pd)
print(f"BEST region macro_f1={best[0]:.4f}  conn_posrate={best[1]}  disc_posrate={best[2]}", flush=True)
print(f"delta vs global = {best[0]-base:+.4f}", flush=True)

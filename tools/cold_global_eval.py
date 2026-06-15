"""GLOBAL single-threshold test: does improving the cold-region RANKING (via
content) raise the BOARD-style global macro-F1?

Combines real CNS scores from two dumps at board proportions:
  - warm/connected  (logs/cns_warm.npz, normal split)  -> 41.5% of pairs, ~91% pos
  - cold/disconnected (logs/cns_cold.npz, --cold-ruler) -> 58.5% of pairs, ~20% pos
overall ~49.5% pos, matching the board (diag_board_dist.py).

CNS-only baseline = single global threshold (pos-rate 0.495) over the combined CNS
probabilities. Then we REORDER the cold pairs by a CNS+content blend while KEEPING
the cold region's score-value distribution identical (quantile-preserving), so the
global threshold cuts the SAME number of cold pairs -- isolating the pure
ranking-quality effect. This is exactly deployable on the board (reorder
disconnected pairs by the better cold ranker, keep their CNS value slots).
"""
from __future__ import annotations

import dataclasses
import sys

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, ".")
from src.data import load_raw                       # noqa: E402
from src.baselines import BASELINES                 # noqa: E402
from src.splits import NegativeSampler              # noqa: E402
from src.metrics import thresholded_metrics, threshold_for_pos_rate  # noqa: E402

COLD_POS_RATE = 0.20
WARM_POS_RATE = 0.91
DISC_SHARE = 0.585

raw = load_raw(); P = raw.num_papers
refs = raw.train_refs.astype(np.int64)

# ---- cold dump + reconstructed pairs + content ----
rng_cr = np.random.default_rng(0)
refcnt = np.bincount(refs[:, 1], minlength=P)
eligible = np.where(refcnt >= 2)[0]
cold_papers = rng_cr.choice(eligible, size=int(len(eligible) * 0.10), replace=False)
cold_set = np.zeros(P, dtype=bool); cold_set[cold_papers] = True
cold_pos = refs[cold_set[refs[:, 1]]]; train_pos_cold = refs[~cold_set[refs[:, 1]]]
cp = rng_cr.permutation(len(cold_pos)); half = len(cp) // 2
tst_pos = cold_pos[cp[half:]]
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(cold_pos[cp[:half]][:, 0])           # consume sel RNG (match dump)
tst_neg = sampler.sample_random(tst_pos[:, 0])
cold_pairs = np.concatenate([tst_pos, tst_neg])
dc = np.load("logs/cns_cold.npz")
assert np.array_equal(np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int), dc["tst_y"].astype(int))
cold_cns = dc["tst"].mean(0); cold_y = dc["tst_y"].astype(int)
cit = np.asarray(raw.citation).astype(np.int64)
keep = ~(cold_set[cit[:, 0]] | cold_set[cit[:, 1]])
raw_masked = dataclasses.replace(raw, citation=cit[keep])
cold_con = np.asarray(BASELINES["feat_sim_max"]().fit(raw_masked, train_pos_cold).score(cold_pairs), dtype=np.float64)

# ---- warm dump (labels + CNS only) ----
dw = np.load("logs/cns_warm.npz")
warm_cns = dw["tst"].mean(0); warm_y = dw["tst_y"].astype(int)


def subsample(y, rate, seed):
    r = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    npos = int(round(len(neg) * rate / (1 - rate)))
    if npos <= len(pos):
        keep = np.concatenate([r.choice(pos, npos, replace=False), neg])
    else:                                  # not enough pos: drop negs instead
        nneg = int(round(len(pos) * (1 - rate) / rate))
        keep = np.concatenate([pos, r.choice(neg, nneg, replace=False)])
    return keep


ci = subsample(cold_y, COLD_POS_RATE, 1)
wi = subsample(warm_y, WARM_POS_RATE, 2)
# size cold:warm to DISC_SHARE
n_warm = len(wi); n_cold_target = int(round(n_warm * DISC_SHARE / (1 - DISC_SHARE)))
if n_cold_target < len(ci):
    ci = np.random.default_rng(3).choice(ci, n_cold_target, replace=False)
else:
    wi = np.random.default_rng(3).choice(wi, int(round(len(ci) * (1 - DISC_SHARE) / DISC_SHARE)), replace=False)

c_cns, c_y, c_con = cold_cns[ci], cold_y[ci], cold_con[ci]
w_cns, w_y = warm_cns[wi], warm_y[wi]

y = np.concatenate([w_y, c_y])
disc = np.concatenate([np.zeros(len(w_y), bool), np.ones(len(c_y), bool)])
print(f"combined: {len(y)} pairs  pos={y.mean():.3f}  disc_share={disc.mean():.3f}", flush=True)

def gmf1(score):
    thr = threshold_for_pos_rate(score, y.mean())
    return thresholded_metrics(y, score, threshold=thr)["macro_f1"]

# CNS-only baseline (global threshold over combined CNS probs)
base_score = np.concatenate([w_cns, c_cns])
base = gmf1(base_score)
print(f"\nCNS-only global macro-F1 = {base:.4f}", flush=True)

# quantile-preserving reorder of cold by CNS+content blend
def reorder_cold(w):
    blend = (1 - w) * rankdata(c_cns) + w * rankdata(c_con)
    vals = np.sort(c_cns)                       # keep cold value distribution
    new_cold = np.empty_like(c_cns)
    new_cold[np.argsort(blend)] = vals          # worst blend -> lowest CNS value
    return np.concatenate([w_cns, new_cold])

print(f"\n{'blend w':>8s} {'global_mF1':>11s}  delta", flush=True)
for w in [0.2, 0.4, 0.6, 0.8, 1.0]:
    m = gmf1(reorder_cold(w))
    print(f"{w:8.1f} {m:11.4f}  {m-base:+.4f}", flush=True)

"""Decisive cold-region test with REAL CNS scores (logs/cns_cold.npz).

Replays the deterministic --cold-ruler split to recover the exact sel/tst PAIRS,
verifies labels against the dump, computes content (feat_sim_max) on the same
pairs, then -- at the BOARD-realistic disconnected base rate (~20% pos) -- asks
whether blending content into the REAL CNS score raises the cold-region macro-F1
(region-local best threshold). If content can't beat CNS even with an oracle
local threshold, the direction is dead; if it can, the only remaining risk is
global-threshold transfer.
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
from src.metrics import thresholded_metrics, ranking_metrics, _best_macro_f1_threshold  # noqa: E402

raw = load_raw()
P = raw.num_papers
refs = raw.train_refs.astype(np.int64)

# ---- replay --cold-ruler split (seed 0) ----
rng_cr = np.random.default_rng(0)
refcnt = np.bincount(refs[:, 1], minlength=P)
eligible = np.where(refcnt >= 2)[0]
cold_papers = rng_cr.choice(eligible, size=int(len(eligible) * 0.10), replace=False)
cold_set = np.zeros(P, dtype=bool); cold_set[cold_papers] = True
cold_pos = refs[cold_set[refs[:, 1]]]
train_pos = refs[~cold_set[refs[:, 1]]]
cp = rng_cr.permutation(len(cold_pos)); half = len(cp) // 2
sel_pos = cold_pos[cp[:half]]; tst_pos = cold_pos[cp[half:]]

sampler = NegativeSampler(raw, raw.train_refs, seed=0)
sel_neg = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])
sel_pairs = np.concatenate([sel_pos, sel_neg]); sel_y = np.r_[np.ones(len(sel_pos)), np.zeros(len(sel_neg))]
tst_pairs = np.concatenate([tst_pos, tst_neg]); tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))]

d = np.load("logs/cns_cold.npz")
assert np.array_equal(sel_y.astype(int), d["sel_y"].astype(int)), "sel label mismatch"
assert np.array_equal(tst_y.astype(int), d["tst_y"].astype(int)), "tst label mismatch"
print("label replay verified against dump", flush=True)

cns_sel = d["sel"].mean(0); cns_tst = d["tst"].mean(0)

# content on the SAME pairs (masked graph: cold papers' citations removed)
cit = np.asarray(raw.citation).astype(np.int64)
keep = ~(cold_set[cit[:, 0]] | cold_set[cit[:, 1]])
raw_masked = dataclasses.replace(raw, citation=cit[keep])
fsm = BASELINES["feat_sim_max"]().fit(raw_masked, train_pos)
con_sel = np.asarray(fsm.score(sel_pairs), dtype=np.float64)
con_tst = np.asarray(fsm.score(tst_pairs), dtype=np.float64)


def rn(s):
    return (rankdata(s) - 1) / (len(s) - 1)


def subsample_to_rate(y, rate, seed=1):
    """Drop positives so that positive rate == `rate` (keep all negatives)."""
    r = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    n_pos_keep = int(round(len(neg) * rate / (1 - rate)))
    n_pos_keep = min(n_pos_keep, len(pos))
    keep_pos = r.choice(pos, size=n_pos_keep, replace=False)
    idx = np.concatenate([keep_pos, neg]); r.shuffle(idx)
    return idx


print(f"\n{'cold pos rate':>14s} {'CNS_mF1':>9s} {'content_mF1':>12s} "
      f"{'best blend_mF1':>15s} {'best_w':>7s}  (CNS_auc/con_auc/blend_auc)", flush=True)
for rate in [0.50, 0.30, 0.20, 0.10]:
    idx = subsample_to_rate(tst_y, rate)
    y = tst_y[idx]; cns = rn(cns_tst[idx]); con = rn(con_tst[idx])
    def mf1(s):
        thr = _best_macro_f1_threshold(y, s).threshold
        return thresholded_metrics(y, s, threshold=thr)["macro_f1"]
    cns_m = mf1(cns); con_m = mf1(con)
    best_m, best_w = -1, 0
    for w in np.linspace(0, 1, 11):
        m = mf1((1 - w) * cns + w * con)
        if m > best_m: best_m, best_w = m, w
    cns_a = ranking_metrics(y, cns)["roc_auc"]; con_a = ranking_metrics(y, con)["roc_auc"]
    bl_a = ranking_metrics(y, (1 - best_w) * cns + best_w * con)["roc_auc"]
    print(f"{rate:14.2f} {cns_m:9.4f} {con_m:12.4f} {best_m:15.4f} {best_w:7.2f}  "
          f"({cns_a:.3f}/{con_a:.3f}/{bl_a:.3f})", flush=True)

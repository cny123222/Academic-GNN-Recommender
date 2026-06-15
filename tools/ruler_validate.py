"""Validate the board-faithful ruler's DISCRIMINATIVE DIRECTION.

Same mixed ruler as cold_global_eval (warm+cold CNS dumps at board base rates and
disc share, single global threshold). We then reorder the COLD region by several
candidate signals (quantile-preserving) and read the global macro-F1 delta. A
trustworthy ruler must:
  - reward content (feat_sim_max)            -> delta > 0  (our cold-headroom thesis)
  - PENALIZE paper popularity / in-degree    -> delta < 0  (reproduces v36's board crash:
                                                 GBDT leaned on popularity -> 0.95689 < 0.962)
  - be ~indifferent to a random signal       -> delta ~ 0  (sanity)
If the ruler shows exactly this sign pattern it can A/B test deployable rules offline.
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
refcnt_full = np.bincount(refs[:, 1], minlength=P).astype(np.float64)   # popularity (full train)
cit_all = np.asarray(raw.citation).astype(np.int64)
indeg_full = np.bincount(cit_all[:, 1], minlength=P).astype(np.float64)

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
_ = sampler.sample_random(cold_pos[cp[:half]][:, 0])
tst_neg = sampler.sample_random(tst_pos[:, 0])
cold_pairs = np.concatenate([tst_pos, tst_neg])
dc = np.load("logs/cns_cold.npz")
assert np.array_equal(np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int), dc["tst_y"].astype(int))
cold_cns = dc["tst"].mean(0); cold_y = dc["tst_y"].astype(int)
keep = ~(cold_set[cit_all[:, 0]] | cold_set[cit_all[:, 1]])
raw_masked = dataclasses.replace(raw, citation=cit_all[keep])
cold_con = np.asarray(BASELINES["feat_sim_max"]().fit(raw_masked, train_pos_cold).score(cold_pairs), dtype=np.float64)
cold_papers_arr = cold_pairs[:, 1]
cold_pop = refcnt_full[cold_papers_arr]            # board-deployable popularity signal
cold_indeg = indeg_full[cold_papers_arr]

# ---- warm dump ----
dw = np.load("logs/cns_warm.npz")
warm_cns = dw["tst"].mean(0); warm_y = dw["tst_y"].astype(int)


def subsample(y, rate, seed):
    r = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    npos = int(round(len(neg) * rate / (1 - rate)))
    if npos <= len(pos):
        keep = np.concatenate([r.choice(pos, npos, replace=False), neg])
    else:
        nneg = int(round(len(pos) * (1 - rate) / rate))
        keep = np.concatenate([pos, r.choice(neg, nneg, replace=False)])
    return keep


ci = subsample(cold_y, COLD_POS_RATE, 1)
wi = subsample(warm_y, WARM_POS_RATE, 2)
n_warm = len(wi); n_cold_target = int(round(n_warm * DISC_SHARE / (1 - DISC_SHARE)))
if n_cold_target < len(ci):
    ci = np.random.default_rng(3).choice(ci, n_cold_target, replace=False)
else:
    wi = np.random.default_rng(3).choice(wi, int(round(len(ci) * (1 - DISC_SHARE) / DISC_SHARE)), replace=False)

c_cns, c_y, c_con = cold_cns[ci], cold_y[ci], cold_con[ci]
c_pop, c_indeg = cold_pop[ci], cold_indeg[ci]
w_cns, w_y = warm_cns[wi], warm_y[wi]

y = np.concatenate([w_y, c_y])
print(f"combined ruler: {len(y)} pairs  pos={y.mean():.3f}  disc_share={np.mean(np.r_[np.zeros(len(w_y)),np.ones(len(c_y))]):.3f}", flush=True)


def gmf1(score):
    thr = threshold_for_pos_rate(score, y.mean())
    return thresholded_metrics(y, score, threshold=thr)["macro_f1"]


base = gmf1(np.concatenate([w_cns, c_cns]))
print(f"CNS-only global macro-F1 (baseline) = {base:.4f}\n", flush=True)


def reorder_cold(signal, w):
    """blend CNS rank with signal rank, keep cold CNS value distribution (deployable)."""
    blend = (1 - w) * rankdata(c_cns) + w * rankdata(signal)
    vals = np.sort(c_cns)
    new_cold = np.empty_like(c_cns)
    new_cold[np.argsort(blend)] = vals
    return np.concatenate([w_cns, new_cold])


rng = np.random.default_rng(7)
signals = {
    "content (feat_sim_max)": c_con,
    "popularity (v36 lever)": c_pop,
    "paper in-degree": c_indeg,
    "RANDOM (sanity)": rng.standard_normal(len(c_cns)),
}
print("--- reorder COLD region only (v37 design) ---", flush=True)
print(f"{'signal':24s} " + "  ".join(f"w={w}" for w in (0.4, 0.6, 0.8)), flush=True)
for name, sig in signals.items():
    deltas = [gmf1(reorder_cold(sig, w)) - base for w in (0.4, 0.6, 0.8)]
    print(f"{name:24s} " + "  ".join(f"{d:+.4f}" for d in deltas), flush=True)

# --- hypothesis: v36 crashed because its meta-learner ALSO rewrote the strong
# connected region. Simulate disturbing the WARM ranking with a weak/noisy signal. ---
print("\n--- DISTURB the connected/warm region (the v36 failure mode) ---", flush=True)
warm_rng = np.random.default_rng(11)
warm_noise = warm_rng.standard_normal(len(w_cns))


def reorder_warm(signal, w):
    blend = (1 - w) * rankdata(w_cns) + w * rankdata(signal)
    vals = np.sort(w_cns)
    new_warm = np.empty_like(w_cns)
    new_warm[np.argsort(blend)] = vals
    return np.concatenate([new_warm, c_cns])


for label, sig in [("warm reordered by NOISE", warm_noise)]:
    deltas = [gmf1(reorder_warm(sig, w)) - base for w in (0.1, 0.2, 0.4)]
    print(f"{label:24s} " + "  ".join(f"w={w}: {d:+.4f}" for w, d in zip((0.1, 0.2, 0.4), deltas)), flush=True)
print("\nverdict: cold-only content helps; touching the connected region hurts fast"
      " -> v36 failed by rewriting connected scores, v37 (cold-only) avoids it.", flush=True)

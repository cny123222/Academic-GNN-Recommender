"""Board-FAITHFUL ruler WITHOUT masking artifacts.

The earlier cold ruler masked ALL of a cold paper's edges, making its CNS weaker
than the board's disconnected-region CNS (which sees the full graph) -> Δ was an
optimistic upper bound. Here we avoid masking entirely:

  Reconstruct the normal three_way_split TEST pairs (CNS was trained on the FULL
  graph -> board-faithful scores, already dumped in logs/cns_warm.npz), then split
  them by FULL-graph connectivity. The DISCONNECTED subgroup (random negs ~98.6%
  disc + ~25% of positives that are disc) naturally has ~20% pos rate -- matching
  the board cold region -- with honest, un-handicapped CNS scores.

Then we measure the cold-region content reorder lift under a single global
threshold at board proportions. THIS magnitude is trustworthy.
"""
from __future__ import annotations

import sys
import time
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, ".")
from src.data import load_raw                       # noqa: E402
from src.baselines import BASELINES                 # noqa: E402
from src.splits import NegativeSampler              # noqa: E402
from src.metrics import thresholded_metrics, threshold_for_pos_rate, ranking_metrics  # noqa: E402
from tools.eval_fusion_holdout import three_way_split  # noqa: E402

raw = load_raw(); P = raw.num_papers
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(sel_pos[:, 0])              # consume sel RNG to match dump order
tst_neg = sampler.sample_random(tst_pos[:, 0])
tst_pairs = np.concatenate([tst_pos, tst_neg])
tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)

dw = np.load("logs/cns_warm.npz")
assert np.array_equal(dw["tst_y"].astype(int), tst_y), "pair reconstruction mismatch vs cns_warm dump"
cns = dw["tst"].mean(0)
print(f"reconstructed {len(tst_pairs)} warm-dump pairs, labels match dump", flush=True)

# content (full graph, board-deployable)
t0 = time.time()
content = np.asarray(BASELINES["feat_sim_max"]().fit(raw, train_pos).score(tst_pairs), dtype=np.float64)
print(f"content scored {time.time()-t0:.1f}s", flush=True)

# full-graph connectivity (train_pos only -> matches what the model/board can compute)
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


disc = np.fromiter((not connected(int(a), int(p)) for a, p in tst_pairs), dtype=bool, count=len(tst_pairs))
print(f"\ndisc_share={disc.mean():.3f}  disc_pos_rate={tst_y[disc].mean():.3f}  conn_pos_rate={tst_y[~disc].mean():.3f}", flush=True)
print(f"CNS  cold_auc={ranking_metrics(tst_y[disc], cns[disc])['roc_auc']:.4f}  "
      f"content cold_auc={ranking_metrics(tst_y[disc], content[disc])['roc_auc']:.4f}", flush=True)

# ---- rebalance to board proportions: disc_share 0.585, overall pos 0.495 ----
DISC_SHARE = 0.585; BFRAC = 0.4952
COLD_POS = 0.20; WARM_POS = (BFRAC - DISC_SHARE * COLD_POS) / (1 - DISC_SHARE)
print(f"target: disc={DISC_SHARE} cold_pos={COLD_POS} -> warm_pos={WARM_POS:.3f}", flush=True)


def pick(mask_region, target_pos, n_target, seed):
    idx = np.where(mask_region)[0]
    pos = idx[tst_y[idx] == 1]; neg = idx[tst_y[idx] == 0]
    npos = int(round(n_target * target_pos)); nneg = n_target - npos
    r = np.random.default_rng(seed)
    if npos > len(pos) or nneg > len(neg):
        scale = min(len(pos) / max(npos, 1), len(neg) / max(nneg, 1))
        npos = int(npos * scale); nneg = int(nneg * scale)
    return np.concatenate([r.choice(pos, npos, replace=False), r.choice(neg, nneg, replace=False)])


n_disc = int(disc.sum()); n_total = int(round(n_disc / DISC_SHARE))
ci = pick(disc, COLD_POS, n_disc, 1)
wi = pick(~disc, WARM_POS, n_total - n_disc, 2)
keep = np.concatenate([wi, ci])
y = tst_y[keep]; reg_disc = np.concatenate([np.zeros(len(wi), bool), np.ones(len(ci), bool)])
print(f"\nrebalanced ruler: {len(y)} pairs pos={y.mean():.3f} disc={reg_disc.mean():.3f}", flush=True)

c_cns = cns[keep]; c_con = content[keep]


def gmf1(score):
    thr = threshold_for_pos_rate(score, y.mean())
    return thresholded_metrics(y, score, threshold=thr)["macro_f1"]


base = gmf1(c_cns)
print(f"CNS-only global macro-F1 = {base:.4f}", flush=True)


def reorder(w):
    cd = c_cns[reg_disc]
    blend = (1 - w) * rankdata(cd) + w * rankdata(c_con[reg_disc])
    vals = np.sort(cd); new = np.empty_like(cd)
    new[np.argsort(blend)] = vals
    out = c_cns.copy(); out[reg_disc] = new
    return out


print(f"\n{'w':>5s} {'global_mF1':>11s}  delta  (FAITHFUL, no-mask)", flush=True)
for w in (0.2, 0.4, 0.6, 0.8, 1.0):
    m = gmf1(reorder(w))
    print(f"{w:5.1f} {m:11.4f}  {m-base:+.4f}", flush=True)

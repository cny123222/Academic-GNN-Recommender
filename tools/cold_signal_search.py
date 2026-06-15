"""T1: search the strongest COLD-region reorder signal on the board-faithful ruler.

Only the disconnected region is reordered (quantile-preserving, connected region
untouched -- v37 design). We compare single signals and rank-blended combinations,
reporting the global macro-F1 delta vs CNS-only baseline. We also report each
signal's correlation with the CNS cold score, to prefer ORTHOGONAL signals (more
likely to transfer to the board, where CNS already partly sees popularity).
"""
from __future__ import annotations

import dataclasses
import sys

import numpy as np
import torch
from scipy.stats import rankdata

sys.path.insert(0, ".")
from src.data import load_raw                       # noqa: E402
from src.baselines import BASELINES                 # noqa: E402
from src.splits import NegativeSampler              # noqa: E402
from src.metrics import thresholded_metrics, threshold_for_pos_rate  # noqa: E402

COLD_POS_RATE = 0.20; WARM_POS_RATE = 0.91; DISC_SHARE = 0.585
device = "cuda" if torch.cuda.is_available() else "cpu"

raw = load_raw(); P = raw.num_papers
refs = raw.train_refs.astype(np.int64)
refcnt_full = np.bincount(refs[:, 1], minlength=P).astype(np.float64)
cit_all = np.asarray(raw.citation).astype(np.int64)
indeg_full = np.bincount(cit_all[:, 1], minlength=P).astype(np.float64)

# ---- cold split reconstruction (matches cns_cold.npz) ----
rng_cr = np.random.default_rng(0)
eligible = np.where(refcnt_full >= 2)[0]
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

# ---- content signals on cold pairs (masked graph, board-deployable: only paper_feature) ----
con_max = np.asarray(BASELINES["feat_sim_max"]().fit(raw_masked, train_pos_cold).score(cold_pairs), dtype=np.float64)
con_mean = np.asarray(BASELINES["feature_sim"]().fit(raw_masked, train_pos_cold).score(cold_pairs), dtype=np.float64)

# top-5 cosine of paper to author's cited papers (own impl, masked-graph profile)
pf_n = torch.nn.functional.normalize(raw.paper_feature.to(device), dim=1)
from collections import defaultdict
a2p = defaultdict(list)
for a, p in train_pos_cold:
    a2p[int(a)].append(int(p))
REFCAP = 64
refs_pad = np.zeros((raw.num_authors, REFCAP), dtype=np.int64)
refs_len = np.zeros(raw.num_authors, dtype=np.int64)
for a, ps in a2p.items():
    pl = ps[:REFCAP]; refs_pad[a, :len(pl)] = pl; refs_len[a] = len(pl)
refs_pad_t = torch.tensor(refs_pad, device=device)
con_t5 = np.zeros(len(cold_pairs))
bs = 8192
for b in range(0, len(cold_pairs), bs):
    ap = cold_pairs[b:b+bs]
    a = torch.tensor(ap[:, 0], device=device); p = torch.tensor(ap[:, 1], device=device)
    sim = (pf_n[refs_pad_t[a]] * pf_n[p].unsqueeze(1)).sum(-1)
    rl = torch.tensor(refs_len[ap[:, 0]], device=device).clamp(min=1)
    mask = torch.arange(REFCAP, device=device)[None, :] < rl[:, None]
    sim = sim.masked_fill(~mask, -2.0)
    t5 = torch.topk(sim, min(5, REFCAP), dim=1).values
    t5 = t5.masked_fill(t5 < -1.5, float("nan"))
    con_t5[b:b+bs] = torch.nanmean(t5, dim=1).cpu().numpy()
con_t5 = np.nan_to_num(con_t5, nan=0.0)

pop = refcnt_full[cold_pairs[:, 1]]; indeg = indeg_full[cold_pairs[:, 1]]

# ---- warm dump + subsample to board base rates ----
dw = np.load("logs/cns_warm.npz")
warm_cns = dw["tst"].mean(0); warm_y = dw["tst_y"].astype(int)


def subsample(y, rate, seed):
    r = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    npos = int(round(len(neg) * rate / (1 - rate)))
    if npos <= len(pos):
        return np.concatenate([r.choice(pos, npos, replace=False), neg])
    nneg = int(round(len(pos) * (1 - rate) / rate))
    return np.concatenate([pos, r.choice(neg, nneg, replace=False)])


ci = subsample(cold_y, COLD_POS_RATE, 1); wi = subsample(warm_y, WARM_POS_RATE, 2)
n_cold_target = int(round(len(wi) * DISC_SHARE / (1 - DISC_SHARE)))
if n_cold_target < len(ci):
    ci = np.random.default_rng(3).choice(ci, n_cold_target, replace=False)
else:
    wi = np.random.default_rng(3).choice(wi, int(round(len(ci) * (1 - DISC_SHARE) / DISC_SHARE)), replace=False)

c_cns, c_y = cold_cns[ci], cold_y[ci]
S = {"content_max": con_max[ci], "content_mean": con_mean[ci], "content_t5": con_t5[ci],
     "popularity": pop[ci], "indeg": indeg[ci]}
w_cns, w_y = warm_cns[wi], warm_y[wi]

y = np.concatenate([w_y, c_y])
print(f"ruler: {len(y)} pairs pos={y.mean():.3f} disc={len(c_y)/len(y):.3f}", flush=True)
print("corr(signal, CNS_cold)  [lower = more orthogonal]:", flush=True)
for k, v in S.items():
    print(f"  {k:14s} {np.corrcoef(v, c_cns)[0,1]:+.3f}  corr(label)={np.corrcoef(v, c_y)[0,1]:+.3f}", flush=True)


def gmf1(score):
    thr = threshold_for_pos_rate(score, y.mean())
    return thresholded_metrics(y, score, threshold=thr)["macro_f1"]


base = gmf1(np.concatenate([w_cns, c_cns]))
print(f"\nCNS-only baseline = {base:.4f}", flush=True)


def reorder(sig, w):
    blend = (1 - w) * rankdata(c_cns) + w * rankdata(sig)
    vals = np.sort(c_cns); new = np.empty_like(c_cns)
    new[np.argsort(blend)] = vals
    return np.concatenate([w_cns, new])


def combo(weights):
    """rank-weighted sum of multiple signals (weights dict name->coef)."""
    return sum(c * rankdata(S[n]) for n, c in weights.items())


print("\n--- single signals (best w over 0.4/0.6/0.8) ---", flush=True)
for k, v in S.items():
    best = max(((gmf1(reorder(v, w)) - base, w) for w in (0.4, 0.6, 0.8)))
    print(f"  {k:14s} +{best[0]:.4f} @w={best[1]}", flush=True)

print("\n--- combinations (signal already a blend; reorder weight w) ---", flush=True)
combos = {
    "max+mean": {"content_max": 1, "content_mean": 1},
    "max+t5": {"content_max": 1, "content_t5": 1},
    "max+pop": {"content_max": 1, "popularity": 1},
    "max+pop(2:1)": {"content_max": 2, "popularity": 1},
    "max+mean+t5": {"content_max": 1, "content_mean": 1, "content_t5": 1},
    "max+mean+pop": {"content_max": 1, "content_mean": 1, "popularity": 1},
}
for name, wts in combos.items():
    sig = combo(wts)
    best = max(((gmf1(reorder(sig, w)) - base, w) for w in (0.4, 0.6, 0.8)))
    print(f"  {name:16s} +{best[0]:.4f} @w={best[1]}", flush=True)

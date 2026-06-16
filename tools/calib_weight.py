"""Calibrate the node2vec blend weight on a STRONGER base ruler.

The v43 failure showed the pure ruler (base 0.9484) overestimates the optimal
weight because the real board base (d13_pool) is stronger. Here we synthesize a
stronger base = rank-avg of d13_pure_hold(3 seeds) + cns_warm(2 seeds), measure
its held-out macro-F1 (closer to the pool), and re-scan the n2v weight to find
where the optimum lands on a stronger base. Also reports the weight curve on each
base so we can see the optimum shift left as the base strengthens.
"""
from __future__ import annotations
import sys
from collections import defaultdict
import numpy as np
import torch
from scipy.stats import rankdata

sys.path.insert(0, ".")
from src.data import load_raw                                # noqa: E402
from src.splits import NegativeSampler                       # noqa: E402
from src.metrics import thresholded_metrics, threshold_for_pos_rate, ranking_metrics  # noqa: E402
from tools.eval_fusion_holdout import three_way_split        # noqa: E402

raw = load_raw(); A = raw.num_authors
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])
pairs = np.concatenate([tst_pos, tst_neg]); y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)

d13 = np.load("logs/d13_pure_hold.npz")
assert np.array_equal(d13["tst_y"].astype(int), y)
d13_seeds = d13["tst"]                       # (3, N)
cw = np.load("logs/cns_warm.npz")
cw_seeds = cw["tst"] if np.array_equal(cw["tst_y"].astype(int), y) else None


def rk(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r / (len(x) - 1)


# node2vec axis (current saved embeddings)
U = torch.nn.functional.normalize(torch.tensor(np.load("outputs/scores/n2v_paper_emb.npy")), dim=1)
a2p = defaultdict(list)
for a, p in train_pos:
    a2p[int(a)].append(int(p))
apr = torch.zeros(A, U.size(1))
for a, ps in a2p.items():
    apr[a] = U[torch.tensor(ps)].mean(0)
apr = torch.nn.functional.normalize(apr, dim=1)
mean = (apr[torch.tensor(pairs[:, 0])] * U[torch.tensor(pairs[:, 1])]).sum(1).numpy()
mx = np.zeros(len(pairs))
for j, (a, p) in enumerate(zip(pairs[:, 0], pairs[:, 1])):
    ps = a2p.get(int(a))
    if ps:
        mx[j] = float((U[torch.tensor(ps)] @ U[int(p)]).max())
axis = 0.5 * (rk(mean) + rk(mx))


def scan(base_scores, label):
    rb = rk(base_scores)
    b = thresholded_metrics(y, base_scores, threshold_for_pos_rate(base_scores, 0.4952))["macro_f1"]
    auc = ranking_metrics(y, base_scores)["roc_auc"]
    print(f"\n[{label}] base mF1={b:.4f} AUC={auc:.4f}")
    best = (b, 0.0)
    for w in (0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.20):
        bl = (1 - w) * rb + w * axis
        mf = thresholded_metrics(y, bl, threshold_for_pos_rate(bl, 0.4952))["macro_f1"]
        if mf > best[0]:
            best = (mf, w)
        print(f"   w={w:.2f}: {mf:.4f}  ({mf-b:+.4f})")
    print(f"   -> optimum w={best[1]:.2f} (+{best[0]-b:.4f})")


# base 1: pure (3-seed) -- what I wrongly tuned on
scan(d13_seeds.mean(0).astype(np.float64), "d13_pure 3-seed (base 0.948)")
# base 2: stronger -- pure 3-seed + cns_warm 2-seed, rank-averaged (proxy for the 7-seed pool)
if cw_seeds is not None:
    allseeds = [rk(d13_seeds[i]) for i in range(d13_seeds.shape[0])] + [rk(cw_seeds[i]) for i in range(cw_seeds.shape[0])]
    strong = np.mean(allseeds, axis=0)
    scan(strong, "STRONG base = d13(3)+cns_warm(2) rank-avg")

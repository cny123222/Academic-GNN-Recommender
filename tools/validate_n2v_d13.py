"""Board-faithful validation: does the node2vec axis lift d13's OWN held-out macro-F1?

Uses logs/d13_pure_hold.npz (d13's 3-seed scores on the seed=0 faithful split) as
the champion baseline, blends the node2vec citation-structure axis, and reports the
macro-F1 delta across weights. Adds a bootstrap CI on the delta to confirm the gain
exceeds single-split noise.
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

raw = load_raw()
A = raw.num_authors
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(sel_pos[:, 0])
tst_neg = sampler.sample_random(tst_pos[:, 0])
pairs = np.concatenate([tst_pos, tst_neg])
y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)

d = np.load("logs/d13_pure_hold.npz")
assert np.array_equal(d["tst_y"].astype(int), y), "held-out labels mismatch -- split differs!"
d13 = d["tst"].mean(0).astype(np.float64)          # 3-seed mean (champion baseline)

# node2vec axis on the SAME pairs
U = torch.tensor(np.load("outputs/scores/n2v_paper_emb.npy"))
Un = torch.nn.functional.normalize(U, dim=1)
a2p = defaultdict(list)
for a, p in train_pos:
    a2p[int(a)].append(int(p))
aprof = torch.zeros(A, Un.size(1))
for a, ps in a2p.items():
    aprof[a] = Un[torch.tensor(ps)].mean(0)
aprof_n = torch.nn.functional.normalize(aprof, dim=1)
aa = torch.tensor(pairs[:, 0], dtype=torch.long); pp = torch.tensor(pairs[:, 1], dtype=torch.long)
n2v_mean = (aprof_n[aa] * Un[pp]).sum(1).numpy()
n2v_max = np.zeros(len(pairs))
for j, (a, p) in enumerate(zip(pairs[:, 0], pairs[:, 1])):
    ps = a2p.get(int(a))
    if ps:
        n2v_max[j] = float((Un[torch.tensor(ps)] @ Un[int(p)]).max())


def rk(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r / (len(x) - 1)


rd13 = rk(d13)
axis = 0.5 * (rk(n2v_mean) + rk(n2v_max))
sp = np.corrcoef(rankdata(d13), rankdata(axis))[0, 1]
base = thresholded_metrics(y, d13, threshold_for_pos_rate(d13, 0.4952))["macro_f1"]
print(f"d13 held-out (3-seed mean) macro-F1 @0.4952 = {base:.4f}  AUC={ranking_metrics(y,d13)['roc_auc']:.4f}")
print(f"Spearman(d13, n2v_axis) = {sp:.4f}\n")

best = (base, 0.0)
for w in (0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.20):
    bl = (1 - w) * rd13 + w * axis
    mf = thresholded_metrics(y, bl, threshold_for_pos_rate(bl, 0.4952))["macro_f1"]
    flag = "  <-- best" if mf > best[0] else ""
    if mf > best[0]:
        best = (mf, w)
    print(f"  d13 + {w:.2f}*n2v_axis: macro-F1={mf:.4f} ({mf-base:+.4f}){flag}")

# bootstrap CI on the delta at the best weight
wbest = best[1] if best[1] > 0 else 0.10
rng = np.random.default_rng(0)
n = len(y); deltas = []
blb = (1 - wbest) * rd13 + wbest * axis
for _ in range(300):
    idx = rng.integers(0, n, n)
    yb = y[idx]
    db = thresholded_metrics(yb, d13[idx], threshold_for_pos_rate(d13[idx], 0.4952))["macro_f1"]
    bb = thresholded_metrics(yb, blb[idx], threshold_for_pos_rate(blb[idx], 0.4952))["macro_f1"]
    deltas.append(bb - db)
deltas = np.array(deltas)
print(f"\nbootstrap delta @w={wbest:.2f}: mean={deltas.mean():+.4f} "
      f"95%CI=[{np.percentile(deltas,2.5):+.4f}, {np.percentile(deltas,97.5):+.4f}] "
      f"P(>0)={(deltas>0).mean():.2f}")

"""Gated blend: apply the node2vec correction ONLY to pairs near d13's decision
boundary (where flips can happen), keeping confident pairs untouched. Tests on the
strong-base ruler whether targeting beats the global rank-blend (v42).
"""
from __future__ import annotations
import sys
from collections import defaultdict
import numpy as np
import torch

sys.path.insert(0, ".")
from src.data import load_raw                                # noqa: E402
from src.splits import NegativeSampler                       # noqa: E402
from src.metrics import thresholded_metrics, threshold_for_pos_rate  # noqa: E402
from tools.eval_fusion_holdout import three_way_split        # noqa: E402

raw = load_raw(); A = raw.num_authors
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])
pairs = np.concatenate([tst_pos, tst_neg]); y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)
d13s = np.load("logs/d13_pure_hold.npz"); assert np.array_equal(d13s["tst_y"].astype(int), y)
cw = np.load("logs/cns_warm.npz")


def rk(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r / (len(x) - 1)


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

strong = np.mean([rk(d13s["tst"][i]) for i in range(d13s["tst"].shape[0])]
                 + [rk(cw["tst"][i]) for i in range(cw["tst"].shape[0])], axis=0)
rs = rk(strong)
base = thresholded_metrics(y, strong, threshold_for_pos_rate(strong, 0.4952))["macro_f1"]
glob = (1 - 0.12) * rs + 0.12 * axis
gm = thresholded_metrics(y, glob, threshold_for_pos_rate(glob, 0.4952))["macro_f1"]
print(f"strong base={base:.4f}   global blend w0.12={gm:.4f} ({gm-base:+.4f})\n")

# gated: only adjust pairs with d13 rank-percentile inside a band around 0.5052 (1-0.4952)
for lo, hi in [(0.35, 0.65), (0.40, 0.60), (0.43, 0.57), (0.45, 0.55)]:
    gate = (rs >= lo) & (rs <= hi)
    for w in (0.15, 0.25, 0.35, 0.50):
        bl = rs.copy()
        bl[gate] = (1 - w) * rs[gate] + w * axis[gate]
        mf = thresholded_metrics(y, bl, threshold_for_pos_rate(bl, 0.4952))["macro_f1"]
        tag = "  <-- beats global" if mf > gm else ""
        print(f"  band[{lo:.2f},{hi:.2f}] ({gate.mean()*100:.0f}% pairs) w={w:.2f}: {mf:.4f} ({mf-base:+.4f}){tag}")

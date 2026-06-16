"""DECISIVE local test: for the SAME node2vec signal, does FEATURE FUSION (v47) beat
the OUTPUT rank-blend (v42) on top of the same d13 base? Both measured on the identical
held-out ruler (three_way_split seed0, random negs = board negs). If fusion > output,
v47 can beat the v42 champion; if equal, v47 ~ v42 (no net gain over current best).
"""
from __future__ import annotations
import sys
from collections import defaultdict
import numpy as np
import torch

sys.path.insert(0, ".")
from src.data import load_raw                                       # noqa: E402
from src.splits import NegativeSampler                             # noqa: E402
from src.metrics import _best_macro_f1_threshold, thresholded_metrics  # noqa: E402
from tools.eval_fusion_holdout import three_way_split              # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
raw = load_raw()
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
sel_neg = sampler.sample_random(sel_pos[:, 0])
tst_neg = sampler.sample_random(tst_pos[:, 0])
sel_pairs = np.concatenate([sel_pos, sel_neg]); sel_y = np.r_[np.ones(len(sel_pos)), np.zeros(len(sel_neg))].astype(int)
tst_pairs = np.concatenate([tst_pos, tst_neg]); tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)

d13 = np.load("logs/d13_pure_hold.npz")
assert np.array_equal(d13["tst_y"].astype(int), tst_y) and np.array_equal(d13["sel_y"].astype(int), sel_y), "pair mismatch"
cv = np.load("logs/n2vAB_n2v.npz"); mt = np.load("logs/n2vAB_meta.npz"); dp = np.load("logs/n2vAB_drop.npz")

# --- node2vec OUTPUT axis (mean+max) on held-out pairs, author profile from train_pos ---
U = torch.nn.functional.normalize(torch.tensor(np.load("outputs/scores/n2v_paper_emb.npy")), dim=1).to(dev)
D = U.size(1)
a2p = defaultdict(list)
for a, p in train_pos:
    a2p[int(a)].append(int(p))
aprof = torch.zeros(raw.num_authors, D)
for a, ps in a2p.items():
    aprof[a] = U[torch.tensor(ps, device=dev)].mean(0).cpu()
aprof = torch.nn.functional.normalize(aprof, dim=1).to(dev)


def out_axis(pairs):
    aa = torch.tensor(pairs[:, 0], dtype=torch.long, device=dev)
    pp = torch.tensor(pairs[:, 1], dtype=torch.long, device=dev)
    mean = (aprof[aa] * U[pp]).sum(1).cpu().numpy()
    mx = np.zeros(len(pairs))
    by = defaultdict(list)
    for i, a in enumerate(pairs[:, 0]):
        by[int(a)].append(i)
    for a, idx in by.items():
        ps = a2p.get(a)
        if not ps:
            continue
        idx = np.asarray(idx)
        mx[idx] = (U[torch.tensor(pairs[idx, 1], device=dev)] @ U[torch.tensor(ps, device=dev)].t()).max(1).values.cpu().numpy()
    return mean, mx


def rk(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r / (len(x) - 1)


def mean_rank(dump, key):
    return np.mean([rk(dump[key][i]) for i in range(dump[key].shape[0])], axis=0)


sm, sx = out_axis(sel_pairs); tm, tx = out_axis(tst_pairs)
oax_sel = 0.5 * (rk(sm) + rk(sx)); oax_tst = 0.5 * (rk(tm) + rk(tx))
d13_sel, d13_tst = mean_rank(d13, "sel"), mean_rank(d13, "tst")
pool_sel = np.mean([mean_rank(x, "sel") for x in (cv, mt, dp)], axis=0)
pool_tst = np.mean([mean_rank(x, "tst") for x in (cv, mt, dp)], axis=0)


def report(name, ssel, stst):
    thr = _best_macro_f1_threshold(sel_y, ssel).threshold
    return thresholded_metrics(tst_y, stst, thr)["macro_f1"]


m0 = report("d13", d13_sel, d13_tst)
print(f"d13 base                                  = {m0:.4f}")
print("--- OUTPUT blend (v42-style) ---")
for w in (0.10, 0.12, 0.16):
    m = report("", (1 - w) * d13_sel + w * oax_sel, (1 - w) * d13_tst + w * oax_tst)
    print(f"  d13 + {w:.2f}*n2v_output_axis           = {m:.4f}  ({m-m0:+.4f})")
print("--- FEATURE fusion (v47-style) ---")
for w in (0.33, 0.40, 0.50):
    m = report("", (1 - w) * d13_sel + w * pool_sel, (1 - w) * d13_tst + w * pool_tst)
    print(f"  d13 + {w:.2f}*fused_pool3              = {m:.4f}  ({m-m0:+.4f})")
print("--- STACK both on v42 base (does fusion add beyond output?) ---")
v42_sel = 0.88 * d13_sel + 0.12 * oax_sel
v42_tst = 0.88 * d13_tst + 0.12 * oax_tst
m_v42 = report("", v42_sel, v42_tst)
print(f"  v42 (d13+0.12 output)                  = {m_v42:.4f}  ({m_v42-m0:+.4f})")
for w in (0.15, 0.25, 0.35):
    m = report("", (1 - w) * v42_sel + w * pool_sel, (1 - w) * v42_tst + w * pool_tst)
    print(f"  v42 + {w:.2f}*fused_pool3              = {m:.4f}  (vs v42 {m-m_v42:+.4f})")

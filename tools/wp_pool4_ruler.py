"""Does enlarging the fused pool (add h192 member) lift the v48 stack on the ruler?
Compares pool3 (cv+meta+drop) vs pool4 (+h192) at matched wp.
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
sel_neg = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])
sel_pairs = np.concatenate([sel_pos, sel_neg]); sel_y = np.r_[np.ones(len(sel_pos)), np.zeros(len(sel_neg))].astype(int)
tst_pairs = np.concatenate([tst_pos, tst_neg]); tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)

d13 = np.load("logs/d13_pure_hold.npz")
assert np.array_equal(d13["tst_y"].astype(int), tst_y)
cv = np.load("logs/n2vAB_n2v.npz"); mt = np.load("logs/n2vAB_meta.npz")
dp = np.load("logs/n2vAB_drop.npz"); h2 = np.load("logs/n2vAB_h192.npz")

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
    aa = torch.tensor(pairs[:, 0], dtype=torch.long, device=dev); pp = torch.tensor(pairs[:, 1], dtype=torch.long, device=dev)
    mean = (aprof[aa] * U[pp]).sum(1).cpu().numpy()
    mx = np.zeros(len(pairs)); by = defaultdict(list)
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


def mr(dump, key):
    return np.mean([rk(dump[key][i]) for i in range(dump[key].shape[0])], axis=0)


sm, sx = out_axis(sel_pairs); tm, tx = out_axis(tst_pairs)
oax_s = 0.5 * (rk(sm) + rk(sx)); oax_t = 0.5 * (rk(tm) + rk(tx))
d_s, d_t = mr(d13, "sel"), mr(d13, "tst")
p3_s = np.mean([mr(x, "sel") for x in (cv, mt, dp)], axis=0)
p3_t = np.mean([mr(x, "tst") for x in (cv, mt, dp)], axis=0)
p4_s = np.mean([mr(x, "sel") for x in (cv, mt, dp, h2)], axis=0)
p4_t = np.mean([mr(x, "tst") for x in (cv, mt, dp, h2)], axis=0)
v42_s = 0.88 * d_s + 0.12 * oax_s; v42_t = 0.88 * d_t + 0.12 * oax_t


def rep(ssel, stst):
    thr = _best_macro_f1_threshold(sel_y, ssel).threshold
    return thresholded_metrics(tst_y, stst, thr)["macro_f1"]


m_v42 = rep(v42_s, v42_t)
print(f"v42 (wp=0)                       = {m_v42:.4f}")
print(f"h192 member alone                = {rep(mr(h2,'sel'), mr(h2,'tst')):.4f}")
print("-" * 64)
for wp in (0.25, 0.30, 0.40, 0.50):
    m3 = rep((1 - wp) * v42_s + wp * p3_s, (1 - wp) * v42_t + wp * p3_t)
    m4 = rep((1 - wp) * v42_s + wp * p4_s, (1 - wp) * v42_t + wp * p4_t)
    print(f"wp={wp:.2f}  pool3={m3:.4f} (v42 {m3-m_v42:+.4f}) | pool4={m4:.4f} (v42 {m4-m_v42:+.4f}) | p4-p3={m4-m3:+.4f}")

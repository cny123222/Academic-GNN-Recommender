"""Fast screen (no training): stack candidate NEW axes on the v48 base on the trusted
controlled ruler. Find any axis that is decorrelated from v48 AND additive (the only
way to beat 0.96360). Candidates: bipartite author-paper CF, coref-graph n2v.
"""
from __future__ import annotations
import sys
from collections import defaultdict
import numpy as np
import torch
from scipy.stats import rankdata

sys.path.insert(0, ".")
from src.data import load_raw                                       # noqa: E402
from src.splits import NegativeSampler                             # noqa: E402
from src.metrics import _best_macro_f1_threshold, thresholded_metrics  # noqa: E402
from tools.eval_fusion_holdout import three_way_split              # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
raw = load_raw(); A, P = raw.num_authors, raw.num_papers
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
sel_neg = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])
sel_pairs = np.concatenate([sel_pos, sel_neg]); sel_y = np.r_[np.ones(len(sel_pos)), np.zeros(len(sel_neg))].astype(int)
tst_pairs = np.concatenate([tst_pos, tst_neg]); tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)

d13 = np.load("logs/d13_pure_hold.npz"); assert np.array_equal(d13["tst_y"].astype(int), tst_y)
cv = np.load("logs/n2vAB_n2v.npz"); mt = np.load("logs/n2vAB_meta.npz"); dp = np.load("logs/n2vAB_drop.npz")


def rk(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r / (len(x) - 1)


def mr(d, k):
    return np.mean([rk(d[k][i]) for i in range(d[k].shape[0])], axis=0)


a2p = defaultdict(list)
for a, p in train_pos:
    a2p[int(a)].append(int(p))


def emb_axis(path, rows_are_papers=True, author_offset=0):
    """mean+max cosine axis from a paper embedding; author profile from train_pos refs."""
    E = torch.nn.functional.normalize(torch.tensor(np.load(path)), dim=1)
    Ep = E[:P] if rows_are_papers else E
    apr = torch.zeros(A, Ep.size(1))
    for a, ps in a2p.items():
        apr[a] = Ep[torch.tensor(ps)].mean(0)
    apr = torch.nn.functional.normalize(apr, dim=1)

    def ax(pairs):
        mean = (apr[torch.tensor(pairs[:, 0])] * Ep[torch.tensor(pairs[:, 1])]).sum(1).numpy()
        mx = np.zeros(len(pairs))
        for j, (a, p) in enumerate(zip(pairs[:, 0], pairs[:, 1])):
            ps = a2p.get(int(a))
            if ps:
                mx[j] = float((Ep[torch.tensor(ps)] @ Ep[int(p)]).max())
        return 0.5 * (rk(mean) + rk(mx))
    return ax(sel_pairs), ax(tst_pairs)


def bip_axis():
    E = torch.nn.functional.normalize(torch.tensor(np.load("outputs/scores/n2v_bipartite_emb.npy")), dim=1)

    def ax(pairs):
        ae = E[torch.tensor(pairs[:, 0] + P, dtype=torch.long)]
        pe = E[torch.tensor(pairs[:, 1], dtype=torch.long)]
        return rk((ae * pe).sum(1).numpy())
    return ax(sel_pairs), ax(tst_pairs)


# n2v citation OUTPUT axis (for v48 base)
U = torch.nn.functional.normalize(torch.tensor(np.load("outputs/scores/n2v_paper_emb.npy")), dim=1).to(dev)
aprU = torch.zeros(A, U.size(1))
for a, ps in a2p.items():
    aprU[a] = U[torch.tensor(ps, device=dev)].mean(0).cpu()
aprU = torch.nn.functional.normalize(aprU, dim=1).to(dev)


def oax(pairs):
    aa = torch.tensor(pairs[:, 0], dtype=torch.long, device=dev); pp = torch.tensor(pairs[:, 1], dtype=torch.long, device=dev)
    mean = (aprU[aa] * U[pp]).sum(1).cpu().numpy()
    mx = np.zeros(len(pairs)); by = defaultdict(list)
    for i, a in enumerate(pairs[:, 0]):
        by[int(a)].append(i)
    for a, idx in by.items():
        ps = a2p.get(a)
        if not ps:
            continue
        idx = np.asarray(idx)
        mx[idx] = (U[torch.tensor(pairs[idx, 1], device=dev)] @ U[torch.tensor(ps, device=dev)].t()).max(1).values.cpu().numpy()
    return 0.5 * (rk(mean) + rk(mx))


def rep(ssel, stst):
    thr = _best_macro_f1_threshold(sel_y, ssel).threshold
    return thresholded_metrics(tst_y, stst, thr)["macro_f1"]


d_s, d_t = mr(d13, "sel"), mr(d13, "tst")
o_s, o_t = oax(sel_pairs), oax(tst_pairs)
p_s = np.mean([mr(x, "sel") for x in (cv, mt, dp)], axis=0)
p_t = np.mean([mr(x, "tst") for x in (cv, mt, dp)], axis=0)
# v48 base (linear rank combo): 0.66*d13 + 0.09*output + 0.25*fusion
v48_s = 0.66 * d_s + 0.09 * o_s + 0.25 * p_s
v48_t = 0.66 * d_t + 0.09 * o_t + 0.25 * p_t
m_v48 = rep(v48_s, v48_t)
print(f"v48 base = {m_v48:.4f}")

cands = {}
bs, bt = bip_axis(); cands["bipartite-CF"] = (bs, bt)
cs, ct = emb_axis("outputs/scores/n2v_coref_emb.npy"); cands["coref-n2v"] = (cs, ct)

for name, (asel, atst) in cands.items():
    corr = np.corrcoef(rankdata(v48_t), rankdata(atst))[0, 1]
    print(f"\n[{name}] corr(v48, axis) = {corr:.3f}")
    for w in (0.04, 0.08, 0.12):
        m = rep((1 - w) * v48_s + w * asel, (1 - w) * v48_t + w * atst)
        print(f"  v48 + {w:.2f}*{name} = {m:.4f}  (vs v48 {m-m_v48:+.4f})")

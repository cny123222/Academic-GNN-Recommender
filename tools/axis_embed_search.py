"""On the faithful strong-base ruler, test the max-sim OUTPUT AXIS built from different
embeddings (n2v v1/v2, coref, bipartite-paper, USE content) -- and combinations.
The output axis is the only signal that transferred 1:1 to the board, so a stronger/
additional axis here is the most credible path to a real board gain.
"""
from __future__ import annotations
import sys, os
from collections import defaultdict
import numpy as np
import torch

sys.path.insert(0, ".")
from src.data import load_raw                                       # noqa: E402
from src.splits import NegativeSampler                             # noqa: E402
from src.metrics import _best_macro_f1_threshold, thresholded_metrics, ranking_metrics  # noqa: E402
from tools.eval_fusion_holdout import three_way_split              # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
raw = load_raw()
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
sel_neg = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])
sel_pairs = np.concatenate([sel_pos, sel_neg]); sel_y = np.r_[np.ones(len(sel_pos)), np.zeros(len(sel_neg))].astype(int)
tst_pairs = np.concatenate([tst_pos, tst_neg]); tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)

a2p = defaultdict(list)
for a, p in train_pos:
    a2p[int(a)].append(int(p))


def rk(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r / (len(x) - 1)


def mr(dump, key):
    return np.mean([rk(dump[key][i]) for i in range(dump[key].shape[0])], axis=0)


def axis_for_emb(emb):
    """max-sim (and mean) author-profile vs paper, for sel/tst pairs."""
    U = torch.nn.functional.normalize(torch.as_tensor(emb, dtype=torch.float32), dim=1).to(dev)
    D = U.size(1)
    aprof = torch.zeros(raw.num_authors, D)
    for a, ps in a2p.items():
        aprof[a] = U[torch.tensor(ps, device=dev)].mean(0).cpu()
    aprof = torch.nn.functional.normalize(aprof, dim=1).to(dev)

    def mx(pairs):
        out = np.zeros(len(pairs)); by = defaultdict(list)
        for i, a in enumerate(pairs[:, 0]):
            by[int(a)].append(i)
        for a, idx in by.items():
            ps = a2p.get(a)
            if not ps:
                continue
            idx = np.asarray(idx)
            out[idx] = (U[torch.tensor(pairs[idx, 1], device=dev)] @ U[torch.tensor(ps, device=dev)].t()).max(1).values.cpu().numpy()
        return out
    return rk(mx(sel_pairs)), rk(mx(tst_pairs))


# faithful strong base + fusion pool
d13 = np.load("logs/d13_pure_hold.npz"); warm = np.load("logs/cns_warm.npz")
d_s = 0.5 * (mr(d13, "sel") + mr(warm, "sel")); d_t = 0.5 * (mr(d13, "tst") + mr(warm, "tst"))
cv = np.load("logs/n2vAB_n2v.npz"); mt = np.load("logs/n2vAB_meta.npz"); dp = np.load("logs/n2vAB_drop.npz")
p_s = np.mean([mr(x, "sel") for x in (cv, mt, dp)], axis=0)
p_t = np.mean([mr(x, "tst") for x in (cv, mt, dp)], axis=0)
WP = 0.45


def rep(ssel, stst):
    thr = _best_macro_f1_threshold(sel_y, ssel).threshold
    return thresholded_metrics(tst_y, stst, thr)["macro_f1"]


def pipeline(axis_s, axis_t, ow):
    base_s = (1 - ow) * d_s + ow * axis_s; base_t = (1 - ow) * d_t + ow * axis_t
    return rep((1 - WP) * base_s + WP * p_s, (1 - WP) * base_t + WP * p_t)


m_noaxis = rep((1 - WP) * d_s + WP * p_s, (1 - WP) * d_t + WP * p_t)
print(f"strong base + fusion, NO axis = {m_noaxis:.4f}")
print("-" * 64)

embs = {
    "n2v_v1": "outputs/scores/n2v_paper_emb.npy",
    "n2v_v2": "outputs/scores/n2v_paper_emb_v2.npy",
    "coref": "outputs/scores/n2v_coref_emb.npy",
    "bip_paper": "outputs/scores/n2v_bip_paper.npy",
}
axes = {}
for name, path in embs.items():
    if not os.path.exists(path):
        print(f"{name}: missing"); continue
    emb = np.load(path)
    if emb.shape[0] != raw.num_papers:
        print(f"{name}: shape {emb.shape} != num_papers {raw.num_papers}, skip"); continue
    a_s, a_t = axis_for_emb(emb)
    axes[name] = (a_s, a_t)
    auc = ranking_metrics(tst_y, a_t)["roc_auc"]
    best = max((pipeline(a_s, a_t, ow), ow) for ow in (0.12, 0.20, 0.30))
    print(f"{name:10s} axis_auc={auc:.4f} | best pipeline={best[0]:.4f} (ow={best[1]}, vs noaxis {best[0]-m_noaxis:+.4f})")

# USE content max-sim axis
a_s, a_t = axis_for_emb(raw.paper_feature.numpy())
axes["content"] = (a_s, a_t)
auc = ranking_metrics(tst_y, a_t)["roc_auc"]
best = max((pipeline(a_s, a_t, ow), ow) for ow in (0.08, 0.12, 0.20))
print(f"{'content':10s} axis_auc={auc:.4f} | best pipeline={best[0]:.4f} (ow={best[1]}, vs noaxis {best[0]-m_noaxis:+.4f})")

# combine n2v_v1 + content axes (two decorrelated similarity views)
if "n2v_v1" in axes:
    n_s, n_t = axes["n2v_v1"]; c_s, c_t = axes["content"]
    print("-" * 64)
    print("combine n2v_v1 + content axis (ow total 0.20):")
    for cf in (0.0, 0.25, 0.5):
        comb_s = (1 - cf) * n_s + cf * c_s; comb_t = (1 - cf) * n_t + cf * c_t
        m = pipeline(comb_s, comb_t, 0.20)
        print(f"  content_frac={cf:.2f} -> {m:.4f} (vs noaxis {m-m_noaxis:+.4f})")

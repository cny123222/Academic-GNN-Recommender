"""Is the n2v output-axis benefit region-dependent (by connector count)?
If n2v helps thin-evidence (1-3 connectors) more than solved high-connector pairs,
a connector-GATED n2v weight beats the flat global weight -- extra gain, no retraining.
"""
from __future__ import annotations
import sys, os
from collections import defaultdict
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config                                              # noqa: E402
from src.data import load_raw                                       # noqa: E402
from src.splits import NegativeSampler                             # noqa: E402
from src.metrics import _best_macro_f1_threshold, thresholded_metrics, ranking_metrics  # noqa: E402
from tools.eval_cnsgnn import build_overlap, build_coauthor, build_cociteauthor  # noqa: E402
from tools.eval_fusion_holdout import three_way_split              # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
cfg = config.Config(seed=0); config.set_seed(0)
raw = load_raw()
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
sel_neg = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])
sel_pairs = np.concatenate([sel_pos, sel_neg]); sel_y = np.r_[np.ones(len(sel_pos)), np.zeros(len(sel_neg))].astype(int)
tst_pairs = np.concatenate([tst_pos, tst_neg]); tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)

# connector counts (TRAIN graph only) for tst pairs
a2p_s = defaultdict(set)
for a, p in train_pos:
    a2p_s[int(a)].add(int(p))
a2p_s = dict(a2p_s)
p2a = defaultdict(list)
for a, ps in a2p_s.items():
    for p in ps:
        p2a[p].append(a)
p2a = dict(p2a)
p2p = defaultdict(list)
for u, v in raw.citation:
    p2p[int(u)].append(int(v)); p2p[int(v)].append(int(u))
p2p = {k: np.array(sorted(set(v))) for k, v in p2p.items()}
cite_deg = np.ones(raw.num_papers)
for k, v in p2p.items():
    cite_deg[k] = len(v)
coauth = defaultdict(set)
for u, v in raw.coauthor:
    coauth[int(u)].add(int(v)); coauth[int(v)].add(int(u))
coauth = {k: np.array(sorted(v)) for k, v in coauth.items()}
author_refdeg = np.ones(raw.num_authors)
for a, ps in a2p_s.items():
    author_refdeg[a] = len(ps)
_, ov = build_overlap(tst_pairs, a2p_s, p2p, cite_deg)
_, co = build_coauthor(tst_pairs, coauth, a2p_s, author_refdeg)
_, cca, _ = build_cociteauthor(tst_pairs, a2p_s, p2a)
n_conn = (ov + co + cca).astype(int)

# n2v output axis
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


d13 = np.load("logs/d13_pure_hold.npz")
assert np.array_equal(d13["tst_y"].astype(int), tst_y)
sm, sx = out_axis(sel_pairs); tm, tx = out_axis(tst_pairs)
oax_s = 0.5 * (rk(sm) + rk(sx)); oax_t = 0.5 * (rk(tm) + rk(tx))
d_s, d_t = mr(d13, "sel"), mr(d13, "tst")

# bucket-wise AUC lift from adding n2v (flat 0.12)
print("connector buckets on tst (random-neg ruler):")
buckets = [(0, 0), (1, 1), (2, 3), (4, 7), (8, 10**9)]
for lo, hi in buckets:
    m = (n_conn >= lo) & (n_conn <= hi)
    y = tst_y[m]
    if len(y) < 50 or not (0 < y.mean() < 1):
        continue
    a_d = ranking_metrics(y, d_t[m])["roc_auc"]
    a_b = ranking_metrics(y, (0.88 * d_t + 0.12 * oax_t)[m])["roc_auc"]
    print(f"  conn[{lo},{hi}]: n={len(y)} pos={y.mean():.3f} aucD={a_d:.4f} a+n2v={a_b:.4f} lift={a_b-a_d:+.4f}")


def rep(ssel, stst):
    thr = _best_macro_f1_threshold(sel_y, ssel).threshold
    return thresholded_metrics(tst_y, stst, thr)["macro_f1"]


# flat best
base = rep(d_s, d_t)
print(f"\nd13 alone               = {base:.4f}")
for w in (0.12, 0.20, 0.30):
    print(f"flat w={w:.2f}            = {rep((1-w)*d_s+w*oax_s,(1-w)*d_t+w*oax_t):+.4f}".replace("= +", "= "))

# gated weight: per-pair weight by connector bucket (need sel buckets too)
_, ov2 = build_overlap(sel_pairs, a2p_s, p2p, cite_deg)
_, co2 = build_coauthor(sel_pairs, coauth, a2p_s, author_refdeg)
_, cca2, _ = build_cociteauthor(sel_pairs, a2p_s, p2a)
nc_s = (ov2 + co2 + cca2).astype(int)


def gated(nc, wmap):
    w = np.zeros(len(nc))
    for (lo, hi), wv in wmap.items():
        w[(nc >= lo) & (nc <= hi)] = wv
    return w


print("\n--- gated n2v weight (thin-evidence boosted) ---")
for wmap in (
    {(0, 0): 0.12, (1, 1): 0.30, (2, 3): 0.30, (4, 7): 0.15, (8, 10**9): 0.08},
    {(0, 0): 0.20, (1, 1): 0.40, (2, 3): 0.35, (4, 7): 0.15, (8, 10**9): 0.05},
    {(0, 0): 0.12, (1, 1): 0.12, (2, 3): 0.12, (4, 7): 0.12, (8, 10**9): 0.12},
):
    ws = gated(nc_s, wmap); wt = gated(n_conn, wmap)
    m = rep((1 - ws) * d_s + ws * oax_s, (1 - wt) * d_t + wt * oax_t)
    print(f"  {wmap}  -> {m:.4f} (vs d13 {m-base:+.4f})")

# --- n2v output-axis internal aggregation (mean vs max) at a fixed strong weight ---
print("\n--- oax internal mean/max mix (flat w=0.30) ---")
rm_s, rx_s = rk(sm), rk(sx); rm_t, rx_t = rk(tm), rk(tx)
W = 0.30
for am in (0.0, 0.25, 0.5, 0.75, 1.0):
    axs = am * rm_s + (1 - am) * rx_s
    axt = am * rm_t + (1 - am) * rx_t
    m = rep((1 - W) * d_s + W * axs, (1 - W) * d_t + W * axt)
    print(f"  mean_frac={am:.2f} (max_frac={1-am:.2f}) -> {m:.4f} (vs d13 {m-base:+.4f})")

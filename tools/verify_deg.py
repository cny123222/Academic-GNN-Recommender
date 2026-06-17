"""Rigorously verify the +0.0016 gain from pdeg/adeg priors before trusting it.
Checks: standalone AUC, corr with base (redundancy), clean (non-CV) train->eval gain
both directions, and the random-neg sampling artifact (are pos just more popular?)."""
from __future__ import annotations
import sys
from collections import defaultdict
import numpy as np
import torch

sys.path.insert(0, ".")
from src.data import load_raw
from src.splits import NegativeSampler
from src.metrics import _best_macro_f1_threshold, thresholded_metrics, ranking_metrics
from tools.eval_fusion_holdout import three_way_split
from tools.eval_cnsgnn import build_overlap, build_coauthor, build_cociteauthor
from sklearn.ensemble import HistGradientBoostingClassifier

dev = "cuda" if torch.cuda.is_available() else "cpu"
raw = load_raw()
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
sel_neg = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])


def mk(pos, neg):
    p = np.concatenate([pos, neg]); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int)
    return p, y


sel_pairs, sel_y = mk(sel_pos, sel_neg); tst_pairs, tst_y = mk(tst_pos, tst_neg)

a2p = defaultdict(list)
for a, p in train_pos:
    a2p[int(a)].append(int(p))
a2p_set = {a: set(ps) for a, ps in a2p.items()}
p2a = defaultdict(list)
for a, ps in a2p_set.items():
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
arefdeg = np.ones(raw.num_authors)
for a, ps in a2p_set.items():
    arefdeg[a] = len(ps)


def rk(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return (r / (len(x) - 1)).astype(np.float32)


def mr(dump, key):
    return np.mean([rk(dump[key][i]) for i in range(dump[key].shape[0])], axis=0)


def sim_axes(emb, pairs):
    U = torch.nn.functional.normalize(torch.as_tensor(emb, dtype=torch.float32), dim=1).to(dev)
    D = U.size(1)
    aprof = torch.zeros(raw.num_authors, D)
    for a, ps in a2p.items():
        aprof[a] = U[torch.tensor(ps, device=dev)].mean(0).cpu()
    aprofn = torch.nn.functional.normalize(aprof, dim=1).to(dev)
    aa = torch.tensor(pairs[:, 0], dtype=torch.long, device=dev)
    mean = (aprofn[aa] * U[torch.tensor(pairs[:, 1], device=dev)]).sum(1).cpu().numpy()
    mx = np.zeros(len(pairs)); by = defaultdict(list)
    for i, a in enumerate(pairs[:, 0]):
        by[int(a)].append(i)
    for a, idx in by.items():
        ps = a2p.get(a)
        if not ps:
            continue
        idx = np.asarray(idx)
        mx[idx] = (U[torch.tensor(pairs[idx, 1], device=dev)] @ U[torch.tensor(ps, device=dev)].t()).max(1).values.cpu().numpy()
    return rk(mean), rk(mx)


def feats(pairs):
    nmean, nmax = sim_axes(np.load("outputs/scores/n2v_paper_emb.npy"), pairs)
    cmean, cmax = sim_axes(raw.paper_feature.numpy(), pairs)
    _, ov = build_overlap(pairs, a2p_set, p2p, cite_deg)
    _, co = build_coauthor(pairs, coauth, a2p_set, arefdeg)
    _, cca, _ = build_cociteauthor(pairs, a2p_set, p2a)
    ov = ov.astype(np.float32); co = co.astype(np.float32); cca = cca.astype(np.float32)
    nc = ov + co + cca
    pdeg = cite_deg[pairs[:, 1]].astype(np.float32)
    adeg = arefdeg[pairs[:, 0]].astype(np.float32)
    return nmean, nmax, cmean, cmax, ov, co, cca, nc, pdeg, adeg


d13h = np.load("logs/d13_pure_hold.npz"); warm = np.load("logs/cns_warm.npz")
cv = np.load("logs/n2vAB_n2v.npz"); mt = np.load("logs/n2vAB_meta.npz"); dp = np.load("logs/n2vAB_drop.npz")


def base_pool(side):
    base = 0.5 * (mr(d13h, side) + mr(warm, side))
    pool = np.mean([mr(x, side) for x in (cv, mt, dp)], axis=0)
    return base.astype(np.float32), pool.astype(np.float32)


bs, ps_ = base_pool("sel"); bt, pt = base_pool("tst")
fs = feats(sel_pairs); ft = feats(tst_pairs)
nmean_s, nmax_s, cmean_s, cmax_s, ov_s, co_s, cca_s, nc_s, pdeg_s, adeg_s = fs
nmean_t, nmax_t, cmean_t, cmax_t, ov_t, co_t, cca_t, nc_t, pdeg_t, adeg_t = ft

# ---- 1. standalone signal + redundancy with base ----
print("=== standalone (held-out tst, random-neg) ===")
for nm, f in (("pdeg(paper pop)", pdeg_t), ("adeg(author refs)", adeg_t)):
    auc = ranking_metrics(tst_y, f)["roc_auc"]
    print(f"  {nm:18s} AUC={auc:.4f}  corr(base)={np.corrcoef(f, bt)[0,1]:+.3f}")
print(f"  pos pdeg median={np.median(pdeg_t[tst_y==1]):.1f}  neg pdeg median={np.median(pdeg_t[tst_y==0]):.1f}")
print(f"  (if pos >> neg, the pdeg gain is a random-neg sampling artifact, won't transfer)")

# ---- 2. clean train->eval gain (no CV), both directions ----
lin_s = rk(0.55 * (0.8 * bs + 0.2 * nmax_s) + 0.45 * ps_)
lin_t = rk(0.55 * (0.8 * bt + 0.2 * nmax_t) + 0.45 * pt)
core_s = np.column_stack([bs, ps_, nmean_s, nmax_s, cmean_s, cmax_s, ov_s, co_s, cca_s, nc_s, (nc_s == 0).astype(np.float32)])
core_t = np.column_stack([bt, pt, nmean_t, nmax_t, cmean_t, cmax_t, ov_t, co_t, cca_t, nc_t, (nc_t == 0).astype(np.float32)])
deg_s = np.column_stack([core_s, pdeg_s, adeg_s])
deg_t = np.column_stack([core_t, pdeg_t, adeg_t])


def clean(Xtr, ytr, Xev, yev, lin_tr, lin_ev):
    gb = HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=31, max_iter=300,
                                        l2_regularization=1.0, random_state=0)
    gb.fit(Xtr, ytr)
    rev = rk(gb.predict_proba(Xev)[:, 1])
    out = {}
    for bw in (0.0, 0.5, 1.0):
        bl = (1 - bw) * lin_ev + bw * rev
        thr = _best_macro_f1_threshold(yev, bl).threshold  # oracle thr (upper bound, same for all -> fair compare)
        out[bw] = thresholded_metrics(yev, bl, thr)["macro_f1"]
    return out


print("\n=== clean train->eval (oracle thr, fair compare across configs) ===")
for tag, Xs, Xt in (("core", core_s, core_t), ("core+deg", deg_s, deg_t)):
    a = clean(Xs, sel_y, Xt, tst_y, lin_s, lin_t)   # sel->tst
    b = clean(Xt, tst_y, Xs, sel_y, lin_t, lin_s)   # tst->sel
    print(f"  [{tag}] sel->tst bw0.5={a[0.5]:.4f} bw1.0={a[1.0]:.4f} | tst->sel bw0.5={b[0.5]:.4f} bw1.0={b[1.0]:.4f} | lin={a[0.0]:.4f}")

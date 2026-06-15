"""GBM meta-model: learn a NONLINEAR, regime-aware combination of all signals.

CNS is a fixed heuristic blend (linear-ish) of structural+content signals.
A gradient-boosted tree can partition the feature space -- e.g. "if common
neighbors == 0 (disconnected), rely on content + 2-hop" -- which a linear blend
or rank-average physically cannot. This directly attacks the user's concern that
averaging DILUTES signal. We engineer per-pair features (all computable from the
train graph), train LightGBM on train_pos + random negatives, and evaluate on the
faithful-ruler held-out pairs vs CNS (disc-AUC 0.963, target).
"""
from __future__ import annotations

import sys
import time
from collections import defaultdict

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
import lightgbm as lgb
from sklearn.metrics import f1_score

sys.path.insert(0, ".")
from src.data import load_raw                       # noqa: E402
from src.splits import NegativeSampler              # noqa: E402
from src.metrics import ranking_metrics, threshold_for_pos_rate  # noqa: E402
from tools.eval_fusion_holdout import three_way_split  # noqa: E402

np.random.seed(0)
raw = load_raw()
P = raw.num_papers; nA = raw.num_authors
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(sel_pos[:, 0])
tst_neg = sampler.sample_random(tst_pos[:, 0])
tst_pairs = np.concatenate([tst_pos, tst_neg])
tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)

# ---- graph operators ----
cit = np.asarray(raw.citation).astype(np.int64)
rows = np.r_[cit[:, 0], cit[:, 1]]; cols = np.r_[cit[:, 1], cit[:, 0]]
A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(P, P)); A.sum_duplicates(); A.data[:] = 1.0
pdeg = np.asarray(A.sum(1)).ravel()
w = np.zeros(P); m = pdeg > 1; w[m] = 1.0 / np.log(pdeg[m]); W = sp.diags(w)

a2p = defaultdict(list)
for a, p in train_pos:
    a2p[int(a)].append(int(p))
arow, acol = [], []
for a, ps in a2p.items():
    arow.extend([a] * len(ps)); acol.extend(ps)
Pr = sp.csr_matrix((np.ones(len(arow)), (arow, acol)), shape=(nA, P)); Pr.data[:] = 1.0
adeg = np.asarray(Pr.sum(1)).ravel()

t0 = time.time()
R1 = Pr.dot(A)                       # 1-hop common-neighbor count
R1aa = (Pr.dot(W)).dot(A)            # 1-hop Adamic-Adar
R2 = R1.dot(A)                       # 2-hop path count
R2w = (R1.dot(W)).dot(A)             # 2-hop AA
print(f"operators built ({time.time()-t0:.0f}s)", flush=True)

X = raw.paper_feature
dev = "cuda" if torch.cuda.is_available() else "cpu"
profn = torch.zeros(nA, X.size(1))
for a, ps in a2p.items():
    profn[a] = X[torch.tensor(ps)].mean(0)
profn = F.normalize(profn, dim=1)
Xn = F.normalize(X, dim=1)
Xn_dev = Xn.to(dev)
a2p_t = {a: torch.tensor(ps, device=dev) for a, ps in a2p.items()}


def maxcos(pairs):
    out = np.zeros(len(pairs), dtype=np.float32)
    byauth = defaultdict(list)
    for i, (a, p) in enumerate(pairs):
        byauth[int(a)].append((int(p), i))
    for a, items in byauth.items():
        prof_idx = a2p_t.get(a)
        if prof_idx is None:
            continue
        ps = torch.tensor([p for p, _ in items], device=dev)
        idx = [i for _, i in items]
        sim = Xn_dev[ps] @ Xn_dev[prof_idx].T
        out[idx] = sim.max(1).values.cpu().numpy()
    return out


def feats(pairs):
    a = pairs[:, 0]; p = pairs[:, 1]
    cn = np.asarray(R1[a, p]).ravel()
    aa = np.asarray(R1aa[a, p]).ravel()
    h2 = np.asarray(R2[a, p]).ravel()
    h2w = np.asarray(R2w[a, p]).ravel()
    ad = adeg[a]; pd = pdeg[p]
    pa = ad * pd
    jac = cn / np.maximum(ad + pd - cn, 1.0)
    cos = (profn[torch.tensor(a)] * Xn[torch.tensor(p)]).sum(1).numpy()
    mc = maxcos(pairs)
    return np.column_stack([cn, aa, h2, h2w, ad, pd, pa, jac, cos, mc,
                            (cn == 0).astype(float)])


FN = ["cn", "aa", "h2", "h2w", "adeg", "pdeg", "pa", "jac", "cos", "maxcos", "is_disc"]

# ---- training data: train_pos + random negatives ----
neg_a = np.repeat(train_pos[:, 0], 2)
neg_p = np.random.randint(0, P, size=len(neg_a))
tr_pairs = np.concatenate([train_pos, np.column_stack([neg_a, neg_p])])
tr_y = np.r_[np.ones(len(train_pos)), np.zeros(len(neg_a))].astype(int)
print(f"building features: train={len(tr_pairs)} test={len(tst_pairs)}", flush=True)
Xtr = feats(tr_pairs); Xte = feats(tst_pairs)
print(f"features built ({time.time()-t0:.0f}s)", flush=True)

dtr = lgb.Dataset(Xtr, tr_y, feature_name=FN)
params = dict(objective="binary", metric="auc", num_leaves=63, learning_rate=0.05,
              feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1,
              min_child_samples=100, verbose=-1)
model = lgb.train(params, dtr, num_boost_round=300)
pred = model.predict(Xte)

# connectivity partition
pnb = defaultdict(set)
for x, y in cit:
    pnb[int(x)].add(int(y)); pnb[int(y)].add(int(x))
a2pset = {a: set(ps) for a, ps in a2p.items()}


def conn(a, p):
    r = a2pset.get(a)
    if not r:
        return False
    if p in r:
        return True
    nb = pnb.get(p)
    return bool(nb) and len(r & nb) > 0


disc = np.fromiter((not conn(int(a), int(p)) for a, p in tst_pairs), dtype=bool, count=len(tst_pairs))
cns = np.load("logs/cns_warm.npz")["tst"].mean(0).astype(np.float64)

print("\n=== AUC: GBM vs CNS ===", flush=True)
for nm, s in [("GBM", pred), ("CNS", cns)]:
    fa = ranking_metrics(tst_y, s)["roc_auc"]
    da = ranking_metrics(tst_y[disc], s[disc])["roc_auc"]
    ca = ranking_metrics(tst_y[~disc], s[~disc])["roc_auc"]
    print(f"  {nm}: full={fa:.4f} conn={ca:.4f} disc={da:.4f}", flush=True)

# macro-F1 at board proportions (the real metric)
from sklearn.metrics import f1_score
DISC = 0.585; B = 0.4952; CP = 0.20; WP = (B - DISC * CP) / (1 - DISC)


def pick(mask, pr, n, sd):
    r = np.random.default_rng(sd)
    pos = np.flatnonzero(mask & (tst_y == 1)); neg = np.flatnonzero(mask & (tst_y == 0))
    npo = int(round(n * pr))
    return np.concatenate([r.choice(pos, npo, replace=len(pos) < npo),
                           r.choice(neg, n - npo, replace=len(neg) < n - npo)])


nd = int(disc.sum()); nt = int(round(nd / DISC))
keep = np.concatenate([pick(~disc, WP, nt - nd, 2), pick(disc, CP, nd, 1)])
yk = tst_y[keep]
print("\n=== macro-F1 @ board proportions ===", flush=True)
for nm, s in [("GBM", pred), ("CNS", cns)]:
    sk = s[keep]
    thr = threshold_for_pos_rate(sk, B)
    m = f1_score(yk, (sk >= thr).astype(int), average="macro")
    print(f"  {nm}: macro_f1={m:.4f}", flush=True)
# GBM + CNS blend macro-F1
from scipy.stats import rankdata
rg = rankdata(pred[keep]); rc = rankdata(cns[keep])
for ww in [0.2, 0.3, 0.5]:
    b = (1 - ww) * rc + ww * rg
    thr = threshold_for_pos_rate(b, B)
    m = f1_score(yk, (b >= thr).astype(int), average="macro")
    print(f"  CNS+{ww}*GBM: macro_f1={m:.4f}", flush=True)

print("\nfeature importance:", flush=True)
for n, imp in sorted(zip(FN, model.feature_importance()), key=lambda x: -x[1]):
    print(f"  {n}: {imp}", flush=True)

np.save("outputs/scores/gbm_meta_hold.npy", pred)
print("\nsaved outputs/scores/gbm_meta_hold.npy", flush=True)

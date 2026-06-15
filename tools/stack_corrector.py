"""Meta-corrector: can [CNS-score + engineered features] -> GBM BEAT CNS alone?

Every from-scratch model trails CNS (the trained CNS-GNN pipeline). The only way
a meta-model helps is to take CNS's score AS A FEATURE and learn a correction
from extra structural/content signals. We test this honestly with 5-fold
out-of-fold CV on the faithful-ruler held-out, comparing OOF macro-F1 (board
proportions) of the GBM-corrector vs CNS alone. If OOF shows no gain, a corrector
is dead too; if it gains, it's a board-applicable candidate (caveat: transfer).
"""
from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

sys.path.insert(0, ".")
from src.data import load_raw                       # noqa: E402
from src.splits import NegativeSampler              # noqa: E402
from src.metrics import ranking_metrics, threshold_for_pos_rate  # noqa: E402
from tools.eval_fusion_holdout import three_way_split  # noqa: E402

np.random.seed(0)
raw = load_raw(); P = raw.num_papers; nA = raw.num_authors
dev = "cuda" if torch.cuda.is_available() else "cpu"
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(sel_pos[:, 0])
tst_neg = sampler.sample_random(tst_pos[:, 0])
tst_pairs = np.concatenate([tst_pos, tst_neg])
tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)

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
R1 = Pr.dot(A); R1aa = (Pr.dot(W)).dot(A); R2 = R1.dot(A); R2w = (R1.dot(W)).dot(A)
Xf = raw.paper_feature
profn = torch.zeros(nA, Xf.size(1))
for a, ps in a2p.items():
    profn[a] = Xf[torch.tensor(ps)].mean(0)
profn = F.normalize(profn, dim=1); Xn = F.normalize(Xf, dim=1); Xn_dev = Xn.to(dev)
a2p_t = {a: torch.tensor(ps, device=dev) for a, ps in a2p.items()}


def maxcos(pairs):
    out = np.zeros(len(pairs), dtype=np.float32); byauth = defaultdict(list)
    for i, (a, p) in enumerate(pairs):
        byauth[int(a)].append((int(p), i))
    for a, items in byauth.items():
        pi = a2p_t.get(a)
        if pi is None:
            continue
        ps = torch.tensor([p for p, _ in items], device=dev); idx = [i for _, i in items]
        out[idx] = (Xn_dev[ps] @ Xn_dev[pi].T).max(1).values.cpu().numpy()
    return out


a = tst_pairs[:, 0]; p = tst_pairs[:, 1]
cns = np.load("logs/cns_warm.npz")["tst"].mean(0).astype(np.float64)
cn = np.asarray(R1[a, p]).ravel(); aa = np.asarray(R1aa[a, p]).ravel()
h2 = np.asarray(R2[a, p]).ravel(); h2w = np.asarray(R2w[a, p]).ravel()
ad = adeg[a]; pd = pdeg[p]; jac = cn / np.maximum(ad + pd - cn, 1.0)
cos = (profn[torch.tensor(a)] * Xn[torch.tensor(p)]).sum(1).numpy(); mc = maxcos(tst_pairs)
Feat = np.column_stack([cns, cn, aa, h2, h2w, ad, pd, ad * pd, jac, cos, mc, (cn == 0).astype(float)])
FN = ["cns", "cn", "aa", "h2", "h2w", "adeg", "pdeg", "pa", "jac", "cos", "maxcos", "is_disc"]
print(f"features built: {Feat.shape}", flush=True)

# connectivity (for diagnostics) + board-proportion resample for macro-F1
pnb = defaultdict(set)
for x, y in cit:
    pnb[int(x)].add(int(y)); pnb[int(y)].add(int(x))
a2pset = {k: set(v) for k, v in a2p.items()}


def conn(au, pa):
    r = a2pset.get(au)
    if not r:
        return False
    if pa in r:
        return True
    nb = pnb.get(pa)
    return bool(nb) and len(r & nb) > 0


disc = np.fromiter((not conn(int(x), int(y)) for x, y in tst_pairs), dtype=bool, count=len(tst_pairs))

# 5-fold OOF GBM
oof = np.zeros(len(tst_y))
skf = StratifiedKFold(5, shuffle=True, random_state=0)
params = dict(objective="binary", metric="auc", num_leaves=63, learning_rate=0.05,
              feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1,
              min_child_samples=100, verbose=-1)
for tr, va in skf.split(Feat, tst_y):
    d = lgb.Dataset(Feat[tr], tst_y[tr], feature_name=FN)
    mdl = lgb.train(params, d, num_boost_round=200)
    oof[va] = mdl.predict(Feat[va])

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
print("\n=== OOF macro-F1 @ board proportions ===", flush=True)
for nm, s in [("CNS alone", cns), ("GBM-corrector(OOF)", oof)]:
    sk = s[keep]; thr = threshold_for_pos_rate(sk, B)
    mf = f1_score(yk, (sk >= thr).astype(int), average="macro")
    au = ranking_metrics(tst_y, s)["roc_auc"]
    ad_ = ranking_metrics(tst_y[disc], s[disc])["roc_auc"]
    print(f"  {nm:22s} macro_f1={mf:.4f}  full_auc={au:.4f}  disc_auc={ad_:.4f}", flush=True)

mdl = lgb.train(params, lgb.Dataset(Feat, tst_y, feature_name=FN), num_boost_round=200)
print("\nfeature importance:", flush=True)
for n, imp in sorted(zip(FN, mdl.feature_importance()), key=lambda x: -x[1]):
    print(f"  {n}: {imp}", flush=True)

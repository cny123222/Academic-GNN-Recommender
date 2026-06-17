"""Does the decorrelated LightGCN (CF) member lift the faithful pipeline?
Test (a) linear fusion at various weights, (b) added as a GBDT feature.
lgcn3 held-out AUC 0.9629 (lower than CNS 0.989 but a DIFFERENT model class -> decorrelated).
"""
from __future__ import annotations
import sys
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


def oax_max(pairs):
    U = torch.nn.functional.normalize(torch.tensor(np.load("outputs/scores/n2v_paper_emb.npy")), dim=1).to(dev)
    D = U.size(1)
    aprof = torch.zeros(raw.num_authors, D)
    for a, ps in a2p.items():
        aprof[a] = U[torch.tensor(ps, device=dev)].mean(0).cpu()
    aprof = torch.nn.functional.normalize(aprof, dim=1).to(dev)
    out = np.zeros(len(pairs)); by = defaultdict(list)
    for i, a in enumerate(pairs[:, 0]):
        by[int(a)].append(i)
    for a, idx in by.items():
        ps = a2p.get(a)
        if not ps:
            continue
        idx = np.asarray(idx)
        out[idx] = (U[torch.tensor(pairs[idx, 1], device=dev)] @ U[torch.tensor(ps, device=dev)].t()).max(1).values.cpu().numpy()
    return rk(out)


d13 = np.load("logs/d13_pure_hold.npz"); warm = np.load("logs/cns_warm.npz")
cv = np.load("logs/n2vAB_n2v.npz"); mt = np.load("logs/n2vAB_meta.npz"); dp = np.load("logs/n2vAB_drop.npz")
import os as _os
_LGN = _os.environ.get("LGCN_DUMP", "lgcn3")
lg = np.load(f"logs/{_LGN}.npz")
assert np.array_equal(lg["tst_y"].astype(int), tst_y), f"{_LGN} split mismatch"
print(f"[lgcn dump = {_LGN}]")

d_s = 0.5 * (mr(d13, "sel") + mr(warm, "sel")); d_t = 0.5 * (mr(d13, "tst") + mr(warm, "tst"))
p_s = np.mean([mr(x, "sel") for x in (cv, mt, dp)], axis=0); p_t = np.mean([mr(x, "tst") for x in (cv, mt, dp)], axis=0)
ax_s, ax_t = oax_max(sel_pairs), oax_max(tst_pairs)
lg_s, lg_t = mr(lg, "sel"), mr(lg, "tst")
ow, wp = 0.20, 0.45
base_s = (1 - wp) * ((1 - ow) * d_s + ow * ax_s) + wp * p_s
base_t = (1 - wp) * ((1 - ow) * d_t + ow * ax_t) + wp * p_t


def rep(ssel, stst):
    thr = _best_macro_f1_threshold(sel_y, ssel).threshold
    return thresholded_metrics(tst_y, stst, thr)["macro_f1"]


m0 = rep(base_s, base_t)
corr = np.corrcoef(base_t, lg_t)[0, 1]
print(f"faithful pipeline (no lgcn)  = {m0:.4f}")
print(f"lgcn3 holdout AUC={ranking_metrics(tst_y, lg_t)['roc_auc']:.4f}  corr(base,lgcn)={corr:.3f}")
print("-" * 56)
for w in (0.05, 0.10, 0.15, 0.20, 0.30):
    m = rep((1 - w) * base_s + w * lg_s, (1 - w) * base_t + w * lg_t)
    print(f"  + {w:.2f}*lgcn  -> {m:.4f} (vs base {m-m0:+.4f})")

# GBDT with lgcn as an added feature, vs without
from sklearn.ensemble import HistGradientBoostingClassifier
from tools.eval_cnsgnn import build_overlap, build_coauthor, build_cociteauthor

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


def conn(pairs):
    _, ov = build_overlap(pairs, a2p_set, p2p, cite_deg)
    _, co = build_coauthor(pairs, coauth, a2p_set, arefdeg)
    _, cca, _ = build_cociteauthor(pairs, a2p_set, p2a)
    return ov.astype(np.float32), co.astype(np.float32), cca.astype(np.float32)


ovs, cos_, ccas = conn(sel_pairs); ovt, cot, ccat = conn(tst_pairs)
nc_s = ovs + cos_ + ccas; nc_t = ovt + cot + ccat
Xs0 = np.column_stack([d_s, p_s, ax_s, ovs, cos_, ccas, nc_s, (nc_s == 0)])
Xt0 = np.column_stack([d_t, p_t, ax_t, ovt, cot, ccat, nc_t, (nc_t == 0)])
Xs1 = np.column_stack([Xs0, lg_s]); Xt1 = np.column_stack([Xt0, lg_t])
for tag, Xs, Xt in (("GBDT no-lgcn", Xs0, Xt0), ("GBDT +lgcn", Xs1, Xt1)):
    gb = HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=31, max_iter=300,
                                        l2_regularization=1.0, random_state=0)
    gb.fit(Xs, sel_y)
    pt = gb.predict_proba(Xt)[:, 1]; ps = gb.predict_proba(Xs)[:, 1]
    bt = 0.5 * rk(pt) + 0.5 * rk(base_t); bs = 0.5 * rk(ps) + 0.5 * rk(base_s)
    thr = _best_macro_f1_threshold(sel_y, bs).threshold
    print(f"{tag:14s} 0.5GBDT+0.5lin = {thresholded_metrics(tst_y, bt, thr)['macro_f1']:.4f}")

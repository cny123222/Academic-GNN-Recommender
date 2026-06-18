"""Sweep GBDT blend weight (bw) on the faithful ruler to pick the best board submission.
Final score = bw*rank(GBDT) + (1-bw)*rank(linear anchor). bw=0.5 is current board best (v51).
Reports both directions (sel->tst, tst->sel) for robustness, plus a small threshold probe.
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
from tools.eval_cnsgnn import build_overlap, build_coauthor, build_cociteauthor  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier        # noqa: E402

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
a2p_s = {a: set(ps) for a, ps in a2p.items()}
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
arefdeg = np.ones(raw.num_authors)
for a, ps in a2p_s.items():
    arefdeg[a] = len(ps)


def conn_feats(pairs):
    _, ov = build_overlap(pairs, a2p_s, p2p, cite_deg)
    _, co = build_coauthor(pairs, coauth, a2p_s, arefdeg)
    _, cca, _ = build_cociteauthor(pairs, a2p_s, p2a)
    return ov.astype(np.float32), co.astype(np.float32), cca.astype(np.float32)


def rk(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r / (len(x) - 1)


def mr(dump, key):
    return np.mean([rk(dump[key][i]) for i in range(dump[key].shape[0])], axis=0)


def sim_axes(emb, pairs):
    U = torch.nn.functional.normalize(torch.as_tensor(emb, dtype=torch.float32), dim=1).to(dev)
    D = U.size(1)
    aprof = torch.zeros(raw.num_authors, D)
    for a, ps in a2p.items():
        aprof[a] = U[torch.tensor(ps, device=dev)].mean(0).cpu()
    aprofn = torch.nn.functional.normalize(aprof, dim=1).to(dev)
    aa = torch.tensor(pairs[:, 0], dtype=torch.long, device=dev); pp = torch.tensor(pairs[:, 1], dtype=torch.long, device=dev)
    mean = (aprofn[aa] * U[pp]).sum(1).cpu().numpy()
    mx = np.zeros(len(pairs)); by = defaultdict(list)
    for i, a in enumerate(pairs[:, 0]):
        by[int(a)].append(i)
    for a, idx in by.items():
        ps = a2p.get(a)
        if not ps:
            continue
        idx = np.asarray(idx)
        mx[idx] = (U[torch.tensor(pairs[idx, 1], device=dev)] @ U[torch.tensor(ps, device=dev)].t()).max(1).values.cpu().numpy()
    return mean.astype(np.float32), mx.astype(np.float32)


d13 = np.load("logs/d13_pure_hold.npz"); warm = np.load("logs/cns_warm.npz")
cv = np.load("logs/n2vAB_n2v.npz"); mt = np.load("logs/n2vAB_meta.npz"); dp = np.load("logs/n2vAB_drop.npz")
n2v = np.load("outputs/scores/n2v_paper_emb.npy")
content = raw.paper_feature.numpy()


def build_X(pairs, which):
    base = 0.5 * (mr(d13, which) + mr(warm, which))
    pool = np.mean([mr(x, which) for x in (cv, mt, dp)], axis=0)
    nmean, nmax = sim_axes(n2v, pairs)
    cmean, cmax = sim_axes(content, pairs)
    ov, co, cca = conn_feats(pairs)
    nconn = ov + co + cca
    X = np.column_stack([base, pool, rk(nmean), rk(nmax), rk(cmean), rk(cmax),
                         ov, co, cca, nconn, (nconn == 0).astype(np.float32)])
    lin = 0.55 * (0.8 * base + 0.2 * rk(nmax)) + 0.45 * pool
    return X, lin


Xs, lin_s = build_X(sel_pairs, "sel")
Xt, lin_t = build_X(tst_pairs, "tst")

thr = _best_macro_f1_threshold(sel_y, lin_s).threshold
print(f"linear anchor (ref)  sel->tst = {thresholded_metrics(tst_y, lin_t, thr)['macro_f1']:.5f}", flush=True)


def gbdt_scores(Xtr, ytr, Xev):
    gb = HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=31,
                                        max_iter=300, l2_regularization=1.0,
                                        early_stopping=False, random_state=0)
    gb.fit(Xtr, ytr)
    return gb.predict_proba(Xtr)[:, 1], gb.predict_proba(Xev)[:, 1]


def sweep(Xtr, ytr, Xev, yev, lin_tr, lin_ev, tag):
    ptr, pev = gbdt_scores(Xtr, ytr, Xev)
    print(f"\n=== {tag} ===", flush=True)
    for bw in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0):
        bs = bw * rk(ptr) + (1 - bw) * rk(lin_tr)
        bt = bw * rk(pev) + (1 - bw) * rk(lin_ev)
        t = _best_macro_f1_threshold(ytr, bs).threshold
        m = thresholded_metrics(yev, bt, t)["macro_f1"]
        print(f"  bw={bw:.1f}  blended mF1 = {m:.5f}", flush=True)


sweep(Xs, sel_y, Xt, tst_y, lin_s, lin_t, "train sel -> eval tst")
sweep(Xt, tst_y, Xs, sel_y, lin_t, lin_s, "train tst -> eval sel")

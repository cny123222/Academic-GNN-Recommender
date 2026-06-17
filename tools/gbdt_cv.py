"""Rigorous 5-fold OOF CV of the GBDT meta-stack on the faithful held-out, to nail down
the real expected gain over the linear pipeline and pick the blend weight, before the
final submission. Also tests adding graph-heuristic features (AA/CN/RA/jaccard/pref-attach).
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
from sklearn.model_selection import StratifiedKFold                # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
raw = load_raw()
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
sel_neg = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])
pairs = np.concatenate([sel_pos, sel_neg, tst_pos, tst_neg])
Y = np.r_[np.ones(len(sel_pos)), np.zeros(len(sel_neg)), np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)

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


def mr2(dump, key, idx_lo, idx_hi):
    return None  # unused


def mr(dump, key):
    return np.mean([rk(dump[key][i]) for i in range(dump[key].shape[0])], axis=0)


def sim_axes(emb):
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
    return rk(mean), rk(mx)


# base/pool features: rebuild on the combined order (sel then tst)
d13h = np.load("logs/d13_pure_hold.npz"); warm = np.load("logs/cns_warm.npz")
cv = np.load("logs/n2vAB_n2v.npz"); mt = np.load("logs/n2vAB_meta.npz"); dp = np.load("logs/n2vAB_drop.npz")
base = np.r_[0.5 * (mr(d13h, "sel") + mr(warm, "sel")), 0.5 * (mr(d13h, "tst") + mr(warm, "tst"))]
pool = np.r_[np.mean([mr(x, "sel") for x in (cv, mt, dp)], axis=0), np.mean([mr(x, "tst") for x in (cv, mt, dp)], axis=0)]
nmean, nmax = sim_axes(np.load("outputs/scores/n2v_paper_emb.npy"))
cmean, cmax = sim_axes(raw.paper_feature.numpy())
_, ov = build_overlap(pairs, a2p_set, p2p, cite_deg)
_, co = build_coauthor(pairs, coauth, a2p_set, arefdeg)
_, cca, _ = build_cociteauthor(pairs, a2p_set, p2a)
ov = ov.astype(np.float32); co = co.astype(np.float32); cca = cca.astype(np.float32)
nc = ov + co + cca

X_core = np.column_stack([base, pool, nmean, nmax, cmean, cmax, ov, co, cca, nc, (nc == 0).astype(np.float32)])
lin = rk(0.55 * (0.8 * base + 0.2 * nmax) + 0.45 * pool)


def cv_eval(X, tag):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    oof = np.zeros(len(Y))
    for tr, ev in skf.split(X, Y):
        gb = HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=31, max_iter=300,
                                            l2_regularization=1.0, random_state=0)
        gb.fit(X[tr], Y[tr])
        oof[ev] = gb.predict_proba(X[ev])[:, 1]
    # evaluate macro-F1 with OOF threshold (tuned on OOF itself = honest since OOF preds are held-out)
    rg = rk(oof)
    for bw in (0.0, 0.3, 0.5, 0.7, 1.0):
        blend = (1 - bw) * lin + bw * rg
        thr = _best_macro_f1_threshold(Y, blend).threshold
        m = thresholded_metrics(Y, blend, thr)["macro_f1"]
        print(f"  [{tag}] blend_w={bw:.1f} -> OOF macro-F1 = {m:.4f}")


thr = _best_macro_f1_threshold(Y, lin).threshold
print(f"linear pipeline OOF macro-F1 = {thresholded_metrics(Y, lin, thr)['macro_f1']:.4f}")
print("=" * 56)
cv_eval(X_core, "core")

# + graph heuristics (board-computable, decorrelated, tree can gate by connectivity)
def heur_on(pairs):
    # common-neighbor style on author's cited papers vs candidate's citation neighborhood
    aa_sc = np.zeros(len(pairs), dtype=np.float32); cn = np.zeros(len(pairs), dtype=np.float32)
    ra = np.zeros(len(pairs), dtype=np.float32)
    for i, (a, p) in enumerate(pairs):
        ps = a2p_set.get(int(a))
        if not ps:
            continue
        nb = p2p.get(int(p))
        if nb is None:
            continue
        inter = ps.intersection(nb.tolist())
        if inter:
            cn[i] = len(inter)
            aa_sc[i] = sum(1.0 / np.log(cite_deg[q] + 1.0) for q in inter)
            ra[i] = sum(1.0 / cite_deg[q] for q in inter)
    return rk(cn), rk(aa_sc), rk(ra)


# DROPPED: heur (CN/AA/RA) = IDENTICAL to ov + rank-tie leak (verify_heur.py).
# DROPPED: pdeg/adeg priors = random-neg sampling artifact (verify_deg.py): pos pdeg
#   median 13 vs neg 6 only because negs are uniform-random; won't transfer to board.
# Final lever = CORE GBDT only (above).

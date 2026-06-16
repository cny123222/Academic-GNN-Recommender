"""Unsupervised STRUCTURAL paper embeddings from the citation graph (SVD), as a
decorrelated-yet-transferable signal for the thin-connected region.

Rationale (from experiments P15): the score gap needs a model DECORRELATED from
CNS yet ACCURATE on thin-connected (conn 1-3) pairs. CNS attends over LOCAL
connector instances -> data-starved when connectors are few. A GLOBAL spectral
embedding of the 80k-node paper-citation graph gives every paper a dense vector
that encodes citation-community membership, usable even with zero local
connectors. Unsupervised (no labels) -> transfers (unlike free per-node embs).

Score(a,p) = cosine(author citation-community profile, paper p community vector).
We measure standalone region AUC and correlation vs CNS on the faithful ruler,
and whether a rank-blend with CNS lifts held-out macro-F1.
"""
from __future__ import annotations

import sys
import time
from collections import defaultdict

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.stats import rankdata
from sklearn.decomposition import TruncatedSVD

sys.path.insert(0, ".")
from src.data import load_raw                                # noqa: E402
from src.splits import NegativeSampler                       # noqa: E402
from src.metrics import ranking_metrics, best_threshold, thresholded_metrics, threshold_for_pos_rate  # noqa: E402
from tools.eval_fusion_holdout import three_way_split        # noqa: E402

DIM = int(sys.argv[sys.argv.index("--dim") + 1]) if "--dim" in sys.argv else 128
HOPS = int(sys.argv[sys.argv.index("--hops") + 1]) if "--hops" in sys.argv else 1
t0 = time.time()
raw = load_raw()
A, P = raw.num_authors, raw.num_papers
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)

# --- symmetric paper-paper citation adjacency (+ self loop) ---
cit = np.asarray(raw.citation).astype(np.int64)
r = np.concatenate([cit[:, 0], cit[:, 1], np.arange(P)])
c = np.concatenate([cit[:, 1], cit[:, 0], np.arange(P)])
v = np.ones(len(r), dtype=np.float32)
Adj = coo_matrix((v, (r, c)), shape=(P, P)).tocsr()
# symmetric-normalized adjacency  D^-1/2 A D^-1/2
deg = np.asarray(Adj.sum(1)).ravel()
dinv = 1.0 / np.sqrt(np.maximum(deg, 1.0))
from scipy.sparse import diags
An = diags(dinv) @ Adj @ diags(dinv)
# multi-hop (NetMF/GraRep-style): M = sum_{k=1..HOPS} An^k captures community structure
M = An.copy()
acc = An.copy()
for _ in range(HOPS - 1):
    acc = acc @ An
    M = M + acc
print(f"adj built ({time.time()-t0:.0f}s) nnz={Adj.nnz} hops={HOPS} M_nnz={M.nnz}", flush=True)

svd = TruncatedSVD(n_components=DIM, random_state=0, n_iter=7)
U = svd.fit_transform(M).astype(np.float32)             # (P, DIM) structural paper embeddings
U = torch.tensor(U)
Un = torch.nn.functional.normalize(U, dim=1)
print(f"svd done ({time.time()-t0:.0f}s) explained_var={svd.explained_variance_ratio_.sum():.3f}", flush=True)

# author citation-community profile from TRAIN positives (leak-safe)
a2p = defaultdict(list)
for a, p in train_pos:
    a2p[int(a)].append(int(p))
aprof = torch.zeros(A, DIM)
for a, ps in a2p.items():
    aprof[a] = Un[torch.tensor(ps)].mean(0)
aprof_n = torch.nn.functional.normalize(aprof, dim=1)

# faithful held-out
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(sel_pos[:, 0])
tst_neg = sampler.sample_random(tst_pos[:, 0])
pairs = np.concatenate([tst_pos, tst_neg])
y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)

aa = torch.tensor(pairs[:, 0], dtype=torch.long)
pp = torch.tensor(pairs[:, 1], dtype=torch.long)
struct_mean = (aprof_n[aa] * Un[pp]).sum(1).numpy()


def struct_max(pairs, bs=100000):
    out = np.zeros(len(pairs))
    for i in range(0, len(pairs), bs):
        sl = slice(i, i + bs)
        for j, (a, p) in enumerate(zip(pairs[sl, 0], pairs[sl, 1])):
            ps = a2p.get(int(a))
            if ps:
                out[i + j] = float((Un[torch.tensor(ps)] @ Un[int(p)]).max())
    return out


smax = struct_max(pairs)

# connectivity partition
a2pset = {a: set(ps) for a, ps in a2p.items()}
pnb = defaultdict(set)
for x, yy in cit:
    pnb[int(x)].add(int(yy)); pnb[int(yy)].add(int(x))


def conn(a, p):
    rr = a2pset.get(a)
    if not rr:
        return False
    if p in rr:
        return True
    nb = pnb.get(p)
    return bool(nb) and len(rr & nb) > 0


disc = np.fromiter((not conn(int(a), int(p)) for a, p in pairs), dtype=bool, count=len(pairs))
cns = np.load("logs/cns_warm.npz")["tst"].mean(0).astype(np.float64)

print(f"\n=== region AUC (dim={DIM}) ===", flush=True)
for nm, sc in [("CNS", cns), ("struct_mean", struct_mean), ("struct_max", smax)]:
    fa = ranking_metrics(y, sc)["roc_auc"]
    da = ranking_metrics(y[disc], sc[disc])["roc_auc"]
    ca = ranking_metrics(y[~disc], sc[~disc])["roc_auc"]
    print(f"  {nm:12s}: full={fa:.4f} conn={ca:.4f} disc={da:.4f}", flush=True)

print("\n=== correlation with CNS (Spearman) ===", flush=True)
for nm, sc in [("struct_mean", struct_mean), ("struct_max", smax)]:
    sp = np.corrcoef(rankdata(sc), rankdata(cns))[0, 1]
    print(f"  {nm:12s}: {sp:.4f}", flush=True)

# rank-blend with CNS -> held-out macro-F1
def rk(x):
    rr = np.empty(len(x)); rr[np.argsort(x)] = np.arange(len(x)); return rr / (len(x) - 1)


rcns = rk(cns)
base = thresholded_metrics(y, cns, threshold_for_pos_rate(cns, 0.4952))["macro_f1"]
print(f"\nCNS held-out macro-F1 @0.4952 = {base:.4f}", flush=True)
for nm, sc in [("struct_mean", struct_mean), ("struct_max", smax)]:
    rs = rk(sc)
    for w in (0.05, 0.1, 0.2, 0.3):
        bl = (1 - w) * rcns + w * rs
        mf = thresholded_metrics(y, bl, threshold_for_pos_rate(bl, 0.4952))["macro_f1"]
        print(f"  CNS + {w:.2f}*{nm}: macro-F1={mf:.4f} ({'+' if mf>=base else ''}{mf-base:+.4f})", flush=True)

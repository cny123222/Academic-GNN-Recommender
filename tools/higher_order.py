"""Higher-order structural proximity for the DISCONNECTED region.

CNS uses 1-hop common neighbors (|Pa ∩ cite_neighbors(p)|), which is ZERO for
disconnected pairs by definition. But those pairs may have length-2/3 citation
paths. We compute 2-hop and 3-hop author->paper path counts and check whether
they rank disconnected positives above negatives better than CNS (disc-AUC 0.963)
-- a STRUCTURAL signal CNS omits, on a dataset where structure >> content.
"""
from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, ".")
from src.data import load_raw                       # noqa: E402
from src.splits import NegativeSampler              # noqa: E402
from src.metrics import ranking_metrics             # noqa: E402
from tools.eval_fusion_holdout import three_way_split  # noqa: E402

raw = load_raw()
P = raw.num_papers
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(sel_pos[:, 0])
tst_neg = sampler.sample_random(tst_pos[:, 0])
tst_pairs = np.concatenate([tst_pos, tst_neg])
tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)

# citation adjacency (symmetric, binary)
cit = np.asarray(raw.citation).astype(np.int64)
rows = np.r_[cit[:, 0], cit[:, 1]]
cols = np.r_[cit[:, 1], cit[:, 0]]
A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(P, P))
A.data[:] = 1.0
A.sum_duplicates(); A.data[:] = 1.0
deg = np.asarray(A.sum(1)).ravel()
# Adamic-Adar style weight on intermediate nodes: 1/log(deg)
w = np.zeros(P); m = deg > 1; w[m] = 1.0 / np.log(deg[m])
W = sp.diags(w)

a2p = defaultdict(list)
for a, p in train_pos:
    a2p[int(a)].append(int(p))
a2pset = {a: set(ps) for a, ps in a2p.items()}
pnb = defaultdict(set)
for x, y in cit:
    pnb[int(x)].add(int(y)); pnb[int(y)].add(int(x))


def conn(a, p):
    r = a2pset.get(a)
    if not r:
        return False
    if p in r:
        return True
    nb = pnb.get(p)
    return bool(nb) and len(r & nb) > 0


disc = np.fromiter((not conn(int(a), int(p)) for a, p in tst_pairs), dtype=bool, count=len(tst_pairs))
print(f"disc_share={disc.mean():.3f} disc_pos={tst_y[disc].mean():.3f}", flush=True)

# author profile sparse matrix Pr (n_auth x P), then batched sparse matmuls.
import time
n_auth = raw.num_authors
arow, acol = [], []
for a, ps in a2p.items():
    arow.extend([a] * len(ps)); acol.extend(ps)
Pr = sp.csr_matrix((np.ones(len(arow)), (arow, acol)), shape=(n_auth, P))
Pr.data[:] = 1.0
t0 = time.time()
R1 = Pr.dot(A)                       # (n_auth x P) 1-hop reach counts
print(f"R1 nnz={R1.nnz} ({time.time()-t0:.0f}s)", flush=True)
R2 = R1.dot(A)                       # 2-hop path counts
print(f"R2 nnz={R2.nnz} ({time.time()-t0:.0f}s)", flush=True)
R2w = (R1.dot(W)).dot(A)             # 2-hop AA-weighted on intermediate
print(f"R2w nnz={R2w.nnz} ({time.time()-t0:.0f}s)", flush=True)

ta = tst_pairs[:, 0]; tpp = tst_pairs[:, 1]


def gather(M):
    return np.asarray(M[ta, tpp]).ravel()


h1 = gather(R1); h2 = gather(R2); h2w = gather(R2w); h3 = np.zeros_like(h2)

cns = np.load("logs/cns_warm.npz")["tst"].mean(0).astype(np.float64)
cns_disc = ranking_metrics(tst_y[disc], cns[disc])["roc_auc"]
print(f"\nCNS disc-AUC = {cns_disc:.4f}  (target)\n", flush=True)
for nm, s in [("h1(1hop)", h1), ("h2(2hop)", h2), ("h2w(2hop-AA)", h2w)]:
    da = ranking_metrics(tst_y[disc], s[disc])["roc_auc"]
    print(f"  {nm:14s} disc-AUC={da:.4f}  {'*** BEATS CNS ***' if da>cns_disc else ''}", flush=True)

from scipy.stats import rankdata
rc = rankdata(cns[disc]); yd = tst_y[disc]
print(f"\n--- CNS + higher-order blend on disc ---", flush=True)
for nm, s in [("h2(2hop)", h2), ("h2w(2hop-AA)", h2w)]:
    rs = rankdata(s[disc])
    for ww in [0.1, 0.2, 0.3]:
        b = (1 - ww) * rc + ww * rs
        da = ranking_metrics(yd, b)["roc_auc"]
        print(f"  CNS+{ww}*{nm}: disc-AUC={da:.4f} ({da-cns_disc:+.4f})", flush=True)

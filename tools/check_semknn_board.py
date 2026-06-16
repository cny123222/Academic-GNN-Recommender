"""Board-faithful check: is semknn already inside d13_pool? Compute the semknn axis
on the real board pairs and correlate with d13_pool board scores + the node2vec axis.
Low corr -> semknn carries signal d13 lacks (worth trying); high corr -> redundant.
"""
from __future__ import annotations
import sys, time
from collections import defaultdict
import numpy as np
import torch
from scipy.stats import rankdata

sys.path.insert(0, ".")
from src.data import load_raw                                # noqa: E402

KSEM = 20
dev = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.time()
raw = load_raw(); A, P = raw.num_authors, raw.num_papers
tref = np.asarray(raw.test_refs).astype(np.int64)
d13 = np.load("outputs/scores/auto_d13_aggressive_pool.npy").astype(np.float64)

F = torch.nn.functional.normalize(raw.paper_feature.to(dev), dim=1)
nbr = np.full((P, KSEM), -1, dtype=np.int64)
for s in range(0, P, 2048):
    e = min(s + 2048, P)
    sims = F[s:e] @ F.t()
    sims[torch.arange(e - s, device=dev), torch.arange(s, e, device=dev)] = -2.0
    nbr[s:e] = sims.topk(KSEM, dim=1).indices.cpu().numpy()
print(f"USE-kNN built ({time.time()-t0:.0f}s)", flush=True)

a2p = defaultdict(set)
for a, p in raw.train_refs:
    a2p[int(a)].add(int(p))
sem = np.zeros(len(tref))
by = defaultdict(list)
for i, a in enumerate(tref[:, 0]):
    by[int(a)].append(i)
for a, idx in by.items():
    Ra = a2p.get(a)
    if not Ra:
        continue
    for i in idx:
        p = int(tref[i, 1])
        sem[i] = sum(1 for q in nbr[p] if q >= 0 and int(q) in Ra)
print(f"semknn board axis built ({time.time()-t0:.0f}s) nonzero={np.mean(sem>0):.3f}", flush=True)
np.save("outputs/scores/semknn_board_axis.npy", sem)

# node2vec board axis (max+mean), reuse saved embeddings
U = torch.nn.functional.normalize(torch.tensor(np.load("outputs/scores/n2v_paper_emb.npy")), dim=1).to(dev)
apr = torch.zeros(A, U.size(1), device=dev)
a2pl = {a: list(s) for a, s in a2p.items()}
for a, ps in a2pl.items():
    apr[a] = U[torch.tensor(ps, device=dev)].mean(0)
apr = torch.nn.functional.normalize(apr, dim=1)
n2v_mean = (apr[torch.tensor(tref[:, 0], device=dev)] * U[torch.tensor(tref[:, 1], device=dev)]).sum(1).cpu().numpy()
print(f"corr(d13_pool, semknn)   = {np.corrcoef(rankdata(d13), rankdata(sem))[0,1]:.3f}")
print(f"corr(n2v_mean, semknn)   = {np.corrcoef(rankdata(n2v_mean), rankdata(sem))[0,1]:.3f}")
print(f"corr(d13_pool, n2v_mean) = {np.corrcoef(rankdata(d13), rankdata(n2v_mean))[0,1]:.3f}")

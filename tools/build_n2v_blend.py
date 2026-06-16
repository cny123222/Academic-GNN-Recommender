"""Build a board submission: champion d13 rank-blended with the decorrelated
node2vec citation-structure axis.

Validated on cns_warm held-out: CNS + ~0.1*node2vec(mean+max) = +0.0015..0.0017
macro-F1, signal decorrelated (Spearman ~0.89) -> flips DIFFERENT board pairs
(the P15-prescribed 'decorrelated-yet-accurate' lever).

usage: python tools/build_n2v_blend.py [--base <d13.npy>] [--w 0.10] [--name v42_d13_n2v]
"""
from __future__ import annotations

import sys
import time
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, ".")
from src.data import load_raw                                # noqa: E402
from src.metrics import threshold_for_pos_rate              # noqa: E402
from src.predict import write_submission, save_scores       # noqa: E402


def arg(flag, d):
    return type(d)(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else d


BASE = arg("--base", "outputs/scores/auto_d13_aggressive_pool.npy")
W = arg("--w", 0.10)
NAME = arg("--name", "v42_d13_n2v")
dev = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.time()
raw = load_raw()
A, P = raw.num_authors, raw.num_papers
tref = np.asarray(raw.test_refs).astype(np.int64)

U = torch.tensor(np.load("outputs/scores/n2v_paper_emb.npy"))
Un = torch.nn.functional.normalize(U, dim=1).to(dev)
D = Un.size(1)

# author profiles from FULL train refs (board-faithful: all known positives)
a2p = defaultdict(list)
for a, p in raw.train_refs:
    a2p[int(a)].append(int(p))
aprof = torch.zeros(A, D)
for a, ps in a2p.items():
    aprof[a] = Un[torch.tensor(ps, device=dev)].mean(0).cpu()
aprof_n = torch.nn.functional.normalize(aprof, dim=1).to(dev)
print(f"profiles built ({time.time()-t0:.0f}s)", flush=True)

# n2v_mean: vectorized cosine(author profile, paper)
aa = torch.tensor(tref[:, 0], dtype=torch.long, device=dev)
pp = torch.tensor(tref[:, 1], dtype=torch.long, device=dev)
n2v_mean = (aprof_n[aa] * Un[pp]).sum(1).cpu().numpy()

# n2v_max: per-author max cosine of candidate vs author's refs (GPU, grouped by author)
by = defaultdict(list)
for i, a in enumerate(tref[:, 0]):
    by[int(a)].append(i)
n2v_max = np.zeros(len(tref))
for a, idx in by.items():
    ps = a2p.get(a)
    if not ps:
        continue
    idx = np.asarray(idx)
    cand = Un[torch.tensor(tref[idx, 1], device=dev)]          # (C, D)
    refs = Un[torch.tensor(ps, device=dev)]                    # (R, D)
    sims = cand @ refs.t()                                     # (C, R)
    n2v_max[idx] = sims.max(1).values.cpu().numpy()
print(f"n2v scored ({time.time()-t0:.0f}s)", flush=True)

base = np.load(BASE).astype(np.float64)
assert len(base) == len(tref)


def rk(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r / (len(x) - 1)


rb = rk(base)
n2v_axis = 0.5 * (rk(n2v_mean) + rk(n2v_max))
blend = (1 - W) * rb + W * n2v_axis

# diagnostics vs base submission
g_base = (base >= threshold_for_pos_rate(base, 0.4952)).astype(int)
g_blend = (blend >= threshold_for_pos_rate(blend, 0.4952)).astype(int)
from scipy.stats import rankdata
sp = np.corrcoef(rankdata(base), rankdata(n2v_axis))[0, 1]
print(f"Spearman(d13, n2v_axis) = {sp:.4f}", flush=True)
print(f"blend pos rate = {g_blend.mean():.4f}  flips vs d13 = {int((g_blend!=g_base).sum())} "
      f"({(g_blend!=g_base).mean()*100:.2f}%)", flush=True)

save_scores(NAME, blend)
path = write_submission(g_blend, name=NAME)
print(f"submission -> {path}", flush=True)

"""v44 candidate: extend the confirmed v42 champion (d13 + 0.12*node2vec) with a
conservative semknn content-as-structure axis. semknn is board-decorrelated from
d13 (0.588) and node2vec (0.600) and team-confirmed positive-transfer (+0.0004
standalone). Conservative weight because the random-neg ruler inflates content axes.

usage: python tools/build_semknn_blend.py [--wn 0.12] [--ws 0.05] [--name v44_d13_n2v_semknn]
"""
from __future__ import annotations
import sys, time
from collections import defaultdict
import numpy as np
import torch
from scipy.stats import rankdata

sys.path.insert(0, ".")
from src.data import load_raw                                # noqa: E402
from src.metrics import threshold_for_pos_rate              # noqa: E402
from src.predict import write_submission, save_scores       # noqa: E402


def arg(flag, d):
    return type(d)(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else d


WN = arg("--wn", 0.12)
WS = arg("--ws", 0.05)
NAME = arg("--name", "v44_d13_n2v_semknn")
dev = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.time()
raw = load_raw()
A, P = raw.num_authors, raw.num_papers
tref = np.asarray(raw.test_refs).astype(np.int64)

# --- node2vec axis (mean+max), exactly as v42 ---
U = torch.nn.functional.normalize(torch.tensor(np.load("outputs/scores/n2v_paper_emb.npy")), dim=1).to(dev)
D = U.size(1)
a2p = defaultdict(list)
for a, p in raw.train_refs:
    a2p[int(a)].append(int(p))
aprof = torch.zeros(A, D)
for a, ps in a2p.items():
    aprof[a] = U[torch.tensor(ps, device=dev)].mean(0).cpu()
aprof = torch.nn.functional.normalize(aprof, dim=1).to(dev)
aa = torch.tensor(tref[:, 0], dtype=torch.long, device=dev)
pp = torch.tensor(tref[:, 1], dtype=torch.long, device=dev)
n2v_mean = (aprof[aa] * U[pp]).sum(1).cpu().numpy()
by = defaultdict(list)
for i, a in enumerate(tref[:, 0]):
    by[int(a)].append(i)
n2v_max = np.zeros(len(tref))
for a, idx in by.items():
    ps = a2p.get(a)
    if not ps:
        continue
    idx = np.asarray(idx)
    cand = U[torch.tensor(tref[idx, 1], device=dev)]
    refs = U[torch.tensor(ps, device=dev)]
    n2v_max[idx] = (cand @ refs.t()).max(1).values.cpu().numpy()
print(f"n2v scored ({time.time()-t0:.0f}s)", flush=True)

sem = np.load("outputs/scores/semknn_board_axis.npy").astype(np.float64)
base = np.load("outputs/scores/auto_d13_aggressive_pool.npy").astype(np.float64)


def rk(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r / (len(x) - 1)


rb = rk(base)
n2v_axis = 0.5 * (rk(n2v_mean) + rk(n2v_max))
sem_axis = rk(sem)

v42 = (1 - WN) * rb + WN * n2v_axis
v44 = (1 - WN - WS) * rb + WN * n2v_axis + WS * sem_axis

g_base = (base >= threshold_for_pos_rate(base, 0.4952)).astype(int)
g_v42 = (v42 >= threshold_for_pos_rate(v42, 0.4952)).astype(int)
g_v44 = (v44 >= threshold_for_pos_rate(v44, 0.4952)).astype(int)
print(f"flips v44 vs d13 = {int((g_v44!=g_base).sum())} ({(g_v44!=g_base).mean()*100:.2f}%)")
print(f"flips v44 vs v42 = {int((g_v44!=g_v42).sum())} ({(g_v44!=g_v42).mean()*100:.2f}%)")
print(f"v44 pos rate = {g_v44.mean():.4f}")

save_scores(NAME, v44)
path = write_submission(g_v44, name=NAME)
print(f"submission -> {path}", flush=True)

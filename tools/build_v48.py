"""v48 board candidate: STACK both n2v injections on d13 -> output cosine axis (v42's
lever) PLUS feature-fused pool3 (learned in-model use). Held-out (controlled ruler):
v42 + 0.25*fused_pool3 = +0.0012 vs v42 (+0.0040 vs d13). The two injections of the
SAME n2v signal are partially additive (cosine-rank vs learned non-linear).

v48 = (1-wp)*(0.88*rk(d13) + 0.12*output_axis) + wp*rk(pool3)

usage: python tools/build_v48.py [--wp 0.25] [--name v48_d13_out_fuse]
"""
from __future__ import annotations
import sys
from collections import defaultdict
import numpy as np
import torch
from scipy.stats import rankdata

sys.path.insert(0, ".")
from src.data import load_raw                              # noqa: E402
from src.metrics import threshold_for_pos_rate            # noqa: E402
from src.predict import write_submission, save_scores      # noqa: E402


def arg(flag, d):
    return type(d)(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else d


WP = arg("--wp", 0.25)
NAME = arg("--name", "v48_d13_out_fuse")
dev = "cuda" if torch.cuda.is_available() else "cpu"
raw = load_raw()
tref = np.asarray(raw.test_refs).astype(np.int64)
d13 = np.load("outputs/scores/auto_d13_aggressive_pool.npy").astype(np.float64)

# n2v OUTPUT axis on board (mean+max), full train_refs profiles (board-faithful, == v42)
U = torch.nn.functional.normalize(torch.tensor(np.load("outputs/scores/n2v_paper_emb.npy")), dim=1).to(dev)
D = U.size(1)
a2p = defaultdict(list)
for a, p in raw.train_refs:
    a2p[int(a)].append(int(p))
aprof = torch.zeros(raw.num_authors, D)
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
    n2v_max[idx] = (U[torch.tensor(tref[idx, 1], device=dev)] @ U[torch.tensor(ps, device=dev)].t()).max(1).values.cpu().numpy()


def rk(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r / (len(x) - 1)


oax = 0.5 * (rk(n2v_mean) + rk(n2v_max))
pool3 = np.mean([rk(np.load(f"outputs/scores/v45_n2vfeat_{m}.npy").astype(np.float64))
                 for m in ("crossview", "meta", "drop")], axis=0)
v42 = 0.88 * rk(d13) + 0.12 * oax
v48 = (1 - WP) * v42 + WP * pool3

g_d13 = (d13 >= threshold_for_pos_rate(d13, 0.4952)).astype(int)
g_v42 = (v42 >= threshold_for_pos_rate(v42, 0.4952)).astype(int)
g = (v48 >= threshold_for_pos_rate(v48, 0.4952)).astype(int)
print(f"corr(v42, pool3) = {np.corrcoef(rankdata(v42), rankdata(pool3))[0,1]:.4f}")
print(f"v48 flips vs v42 = {int((g!=g_v42).sum())} ({(g!=g_v42).mean()*100:.2f}%)  vs d13 = {int((g!=g_d13).sum())} ({(g!=g_d13).mean()*100:.2f}%)  pos={g.mean():.4f}")
save_scores(NAME, v48)
print("submission ->", write_submission(g, name=NAME))

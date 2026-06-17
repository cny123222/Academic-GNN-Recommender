"""v49 = v48 with the n2v output axis using MAX-only (drop the diluting mean component).
Ruler: MAX-only lifts the v48 stack +0.0002-0.0003 at every wp (and +0.0003 at v42),
robust (helps even with no fusion). Build a few wp around the board-confirmed 0.30.
"""
from __future__ import annotations
import sys
from collections import defaultdict
import numpy as np
import torch

sys.path.insert(0, ".")
from src.data import load_raw                              # noqa: E402
from src.metrics import threshold_for_pos_rate            # noqa: E402
from src.predict import write_submission, save_scores      # noqa: E402

WPS = [0.30, 0.40, 0.50]
dev = "cuda" if torch.cuda.is_available() else "cpu"
raw = load_raw()
tref = np.asarray(raw.test_refs).astype(np.int64)
d13 = np.load("outputs/scores/auto_d13_aggressive_pool.npy").astype(np.float64)

U = torch.nn.functional.normalize(torch.tensor(np.load("outputs/scores/n2v_paper_emb.npy")), dim=1).to(dev)
D = U.size(1)
a2p = defaultdict(list)
for a, p in raw.train_refs:
    a2p[int(a)].append(int(p))
aprof = torch.zeros(raw.num_authors, D)
for a, ps in a2p.items():
    aprof[a] = U[torch.tensor(ps, device=dev)].mean(0).cpu()
aprof = torch.nn.functional.normalize(aprof, dim=1).to(dev)
aa = torch.tensor(tref[:, 0], dtype=torch.long, device=dev); pp = torch.tensor(tref[:, 1], dtype=torch.long, device=dev)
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


oax = rk(n2v_max)                     # MAX-only
pool3 = np.mean([rk(np.load(f"outputs/scores/v45_n2vfeat_{m}.npy").astype(np.float64))
                 for m in ("crossview", "meta", "drop")], axis=0)
v42 = 0.88 * rk(d13) + 0.12 * oax
g_v42 = (v42 >= threshold_for_pos_rate(v42, 0.4952)).astype(int)
for wp in WPS:
    v49 = (1 - wp) * v42 + wp * pool3
    g = (v49 >= threshold_for_pos_rate(v49, 0.4952)).astype(int)
    name = f"v49_maxoax_wp{int(wp*100):02d}"
    save_scores(name, v49)
    path = write_submission(g, name=name)
    print(f"{name}: flips vs v42={int((g!=g_v42).sum())} ({(g!=g_v42).mean()*100:.2f}%) -> {path}")

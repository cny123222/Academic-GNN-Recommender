"""v50 = MAX-only n2v axis with re-optimized oax weight (ow) + fusion wp.
Board-confirmed: max-only ow=0.12/wp=0.40 = 0.96411. Ruler says higher ow helps, but the
weak-base ruler over-rewards n2v weight (v43 trap) -> probe MODERATE ow bumps only.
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

# (ow, wp) points to build
POINTS = [(0.16, 0.40), (0.20, 0.45), (0.25, 0.50), (0.30, 0.50)]
dev = "cuda" if torch.cuda.is_available() else "cpu"
raw = load_raw()
tref = np.asarray(raw.test_refs).astype(np.int64)
d13 = np.load("outputs/scores/auto_d13_aggressive_pool.npy").astype(np.float64)

U = torch.nn.functional.normalize(torch.tensor(np.load("outputs/scores/n2v_paper_emb.npy")), dim=1).to(dev)
D = U.size(1)
a2p = defaultdict(list)
for a, p in raw.train_refs:
    a2p[int(a)].append(int(p))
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


oax = rk(n2v_max)
rd13 = rk(d13)
pool3 = np.mean([rk(np.load(f"outputs/scores/v45_n2vfeat_{m}.npy").astype(np.float64))
                 for m in ("crossview", "meta", "drop")], axis=0)
ref = pd_ref = (0.88 * rd13 + 0.12 * oax)
g_ref = (ref >= threshold_for_pos_rate(ref, 0.4952)).astype(int)  # ~ v49 ow0.12 base (pre-fusion)
for ow, wp in POINTS:
    base = (1 - ow) * rd13 + ow * oax
    final = (1 - wp) * base + wp * pool3
    g = (final >= threshold_for_pos_rate(final, 0.4952)).astype(int)
    name = f"v50_ow{int(ow*100):02d}_wp{int(wp*100):02d}"
    save_scores(name, final)
    path = write_submission(g, name=name)
    print(f"{name}: flips vs ow12base={int((g!=g_ref).sum())} ({(g!=g_ref).mean()*100:.2f}%) -> {path}")

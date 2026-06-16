"""Per-author decision rule on d13 (champion) board scores.

The test set is per-author candidate sets (~310 papers/author). A single GLOBAL
threshold mis-calibrates per author (held-out: per-author pred fraction std 0.052,
range 0.10-0.70 when truth is 0.50). Predicting each author's top-FRAC by score
corrects this -> +0.0085 macro-F1 on the (per-author balanced) ruler.

Pure decision rule: no model change, no pooling. Transfers IF the board's
candidate sets are ~balanced per author (structure strongly suggests so).

usage: python tools/build_perauthor.py [--base <scores.npy>] [--frac 0.4952] [--name ...]
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import load_raw                               # noqa: E402
from src.metrics import threshold_for_pos_rate              # noqa: E402
from src.predict import write_submission, save_scores       # noqa: E402


def arg(flag, default=None):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


BASE = arg("--base", "outputs/scores/auto_d13_aggressive_pool.npy")
FRAC = float(arg("--frac", "0.4952"))
NAME = arg("--name", "v41_perauthor_d13")

raw = load_raw()
tref = np.asarray(raw.test_refs).astype(np.int64)
score = np.load(BASE).astype(np.float64)
assert len(score) == len(tref), f"{len(score)} vs {len(tref)}"

# global-threshold prediction (baseline, = current d13 submission)
g_thr = threshold_for_pos_rate(score, FRAC)
pred_global = (score >= g_thr).astype(np.int64)

# per-author top-FRAC
byauth = defaultdict(list)
for i, a in enumerate(tref[:, 0]):
    byauth[int(a)].append(i)
pred_pa = np.zeros(len(tref), dtype=np.int64)
for a, idx in byauth.items():
    idx = np.array(idx)
    sc = score[idx]
    k = int(round(FRAC * len(idx)))
    if k <= 0:
        continue
    order = np.argsort(-sc)
    pred_pa[idx[order[:k]]] = 1

flips = int(np.sum(pred_pa != pred_global))
print(f"base={BASE}")
print(f"global posrate={pred_global.mean():.4f}  per-author posrate={pred_pa.mean():.4f}")
print(f"flips vs global d13 = {flips} ({flips/len(tref)*100:.2f}%)")
# per-author predicted fraction spread under global threshold (diagnostic)
fr = np.array([pred_global[np.array(idx)].mean() for a, idx in byauth.items() if len(idx) >= 10])
print(f"global per-author posrate: mean={fr.mean():.3f} std={fr.std():.3f} min={fr.min():.3f} max={fr.max():.3f}")

save_scores(NAME, score)  # keep continuous for reference
path = write_submission(pred_pa, name=NAME)
print(f"submission -> {path}")

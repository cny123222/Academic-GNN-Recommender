"""T2: stack the validated COLD-region content reorder on top of ANY base score.

Use --base <scores.npy> to deploy on top of the teammate's champion d13_pool
(once we have its CONTINUOUS scores). Falls back to our v28 CNS pool otherwise.

Rule (validated by cold_global_eval / ruler_validate, +0.034 on the ruler;
direction trustworthy, magnitude is an optimistic upper bound -- see PLAN_NEXT.md):
  out = base everywhere;
  on DISCONNECTED pairs only: keep base's value slots but REORDER them by
      blend = (1-w)*rank(base) + w*rank(feat_sim_max content)
  CONNECTED pairs are byte-for-byte untouched (v36 died by rewriting them).
Content = paper-feature cosine only (safe for unseen papers; NO popularity/degree,
which is a ruler artifact that won't transfer -- see T1 note).
"""
from __future__ import annotations

import os
import sys
import time
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, ".")
from src.data import load_raw                       # noqa: E402
from src.baselines import BASELINES                 # noqa: E402
from src.metrics import threshold_for_pos_rate      # noqa: E402
from src.predict import write_submission, save_scores  # noqa: E402


def arg(flag, default):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


W = float(arg("--w", "0.6"))
BASE = arg("--base", "outputs/scores/v28_cnsgnn_tuned_pool.npy")
NAME = arg("--name", None) or f"v38_champion_cold_w{int(W*100)}"
BFRAC = 0.4952

if not os.path.exists(BASE):
    fb = "outputs/scores/v28_cnsgnn_tuned_pool.npy"
    print(f"[warn] base {BASE} missing -> fallback {fb}", flush=True)
    BASE = fb

raw = load_raw()
pairs = raw.test_refs.astype(np.int64)
base = np.load(BASE).astype(np.float64)
assert len(base) == len(pairs), f"{len(base)} vs {len(pairs)}"
print(f"base={BASE}  pairs={len(pairs)}  w={W}  name={NAME}", flush=True)

t0 = time.time()
content = np.asarray(BASELINES["feat_sim_max"]().fit(raw, raw.train_refs).score(pairs), dtype=np.float64)
print(f"content scored {time.time()-t0:.1f}s", flush=True)

# board-computable connectivity (full train graph)
t0 = time.time()
a2p = defaultdict(set)
for a, p in raw.train_refs.astype(np.int64):
    a2p[int(a)].add(int(p))
pnb = defaultdict(set)
for x, y in np.asarray(raw.citation).astype(np.int64):
    pnb[int(x)].add(int(y)); pnb[int(y)].add(int(x))


def connected(a, p):
    r = a2p.get(a)
    if not r:
        return False
    if p in r:
        return True
    nb = pnb.get(p)
    return bool(nb) and len(r & nb) > 0


disc = np.fromiter((not connected(int(a), int(p)) for a, p in pairs), dtype=bool, count=len(pairs))
print(f"connectivity {time.time()-t0:.1f}s  disc_share={disc.mean():.3f}  n_disc={int(disc.sum())}", flush=True)

# quantile-preserving reorder of disconnected region only
new_score = base.copy()
cd = base[disc]
blend = (1 - W) * rankdata(cd) + W * rankdata(content[disc])
vals = np.sort(cd)
reordered = np.empty_like(cd)
reordered[np.argsort(blend)] = vals
new_score[disc] = reordered

# self-check: connected region must be untouched
assert np.array_equal(new_score[~disc], base[~disc]), "connected region was modified!"
moved = int(np.sum(new_score[disc] != cd))
print(f"connected region untouched OK; disc pairs reordered (values moved on {moved}/{int(disc.sum())})", flush=True)

thr = threshold_for_pos_rate(new_score, BFRAC)
pred = (new_score >= thr).astype(np.int64)
rbin = (base >= threshold_for_pos_rate(base, BFRAC)).astype(np.int64)
print(f"frac_pred_pos={pred.mean():.4f} thr={thr:.4f} "
      f"flips_vs_base={int(np.sum(rbin!=pred))} ({np.mean(rbin!=pred)*100:.2f}%) "
      f"flips_all_in_disc={bool(np.all(disc[rbin!=pred]))}", flush=True)
save_scores(NAME, new_score)
path = write_submission(pred, name=NAME)
print(f"submission -> {path}", flush=True)

"""v37: content reorder of the DISCONNECTED board pairs on top of the CNS champion.

Validated lever (cold_global_eval.py): under the board's single global threshold,
reordering the disconnected region by a CNS+content blend (keeping the region's
score-value distribution, so the threshold cuts the same count) raised global
macro-F1 by +0.034 at board-realistic base rates. This deploys that exact rule:

  board_score = CNS everywhere;
  on DISCONNECTED pairs: keep CNS's value slots but REORDER them by
      blend = (1-w)*rank(CNS) + w*rank(feat_sim_max content)
  then threshold globally at pos-rate 0.4952.

CONNECTED pairs are untouched (CNS already wins there). Content uses only paper
features (works for unseen/cold papers); NO popularity/degree (anti-predictive on
cold, the v36 mistake).
"""
from __future__ import annotations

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

W = float(sys.argv[sys.argv.index("--w") + 1]) if "--w" in sys.argv else 0.6
BOARD_CNS = "outputs/scores/v28_cnsgnn_tuned_pool.npy"
BFRAC = 0.4952
NAME = f"v37_coldcontent_w{int(W*100)}"

raw = load_raw()
pairs = raw.test_refs.astype(np.int64)
cns = np.load(BOARD_CNS).astype(np.float64)
assert len(cns) == len(pairs), f"{len(cns)} vs {len(pairs)}"
print(f"board pairs={len(pairs)} CNS loaded", flush=True)

# content score (paper-feature cosine; safe for unseen papers)
t0 = time.time()
content = np.asarray(BASELINES["feat_sim_max"]().fit(raw, raw.train_refs).score(pairs), dtype=np.float64)
print(f"content (feat_sim_max) scored {time.time()-t0:.1f}s", flush=True)

# board-computable connectivity detector (full train graph)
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
print(f"connectivity {time.time()-t0:.1f}s  disc_share={disc.mean():.3f}", flush=True)

# quantile-preserving reorder of the disconnected region by CNS+content blend
new_score = cns.copy()
cd = cns[disc]
blend = (1 - W) * rankdata(cd) + W * rankdata(content[disc])
vals = np.sort(cd)
reordered = np.empty_like(cd)
reordered[np.argsort(blend)] = vals
new_score[disc] = reordered

thr = threshold_for_pos_rate(new_score, BFRAC)
pred = (new_score >= thr).astype(np.int64)
rbin = (cns >= threshold_for_pos_rate(cns, BFRAC)).astype(np.int64)
print(f"w={W} frac_pred_pos={pred.mean():.4f} thr={thr:.4f} "
      f"flips_vs_cns={int(np.sum(rbin!=pred))} ({np.mean(rbin!=pred)*100:.2f}%)", flush=True)
save_scores(NAME, new_score)
path = write_submission(pred, name=NAME)
print(f"submission -> {path}", flush=True)

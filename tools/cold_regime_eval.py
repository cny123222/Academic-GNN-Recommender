"""Regime-split evaluation on the board-faithful cold ruler.

Thesis (from cold_holdout.py): the board is two populations.
  - CONNECTED pairs  -> structural/CNS wins (auc ~0.95)
  - DISCONNECTED cold -> only CONTENT works (auc ~0.84); structural & popularity
    are useless/anti-predictive there.

So the right predictor is REGIME-SPLIT: use a structural score on connected
pairs and a content score on disconnected pairs, combined into a single score
vector under one global threshold (exactly what the board scores).

We detect the regime with a BOARD-COMPUTABLE rule (citation-path connectivity),
not the ground-truth tag, so the verdict transfers. We compare:
    structural-everywhere   (what CNS effectively does today)
  vs content-everywhere
  vs REGIME-SPLIT           (structural on connected + content on disconnected)
on the ruler's overall macro-F1.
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
from src.metrics import thresholded_metrics, ranking_metrics, _best_macro_f1_threshold  # noqa: E402

d = np.load("logs/cold_holdout.npz")
pairs, y, is_cold = d["pairs"], d["y"], d["is_cold"]
train_pos, citation = d["train_pos"], d["citation"]
raw = load_raw()
import dataclasses
raw_masked = dataclasses.replace(raw, citation=citation)

# ---- board-computable connectivity detector (on the masked graph) ----
print("building connectivity index...", flush=True)
a2p = defaultdict(set)
for a, p in train_pos:
    a2p[int(a)].add(int(p))
pnb = defaultdict(set)
for x, yy in citation:
    pnb[int(x)].add(int(yy)); pnb[int(yy)].add(int(x))

def connected(a, p):
    refs = a2p.get(a)
    if not refs:
        return False
    if p in refs:
        return True
    nb = pnb.get(p)
    if not nb:
        return False
    return len(refs & nb) > 0

t0 = time.time()
disc = np.array([not connected(int(a), int(p)) for a, p in pairs], dtype=bool)
print(f"detector: disc={disc.mean():.3f} (true is_cold={is_cold.mean():.3f})  "
      f"agree_with_tag={np.mean(disc==is_cold):.3f}  ({time.time()-t0:.0f}s)", flush=True)

# ---- score components ----
def fit_score(name):
    t = time.time()
    s = np.asarray(BASELINES[name]().fit(raw_masked, train_pos).score(pairs), dtype=np.float64)
    print(f"  scored {name} ({time.time()-t:.0f}s)", flush=True)
    return s

print("fitting scorers...", flush=True)
S = fit_score("metapath_ra")        # structural / CNS proxy
Cmax = fit_score("feat_sim_max")    # content (max cosine)
Cmean = fit_score("feature_sim")    # content (mean cosine)

def ranknorm(s, mask=None):
    out = np.zeros(len(s))
    idx = np.arange(len(s)) if mask is None else np.where(mask)[0]
    if len(idx) == 0:
        return out
    out[idx] = (rankdata(s[idx]) - 1) / max(len(idx) - 1, 1)
    return out

def report(name, score):
    thr = _best_macro_f1_threshold(y, score).threshold
    amf1 = thresholded_metrics(y, score, threshold=thr)["macro_f1"]
    aauc = ranking_metrics(y, score)["roc_auc"]
    cmf1 = thresholded_metrics(y[disc], score[disc], threshold=thr)["macro_f1"]
    wmf1 = thresholded_metrics(y[~disc], score[~disc], threshold=thr)["macro_f1"]
    print(f"  {name:34s} ALL_mF1={amf1:.4f} ALL_auc={aauc:.4f} "
          f"DISC_mF1={cmf1:.4f} CONN_mF1={wmf1:.4f}", flush=True)
    return amf1

print("\n=== single-family (rank-normed globally) ===", flush=True)
report("structural everywhere (CNS-like)", ranknorm(S))
report("content-max everywhere", ranknorm(Cmax))
report("content-mean everywhere", ranknorm(Cmean))

# best content combo for the cold region
Cblend = 0.5 * ranknorm(Cmax) + 0.5 * ranknorm(Cmean)

print("\n=== REGIME-SPLIT (structural on CONNECTED, content on DISCONNECTED) ===", flush=True)
# rank-normalize WITHIN each regime so a single global threshold separates both
for cold_name, Ccold in [("content-max", Cmax), ("content-mean", Cmean), ("content-blend", Cblend)]:
    rs = np.zeros(len(y))
    rs[~disc] = ranknorm(S, ~disc)[~disc]
    rs[disc] = (ranknorm(Ccold, disc)[disc] if cold_name != "content-blend"
                else 0.5 * ranknorm(Cmax, disc)[disc] + 0.5 * ranknorm(Cmean, disc)[disc])
    report(f"split: struct|{cold_name}", rs)

# sanity: what if cold region also used structural (the failure mode)?
rs_bad = np.zeros(len(y))
rs_bad[~disc] = ranknorm(S, ~disc)[~disc]
rs_bad[disc] = ranknorm(S, disc)[disc]
print("\n=== control ===", flush=True)
report("split: struct|struct (no content)", rs_bad)

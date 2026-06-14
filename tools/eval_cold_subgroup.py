#!/usr/bin/env python
"""Board-matched evaluation on EXISTING held-out dumps (no GPU).

Reproduces the deterministic held-out test pairs (three_way_split seed=0 + random negs,
cfg.seed=0), labels each test pair connected/disconnected using the TRAIN-ONLY graph
(exactly what the model sees), then measures each dump's ranking quality on the
DISCONNECTED subgroup -- the board-relevant cold-start regime where positives are real
citations to papers with no graph bridge. This is the subgroup our prior held-out mF1
never isolated, and where the leaderboard is decided.
"""
import os, sys, glob
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import load_raw                              # noqa: E402
from src.splits import NegativeSampler                     # noqa: E402
from src.metrics import ranking_metrics, _best_macro_f1_threshold, thresholded_metrics  # noqa: E402
from tools.eval_fusion_holdout import three_way_split      # noqa: E402

raw = load_raw()
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
tst_neg = sampler.sample_random(tst_pos[:, 0])
tst_pairs = np.concatenate([tst_pos, tst_neg])
tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)

# TRAIN-only graph (what the model sees; held-out positives excluded -> no leak)
a2p = defaultdict(set)
for a, p in train_pos:
    a2p[int(a)].add(int(p))
pnb = defaultdict(set)
for u, v in raw.citation:
    pnb[int(u)].add(int(v)); pnb[int(v)].add(int(u))

def connected(a, p):
    refs = a2p.get(int(a))
    if not refs:
        return False
    if int(p) in refs:
        return True
    nb = pnb.get(int(p))
    return bool(nb) and len(refs & nb) > 0

conn = np.array([connected(a, p) for a, p in tst_pairs])
pos = tst_y == 1
print(f"held-out test: n={len(tst_y)} pos={pos.sum()} neg={(~pos).sum()}")
print(f"  connected positives    : {np.mean(conn[pos]):.3f}")
print(f"  DISCONNECTED positives  : {np.mean(~conn[pos]):.3f}  (n={np.sum(~conn & pos)})  <- board-like cold")
print(f"  connected negatives     : {np.mean(conn[~pos]):.3f}")
dis = ~conn
print(f"  disconnected subgroup   : n={dis.sum()}  pos_rate={pos[dis].mean():.3f}")

def auc(y, s):
    try:
        return ranking_metrics(y.astype(int), s)["roc_auc"]
    except Exception:
        return float("nan")

dumps = sorted(glob.glob("logs/*.npz"))
print(f"\n{'dump':22s} {'TST_auc':>8s} {'conn_auc':>8s} {'DISC_auc':>8s} {'DISC_mF1':>8s}")
print("-" * 60)
rows = []
for d in dumps:
    try:
        z = np.load(d)
        if "tst" not in z or "tst_y" not in z:
            continue
        if len(z["tst_y"]) != len(tst_y) or not np.array_equal(z["tst_y"].astype(int), tst_y):
            continue                                        # different split -> skip
        s = z["tst"].mean(0) if z["tst"].ndim == 2 else z["tst"]
        a_all = auc(tst_y, s)
        a_conn = auc(tst_y[conn], s[conn]) if conn.sum() > 10 else float("nan")
        a_dis = auc(tst_y[dis], s[dis]) if dis.sum() > 10 else float("nan")
        # disconnected-subgroup macro-F1 at its own best threshold (oracle, just to gauge separability)
        if dis.sum() > 10:
            thr = _best_macro_f1_threshold(tst_y[dis], s[dis]).threshold
            f_dis = thresholded_metrics(tst_y[dis], s[dis], threshold=thr)["macro_f1"]
        else:
            f_dis = float("nan")
        rows.append((os.path.basename(d)[:-4], a_all, a_conn, a_dis, f_dis))
    except Exception as e:
        print(f"  skip {d}: {e}")

for name, a_all, a_conn, a_dis, f_dis in sorted(rows, key=lambda r: -(r[3] if r[3]==r[3] else -1)):
    print(f"{name:22s} {a_all:8.4f} {a_conn:8.4f} {a_dis:8.4f} {f_dis:8.4f}")

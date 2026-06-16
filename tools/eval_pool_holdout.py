"""Rigorous held-out test (same three_way_split seed0, board-faithful random negs):
does adding the n2v-FEATURE-FUSED crossview member to the d13 pool beat adding the
BASELINE crossview member? Isolates whether feature fusion helps the POOL, not just
a weak standalone config. Threshold tuned on SEL, reported on TST (honest protocol).
"""
from __future__ import annotations
import sys
import numpy as np

sys.path.insert(0, ".")
from src.metrics import _best_macro_f1_threshold, thresholded_metrics  # noqa: E402

d13 = np.load("logs/d13_pure_hold.npz")
base = np.load("logs/n2vAB_base.npz")
n2v = np.load("logs/n2vAB_n2v.npz")
sel_y, tst_y = d13["sel_y"].astype(int), d13["tst_y"].astype(int)
assert np.array_equal(base["tst_y"].astype(int), tst_y)


def rk(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r / (len(x) - 1)


def mean_rank(dump, key):
    return np.mean([rk(dump[key][i]) for i in range(dump[key].shape[0])], axis=0)


def report(name, sel_s, tst_s):
    thr = _best_macro_f1_threshold(sel_y, sel_s).threshold
    mf1 = thresholded_metrics(tst_y, tst_s, thr)["macro_f1"]
    print(f"{name:38s} TEST_mF1 = {mf1:.4f}")
    return mf1


d13_sel, d13_tst = mean_rank(d13, "sel"), mean_rank(d13, "tst")
base_sel, base_tst = mean_rank(base, "sel"), mean_rank(base, "tst")
n2v_sel, n2v_tst = mean_rank(n2v, "sel"), mean_rank(n2v, "tst")

m_d13 = report("d13 alone (pool of 3)", d13_sel, d13_tst)
report("baseline crossview alone", base_sel, base_tst)
report("n2v-fused crossview alone", n2v_sel, n2v_tst)
print("-" * 55)
for w in (0.25, 0.33, 0.40, 0.50):
    pb = report(f"d13 + {w:.2f}*baseline", (1 - w) * d13_sel + w * base_sel, (1 - w) * d13_tst + w * base_tst)
    pn = report(f"d13 + {w:.2f}*n2v-fused", (1 - w) * d13_sel + w * n2v_sel, (1 - w) * d13_tst + w * n2v_tst)
    print(f"   -> n2v vs baseline pool delta = {pn - pb:+.4f} | vs d13 alone = {pn - m_d13:+.4f}")
    print("-" * 55)

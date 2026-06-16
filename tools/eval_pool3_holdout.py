"""Held-out (same split) test: diverse n2v-fused pool (crossview+meta+dropout) added
to d13. Does a DIVERSE fused pool beat the single fused member when stacked on d13?
"""
from __future__ import annotations
import sys
import numpy as np

sys.path.insert(0, ".")
from src.metrics import _best_macro_f1_threshold, thresholded_metrics  # noqa: E402

d13 = np.load("logs/d13_pure_hold.npz")
cv = np.load("logs/n2vAB_n2v.npz")
mt = np.load("logs/n2vAB_meta.npz")
dp = np.load("logs/n2vAB_drop.npz")
sel_y, tst_y = d13["sel_y"].astype(int), d13["tst_y"].astype(int)
for d in (cv, mt, dp):
    assert np.array_equal(d["tst_y"].astype(int), tst_y)


def rk(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r / (len(x) - 1)


def mean_rank(dump, key):
    return np.mean([rk(dump[key][i]) for i in range(dump[key].shape[0])], axis=0)


def report(name, sel_s, tst_s):
    thr = _best_macro_f1_threshold(sel_y, sel_s).threshold
    mf1 = thresholded_metrics(tst_y, tst_s, thr)["macro_f1"]
    print(f"{name:42s} TEST_mF1 = {mf1:.4f}")
    return mf1


d13_sel, d13_tst = mean_rank(d13, "sel"), mean_rank(d13, "tst")
# diverse fused pool = mean of the three SSL-mode members
pool_sel = np.mean([mean_rank(x, "sel") for x in (cv, mt, dp)], axis=0)
pool_tst = np.mean([mean_rank(x, "tst") for x in (cv, mt, dp)], axis=0)
cv_sel, cv_tst = mean_rank(cv, "sel"), mean_rank(cv, "tst")

m_d13 = report("d13 alone", d13_sel, d13_tst)
report("fused pool3 (cv+meta+drop) alone", pool_sel, pool_tst)
print("-" * 60)
for w in (0.33, 0.40, 0.50, 0.60):
    ps = report(f"d13 + {w:.2f}*single(cv)", (1 - w) * d13_sel + w * cv_sel, (1 - w) * d13_tst + w * cv_tst)
    pp = report(f"d13 + {w:.2f}*pool3", (1 - w) * d13_sel + w * pool_sel, (1 - w) * d13_tst + w * pool_tst)
    print(f"   -> pool3 vs single = {pp - ps:+.4f} | pool3 vs d13 alone = {pp - m_d13:+.4f}")
    print("-" * 60)

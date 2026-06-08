"""Cross-config ensemble analysis on the honest held-out dumps.

Loads logs/<name>.npz files produced by `eval_cnsgnn.py --dump`, then reports the
SELECT-tuned (honest) test macro-F1 for several ensemble compositions, so we can tell
whether a DIVERSE (multi-config) ensemble beats a same-architecture seed ensemble before
spending a Kaggle submission. All dumps must share the same sel_y/tst_y (same split/seed).
"""
from __future__ import annotations

import argparse
import sys
import os

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import _best_macro_f1_threshold, ranking_metrics, thresholded_metrics  # noqa: E402


def macro(y, s, thr):
    return thresholded_metrics(y, s, threshold=thr)["macro_f1"]


def _rank(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x))
    return r / max(len(x) - 1, 1)


def _agg(arrs, method):
    if method == "mean":
        return np.mean(arrs, axis=0)
    if method == "rank":
        return np.mean([_rank(a) for a in arrs], axis=0)
    if method == "logit":
        z = [np.log(np.clip(a, 1e-6, 1 - 1e-6) / (1 - np.clip(a, 1e-6, 1 - 1e-6))) for a in arrs]
        return np.mean(z, axis=0)
    raise ValueError(method)


def evaluate(label, sel_list, tst_list, sel_y, tst_y):
    best = (-1.0, None)
    for method in ("mean", "rank", "logit"):
        se = _agg(sel_list, method); te = _agg(tst_list, method)
        thr = _best_macro_f1_threshold(sel_y, se).threshold
        mf1 = macro(tst_y, te, thr)
        if mf1 > best[0]:
            best = (mf1, method)
    em = _agg(tst_list, "mean")
    auc = ranking_metrics(tst_y, em)["roc_auc"]
    sharp = np.mean((em > 0.4) & (em < 0.6))
    print(f"{label:34s} n={len(sel_list):2d}  best_mF1={best[0]:.4f} ({best[1]:5s})  "
          f"auc={auc:.4f}  sharp={sharp:.3f}", flush=True)
    return best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", required=True, help="dump names under logs/ (no .npz)")
    args = ap.parse_args()

    dumps = {}
    sel_y = tst_y = None
    for nm in args.names:
        d = np.load(f"logs/{nm}.npz")
        dumps[nm] = (list(d["sel"]), list(d["tst"]))
        if sel_y is None:
            sel_y, tst_y = d["sel_y"], d["tst_y"]
        else:
            assert np.array_equal(sel_y, d["sel_y"]), f"{nm} sel_y mismatch"
    print(f"loaded {len(dumps)} configs: " + ", ".join(f"{k}({len(v[0])})" for k, v in dumps.items()))
    print("-" * 78)

    # each config alone (its own seed ensemble)
    for nm, (sl, tl) in dumps.items():
        evaluate(f"[{nm}] alone", sl, tl, sel_y, tst_y)
    print("-" * 78)

    # all configs pooled (every seed of every config)
    allsel = sum((v[0] for v in dumps.values()), [])
    alltst = sum((v[1] for v in dumps.values()), [])
    evaluate("ALL configs pooled", allsel, alltst, sel_y, tst_y)

    # incremental: base first, then add each other config's seeds
    order = args.names
    cur_s, cur_t = list(dumps[order[0]][0]), list(dumps[order[0]][1])
    for nm in order[1:]:
        cur_s += dumps[nm][0]; cur_t += dumps[nm][1]
        evaluate(f"+ {nm}", cur_s, cur_t, sel_y, tst_y)


if __name__ == "__main__":
    main()

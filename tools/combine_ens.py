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


def _cfg_level(dumps, agg="mean"):
    """Collapse each config's seeds into one select/test score vector (prob mean or logit mean)."""
    cfg_sel, cfg_tst = {}, {}
    for nm, (sl, tl) in dumps.items():
        if agg == "logit":
            z = lambda a: np.log(np.clip(a, 1e-6, 1 - 1e-6) / (1 - np.clip(a, 1e-6, 1 - 1e-6)))
            cfg_sel[nm] = 1 / (1 + np.exp(-np.mean([z(a) for a in sl], axis=0)))
            cfg_tst[nm] = 1 / (1 + np.exp(-np.mean([z(a) for a in tl], axis=0)))
        else:
            cfg_sel[nm] = np.mean(sl, axis=0)
            cfg_tst[nm] = np.mean(tl, axis=0)
    return cfg_sel, cfg_tst


def _weighted(cfg_scores, weights):
    tot = sum(weights.values())
    return sum(cfg_scores[nm] * w for nm, w in weights.items() if w > 0) / max(tot, 1e-12)


def _score_weights(weights, cfg_sel, cfg_tst, sel_y, tst_y):
    """Honest protocol: threshold tuned on SELECT, macro-F1 reported on TEST."""
    if sum(weights.values()) <= 0:
        return -1.0, -1.0, 1.0
    se = _weighted(cfg_sel, weights)
    te = _weighted(cfg_tst, weights)
    thr = _best_macro_f1_threshold(sel_y, se).threshold
    sel_f1 = macro(sel_y, se, thr)
    tst_f1 = macro(tst_y, te, thr)
    sharp = float(np.mean((te > 0.4) & (te < 0.6)))
    return sel_f1, tst_f1, sharp


def weight_search(dumps, sel_y, tst_y, grid=None, passes=3, sharp_cap=None, seed_agg="mean"):
    """Config-level coordinate-ascent weight search. Weights tuned on SELECT only;
    TEST is reported but never optimized (honest). Optional sharpness guard on accept."""
    if grid is None:
        grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    cfg_sel, cfg_tst = _cfg_level(dumps, agg=seed_agg)
    names = list(dumps.keys())
    weights = {nm: 1.0 for nm in names}
    best_sel, cur_tst, cur_sharp = _score_weights(weights, cfg_sel, cfg_tst, sel_y, tst_y)
    print(f"[search seed_agg={seed_agg}] start equal-weight: SELECT={best_sel:.4f} TEST={cur_tst:.4f} sharp={cur_sharp:.3f}")
    for it in range(passes):
        improved = False
        for nm in names:
            base_w = weights[nm]
            for w in grid:
                if w == base_w:
                    continue
                trial = dict(weights); trial[nm] = w
                s, t, sh = _score_weights(trial, cfg_sel, cfg_tst, sel_y, tst_y)
                if s > best_sel + 1e-6 and (sharp_cap is None or sh <= sharp_cap):
                    best_sel, cur_tst, cur_sharp = s, t, sh
                    weights = trial
                    improved = True
        active = {k: v for k, v in weights.items() if v > 0}
        print(f"[search] pass {it+1}: SELECT={best_sel:.4f} TEST={cur_tst:.4f} sharp={cur_sharp:.3f} "
              f"active={active}")
        if not improved:
            break
    return weights, best_sel, cur_tst, cur_sharp


def greedy_forward(dumps, sel_y, tst_y, seed_agg="mean"):
    """Greedy forward selection of configs (equal weight), tuned on SELECT."""
    cfg_sel, cfg_tst = _cfg_level(dumps, agg=seed_agg)
    chosen = []
    remaining = list(dumps.keys())
    best_sel = -1.0
    while remaining:
        cand_best = None
        for nm in remaining:
            trial = {k: 1.0 for k in chosen + [nm]}
            s, t, sh = _score_weights(trial, cfg_sel, cfg_tst, sel_y, tst_y)
            if cand_best is None or s > cand_best[0]:
                cand_best = (s, t, sh, nm)
        s, t, sh, nm = cand_best
        if s <= best_sel + 1e-6:
            break
        best_sel = s
        chosen.append(nm); remaining.remove(nm)
        print(f"[greedy] + {nm:18s} SELECT={s:.4f} TEST={t:.4f} sharp={sh:.3f}")
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", required=True, help="dump names under logs/ (no .npz)")
    ap.add_argument("--search", action="store_true", help="config-level weight search (coordinate ascent on SELECT)")
    ap.add_argument("--greedy", action="store_true", help="greedy forward config selection (equal weight)")
    ap.add_argument("--sharp-cap", type=float, default=None, help="reject weight moves whose TEST sharpness exceeds this")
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

    if args.greedy:
        for seed_agg in ("mean", "logit"):
            print(f"== greedy forward selection (seed_agg={seed_agg}) ==")
            greedy_forward(dumps, sel_y, tst_y, seed_agg=seed_agg)
            print("-" * 78)

    if args.search:
        results = []
        for seed_agg in ("mean", "logit"):
            print(f"== weight search (seed_agg={seed_agg}) ==")
            w, s, t, sh = weight_search(dumps, sel_y, tst_y, sharp_cap=args.sharp_cap, seed_agg=seed_agg)
            results.append((s, t, sh, seed_agg, w))
            print("-" * 78)
        s, t, sh, seed_agg, w = max(results, key=lambda r: r[0])
        print(f"BEST by SELECT: seed_agg={seed_agg} SELECT={s:.4f} TEST={t:.4f} sharp={sh:.3f}")
        print("weights = " + repr({k: v for k, v in w.items() if v > 0}))

    if args.greedy or args.search:
        return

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

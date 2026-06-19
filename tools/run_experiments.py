"""Unified experiment entry point for the report's main experiments.

This script reproduces the held-out (train / select / test, per-author disjoint)
evaluation used by the winning pipeline and exposes every *signal pathway* as an
independent on/off switch. It is meant to make the experiments listed in
``paper_report/REPORT_TODO.md`` cheap to run: instead of retraining models, it
reuses the already-dumped held-out scores and recomputes the cheap
structural/similarity signals, then re-fuses whatever subset of pathways you ask
for and reports held-out Macro-F1.

Signal pathways (toggle with --enable / --disable, see --list-signals):
  base           pair-centric CNS-GNN base ensemble (d13_pure + cns_warm)
  pool           self-supervised fusion pool (crossview + meta + drop)
  n2v_mean       node2vec author-profile mean cosine axis
  n2v_max        node2vec author-profile MAX cosine axis (the headline axis)
  content_mean   USE content mean cosine axis
  content_max    USE content MAX cosine axis
  overlap        citation-overlap connector count
  coauthor       coauthor connector count
  cociteauthor   co-citing-author connector count
  nc             total connector count (overlap+coauthor+cociteauthor)
  is_cold        zero-connectivity indicator (nc == 0)

Fusion modes:
  linear   weighted rank blend over {base, n2v_max, pool} (the linear anchor)
  gbdt     HistGradientBoosting meta-stacker over ALL enabled columns
  blend    (1-bw)*linear + bw*gbdt  (the deployed v51-style stack)

Experiments (--exp):
  custom      score the current signal selection (default)
  e1          ablation: full / leave-one-out / cumulative add
  e2          connector-regime breakdown (overlap/coauthor/cociteauthor/nc/cold)
  e3          cold/warm breakdown by author reference degree and connectivity
  e4          self-supervised member contribution (drop / crossview / meta)
  e6          GBDT permutation feature importance
  e8          threshold-sensitivity sweep around the operating point
  all         run e1,e2,e3,e4,e6,e8

Examples:
  python tools/run_experiments.py --list-signals
  python tools/run_experiments.py --exp e1
  python tools/run_experiments.py --exp custom --disable pool n2v_max --fusion linear
  python tools/run_experiments.py --exp all --out outputs/experiments/run.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import load_raw  # noqa: E402
from src.splits import NegativeSampler  # noqa: E402
from src.metrics import (  # noqa: E402
    _best_macro_f1_threshold,
    thresholded_metrics,
    ranking_metrics,
)
from tools.eval_fusion_holdout import three_way_split  # noqa: E402
from tools.eval_cnsgnn import build_overlap, build_coauthor, build_cociteauthor  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"

# canonical pathway order; the GBDT sees exactly the enabled subset in this order
SIGNAL_ORDER = [
    "base", "pool", "n2v_mean", "n2v_max", "content_mean", "content_max",
    "overlap", "coauthor", "cociteauthor", "nc", "is_cold",
]
SIGNAL_DESC = {
    "base": "pair-centric CNS-GNN base ensemble",
    "pool": "self-supervised fusion pool (drop+crossview+meta)",
    "n2v_mean": "node2vec mean cosine axis",
    "n2v_max": "node2vec MAX cosine axis",
    "content_mean": "USE content mean cosine axis",
    "content_max": "USE content MAX cosine axis",
    "overlap": "citation-overlap connector count",
    "coauthor": "coauthor connector count",
    "cociteauthor": "co-citing-author connector count",
    "nc": "total connector count",
    "is_cold": "zero-connectivity indicator",
}
# linear anchor weights (0.55*0.8, 0.55*0.2, 0.45); renormalized over enabled subset
LINEAR_W = {"base": 0.44, "n2v_max": 0.11, "pool": 0.45}
# GBDT meta-stacker hyperparameters (overridable from the CLI for sensitivity sweeps)
GBDT_PARAMS = {"learning_rate": 0.05, "max_leaf_nodes": 31, "max_iter": 300,
               "l2_regularization": 1.0}


# ----------------------------- helpers -----------------------------
def rk(x):
    x = np.asarray(x, dtype=np.float64)
    r = np.empty(len(x))
    r[np.argsort(x)] = np.arange(len(x))
    return (r / max(len(x) - 1, 1)).astype(np.float32)


def mr(dump, key):
    """mean rank over the seed dimension of a held-out dump."""
    return np.mean([rk(dump[key][i]) for i in range(dump[key].shape[0])], axis=0)


def graph_dicts(pairs):
    a2p = defaultdict(list)
    for a, p in pairs:
        a2p[int(a)].append(int(p))
    a2p_set = {a: set(ps) for a, ps in a2p.items()}
    p2a = defaultdict(list)
    for a, ps in a2p_set.items():
        for p in ps:
            p2a[p].append(a)
    return a2p, a2p_set, dict(p2a)


def sim_axes(emb, pairs, a2p, raw):
    U = torch.nn.functional.normalize(torch.as_tensor(emb, dtype=torch.float32), dim=1).to(DEV)
    D = U.size(1)
    aprof = torch.zeros(raw.num_authors, D)
    for a, ps in a2p.items():
        aprof[a] = U[torch.tensor(ps, device=DEV)].mean(0).cpu()
    aprofn = torch.nn.functional.normalize(aprof, dim=1).to(DEV)
    aa = torch.tensor(pairs[:, 0], dtype=torch.long, device=DEV)
    pp = torch.tensor(pairs[:, 1], dtype=torch.long, device=DEV)
    mean = (aprofn[aa] * U[pp]).sum(1).cpu().numpy()
    mx = np.zeros(len(pairs))
    by = defaultdict(list)
    for i, a in enumerate(pairs[:, 0]):
        by[int(a)].append(i)
    for a, idx in by.items():
        ps = a2p.get(a)
        if not ps:
            continue
        idx = np.asarray(idx)
        mx[idx] = (U[torch.tensor(pairs[idx, 1], device=DEV)]
                   @ U[torch.tensor(ps, device=DEV)].t()).max(1).values.cpu().numpy()
    return mean.astype(np.float32), mx.astype(np.float32)


def connectors(pairs, a2p_set, p2a, raw, p2p, cite_deg, coauth):
    arefdeg = np.ones(raw.num_authors)
    for a, ps in a2p_set.items():
        arefdeg[a] = len(ps)
    _, ov = build_overlap(pairs, a2p_set, p2p, cite_deg)
    _, co = build_coauthor(pairs, coauth, a2p_set, arefdeg)
    _, cca, _ = build_cociteauthor(pairs, a2p_set, p2a)
    return ov.astype(np.float32), co.astype(np.float32), cca.astype(np.float32)


def build_columns(pairs, base, pool, a2p, a2p_set, p2a, ctx):
    """Return a dict of all named signal columns for one set of pairs."""
    raw = ctx["raw"]
    nmean, nmax = sim_axes(ctx["n2v"], pairs, a2p, raw)
    cmean, cmax = sim_axes(ctx["content"], pairs, a2p, raw)
    ov, co, cca = connectors(pairs, a2p_set, p2a, raw, ctx["p2p"], ctx["cite_deg"], ctx["coauth"])
    nc = ov + co + cca
    return {
        "base": np.asarray(base, dtype=np.float32),
        "pool": np.asarray(pool, dtype=np.float32),
        "n2v_mean": rk(nmean),
        "n2v_max": rk(nmax),
        "content_mean": rk(cmean),
        "content_max": rk(cmax),
        "overlap": ov,
        "coauthor": co,
        "cociteauthor": cca,
        "nc": nc,
        "is_cold": (nc == 0).astype(np.float32),
    }


# ----------------------------- fusion + scoring -----------------------------
def gbdt_scores(enabled, cols_s, cols_t, sel_y):
    names = [n for n in SIGNAL_ORDER if enabled.get(n, True)]
    if not names:
        return None, None, []
    Xs = np.column_stack([cols_s[n] for n in names])
    Xt = np.column_stack([cols_t[n] for n in names])
    gb = HistGradientBoostingClassifier(random_state=0, **GBDT_PARAMS).fit(Xs, sel_y)
    return gb.predict_proba(Xs)[:, 1], gb.predict_proba(Xt)[:, 1], names


def linear_scores(enabled, cols):
    parts = [(n, LINEAR_W[n]) for n in LINEAR_W if enabled.get(n, True)]
    if not parts:
        return None
    z = sum(w for _, w in parts)
    out = np.zeros(len(next(iter(cols.values()))), dtype=np.float64)
    for n, w in parts:
        out += (w / z) * cols[n]
    return out


def final_score(enabled, cols_s, cols_t, sel_y, fusion, blend_w):
    lin_s = linear_scores(enabled, cols_s)
    lin_t = linear_scores(enabled, cols_t)
    if fusion == "linear":
        return lin_s, lin_t, []
    gb_s, gb_t, names = gbdt_scores(enabled, cols_s, cols_t, sel_y)
    if fusion == "gbdt":
        return gb_s, gb_t, names
    # blend
    fs = (1 - blend_w) * rk(lin_s) + blend_w * rk(gb_s)
    ft = (1 - blend_w) * rk(lin_t) + blend_w * rk(gb_t)
    return fs, ft, names


def report_mf1(sel_y, tst_y, sel_s, tst_s):
    """Return (mf1_test_at_select_thr, mf1_test_best, auc, thr_best)."""
    thr_sel = _best_macro_f1_threshold(sel_y, sel_s).threshold
    mf1_sel_thr = thresholded_metrics(tst_y, tst_s, threshold=thr_sel)["macro_f1"]
    thr_best = _best_macro_f1_threshold(tst_y, tst_s).threshold
    mf1_best = thresholded_metrics(tst_y, tst_s, threshold=thr_best)["macro_f1"]
    auc = ranking_metrics(tst_y, tst_s)["roc_auc"]
    return mf1_sel_thr, mf1_best, auc, thr_best


def report_full(sel_y, tst_y, sel_s, tst_s):
    """Full metric dict on test: threshold chosen on select by macro-F1, plus
    threshold-free ranking metrics. macro_f1_best is the test-oracle upper bound."""
    thr = _best_macro_f1_threshold(sel_y, sel_s).threshold
    tm = thresholded_metrics(tst_y, tst_s, threshold=thr)
    rm = ranking_metrics(tst_y, tst_s)
    thr_best = _best_macro_f1_threshold(tst_y, tst_s).threshold
    return {
        "threshold": float(thr),
        "macro_f1": tm["macro_f1"],
        "macro_f1_best": thresholded_metrics(tst_y, tst_s, threshold=thr_best)["macro_f1"],
        "f1": tm["f1"],
        "accuracy": tm["accuracy"],
        "precision": tm["precision"],
        "recall": tm["recall"],
        "roc_auc": rm["roc_auc"],
        "pr_auc": rm["pr_auc"],
    }


def fmt_metrics(m):
    return (f"mF1={m['macro_f1']:.4f}(best {m['macro_f1_best']:.4f})  F1={m['f1']:.4f}  "
            f"acc={m['accuracy']:.4f}  P={m['precision']:.4f}  R={m['recall']:.4f}  "
            f"AUC={m['roc_auc']:.4f}  PR-AUC={m['pr_auc']:.4f}")


# ----------------------------- experiments -----------------------------
def exp_custom(ctx, enabled, fusion, blend_w, log):
    log(f"\n=== custom run | fusion={fusion} blend_w={blend_w} ===")
    on = [n for n in SIGNAL_ORDER if enabled.get(n, True)]
    log("enabled signals: " + ", ".join(on))
    ss, ts, _ = final_score(enabled, ctx["cols_s"], ctx["cols_t"], ctx["sel_y"], fusion, blend_w)
    m = report_full(ctx["sel_y"], ctx["tst_y"], ss, ts)
    log("TEST " + fmt_metrics(m))
    return {"experiment": "custom", "fusion": fusion, "enabled": on, **m}


def exp_e1_ablation(ctx, fusion, blend_w, log):
    log(f"\n=== E1 ablation | fusion={fusion} blend_w={blend_w} ===")
    cols_s, cols_t, sel_y, tst_y = ctx["cols_s"], ctx["cols_t"], ctx["sel_y"], ctx["tst_y"]
    all_on = {n: True for n in SIGNAL_ORDER}
    ss, ts, _ = final_score(all_on, cols_s, cols_t, sel_y, fusion, blend_w)
    _, full, _, _ = report_mf1(sel_y, tst_y, ss, ts)
    log(f"FULL (all signals): best-thr Macro-F1={full:.4f}")
    rows = [{"variant": "full", "removed": None, "mf1": full, "delta": 0.0}]
    log("\nleave-one-out (delta vs full; negative = signal helped):")
    for n in SIGNAL_ORDER:
        en = dict(all_on); en[n] = False
        ss, ts, _ = final_score(en, cols_s, cols_t, sel_y, fusion, blend_w)
        _, m, _, _ = report_mf1(sel_y, tst_y, ss, ts)
        log(f"  -{n:<14} Macro-F1={m:.4f}  delta={m - full:+.4f}")
        rows.append({"variant": "loo", "removed": n, "mf1": m, "delta": m - full})
    log("\ncumulative add (greedy report order):")
    cum = {n: False for n in SIGNAL_ORDER}
    cum_rows = []
    for n in SIGNAL_ORDER:
        cum[n] = True
        ss, ts, _ = final_score(cum, cols_s, cols_t, sel_y, fusion, blend_w)
        _, m, _, _ = report_mf1(sel_y, tst_y, ss, ts)
        log(f"  +{n:<14} Macro-F1={m:.4f}")
        cum_rows.append({"added": n, "mf1": m})
    return {"experiment": "e1", "fusion": fusion, "full": full,
            "leave_one_out": rows, "cumulative": cum_rows}


def _regime_table(name, group_vals, bins, labels, tst_y, ts, thr, log):
    log(f"\n  by {name}:")
    out = []
    for lab, lo, hi in zip(labels, bins[:-1], bins[1:]):
        mask = (group_vals >= lo) & (group_vals < hi)
        n = int(mask.sum())
        if n == 0:
            log(f"    {lab:<12} n=0")
            out.append({"bin": lab, "n": 0})
            continue
        yy, sg = tst_y[mask], ts[mask]
        pos = float(yy.mean())
        mf1 = thresholded_metrics(yy, sg, threshold=thr)["macro_f1"] if 0 < yy.sum() < n else float("nan")
        log(f"    {lab:<12} n={n:<7} pos_rate={pos:.3f}  Macro-F1@global={mf1:.4f}")
        out.append({"bin": lab, "n": n, "pos_rate": pos, "mf1": mf1})
    return out


def exp_e2_connector(ctx, fusion, blend_w, log):
    log(f"\n=== E2 connector-regime | fusion={fusion} blend_w={blend_w} ===")
    cols_s, cols_t, sel_y, tst_y = ctx["cols_s"], ctx["cols_t"], ctx["sel_y"], ctx["tst_y"]
    en = {n: True for n in SIGNAL_ORDER}
    ss, ts, _ = final_score(en, cols_s, cols_t, sel_y, fusion, blend_w)
    thr = _best_macro_f1_threshold(tst_y, ts).threshold
    cnt_bins = [0, 1, 2, 4, 8, np.inf]
    cnt_labels = ["0", "1", "2-3", "4-7", "8+"]
    res = {"experiment": "e2", "fusion": fusion, "threshold": float(thr)}
    for ch in ("overlap", "coauthor", "cociteauthor", "nc"):
        res[ch] = _regime_table(ch, cols_t[ch], cnt_bins, cnt_labels, tst_y, ts, thr, log)
    return res


def exp_e3_coldwarm(ctx, fusion, blend_w, log):
    log(f"\n=== E3 cold/warm | fusion={fusion} blend_w={blend_w} ===")
    cols_s, cols_t, sel_y, tst_y = ctx["cols_s"], ctx["cols_t"], ctx["sel_y"], ctx["tst_y"]
    en = {n: True for n in SIGNAL_ORDER}
    ss, ts, _ = final_score(en, cols_s, cols_t, sel_y, fusion, blend_w)
    thr = _best_macro_f1_threshold(tst_y, ts).threshold
    deg_bins = [0, 1, 3, 6, 11, 26, np.inf]
    deg_labels = ["0", "1-2", "3-5", "6-10", "11-25", "26+"]
    res = {"experiment": "e3", "fusion": fusion, "threshold": float(thr)}
    res["author_ref_degree"] = _regime_table(
        "author_ref_degree", ctx["tst_author_deg"], deg_bins, deg_labels, tst_y, ts, thr, log)
    nc_bins = [0, 1, 2, 4, 8, np.inf]
    nc_labels = ["0", "1", "2-3", "4-7", "8+"]
    res["total_connectivity"] = _regime_table(
        "total_connectivity", cols_t["nc"], nc_bins, nc_labels, tst_y, ts, thr, log)
    return res


def exp_e4_ssl(ctx, log):
    log("\n=== E4 self-supervised member contribution ===")
    sel_y, tst_y = ctx["sel_y"], ctx["tst_y"]
    members = {"drop": ctx["ssl"]["drop"], "crossview": ctx["ssl"]["crossview"],
               "meta": ctx["ssl"]["meta"]}
    rows = []
    for name, (s, t) in members.items():
        m = report_full(sel_y, tst_y, s, t)
        log(f"  {name:<10} " + fmt_metrics(m))
        rows.append({"member": name, **m})
    s_ens = np.mean([members[k][0] for k in members], axis=0)
    t_ens = np.mean([members[k][1] for k in members], axis=0)
    m = report_full(sel_y, tst_y, s_ens, t_ens)
    log(f"  {'ensemble':<10} " + fmt_metrics(m))
    rows.append({"member": "ensemble", **m})
    return {"experiment": "e4", "members": rows}


def exp_e6_importance(ctx, log):
    log("\n=== E6 GBDT permutation feature importance (on test) ===")
    from sklearn.inspection import permutation_importance
    cols_s, cols_t, sel_y, tst_y = ctx["cols_s"], ctx["cols_t"], ctx["sel_y"], ctx["tst_y"]
    names = list(SIGNAL_ORDER)
    Xs = np.column_stack([cols_s[n] for n in names])
    Xt = np.column_stack([cols_t[n] for n in names])
    gb = HistGradientBoostingClassifier(random_state=0, **GBDT_PARAMS).fit(Xs, sel_y)
    r = permutation_importance(gb, Xt, tst_y, n_repeats=5, random_state=0,
                               scoring="roc_auc")
    order = np.argsort(r.importances_mean)[::-1]
    rows = []
    for i in order:
        log(f"  {names[i]:<14} importance={r.importances_mean[i]:+.4f} "
            f"+/- {r.importances_std[i]:.4f}")
        rows.append({"signal": names[i],
                     "importance": float(r.importances_mean[i]),
                     "std": float(r.importances_std[i])})
    return {"experiment": "e6", "importance": rows}


def exp_e8_threshold(ctx, fusion, blend_w, log):
    log(f"\n=== E8 threshold sensitivity | fusion={fusion} blend_w={blend_w} ===")
    cols_s, cols_t, sel_y, tst_y = ctx["cols_s"], ctx["cols_t"], ctx["sel_y"], ctx["tst_y"]
    en = {n: True for n in SIGNAL_ORDER}
    ss, ts, _ = final_score(en, cols_s, cols_t, sel_y, fusion, blend_w)
    thr_sel = _best_macro_f1_threshold(sel_y, ss).threshold
    thr_best = _best_macro_f1_threshold(tst_y, ts).threshold
    log(f"  select-chosen thr={thr_sel:.4f}  test-optimal thr={thr_best:.4f}")
    rows = []
    for d in (-0.10, -0.05, -0.02, -0.01, 0.0, 0.01, 0.02, 0.05, 0.10):
        thr = float(np.clip(thr_best + d, 0.0, 1.0))
        mf1 = thresholded_metrics(tst_y, ts, threshold=thr)["macro_f1"]
        log(f"    thr={thr:.4f} (best{d:+.2f}) Macro-F1={mf1:.4f}")
        rows.append({"offset": d, "threshold": thr, "mf1": mf1})
    return {"experiment": "e8", "thr_select": float(thr_sel),
            "thr_best": float(thr_best), "sweep": rows}


# ----------------------------- context build -----------------------------
def build_context(seed, log):
    log("loading raw graph + held-out split ...")
    raw = load_raw()
    n2v = np.load("outputs/scores/n2v_paper_emb.npy")
    content = raw.paper_feature.numpy()

    p2p = defaultdict(list)
    for u, v in raw.citation:
        p2p[int(u)].append(int(v)); p2p[int(v)].append(int(u))
    p2p = {k: np.array(sorted(set(v))) for k, v in p2p.items()}
    cite_deg = np.ones(raw.num_papers)
    for k, v in p2p.items():
        cite_deg[k] = len(v)
    coauth = defaultdict(set)
    for u, v in raw.coauthor:
        coauth[int(u)].add(int(v)); coauth[int(v)].add(int(u))
    coauth = {k: np.array(sorted(v)) for k, v in coauth.items()}

    train_pos, sel_pos, tst_pos = three_way_split(raw, seed=seed)
    sampler = NegativeSampler(raw, raw.train_refs, seed=seed)
    sel_neg = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])
    sel_pairs = np.concatenate([sel_pos, sel_neg])
    tst_pairs = np.concatenate([tst_pos, tst_neg])
    sel_y = np.r_[np.ones(len(sel_pos)), np.zeros(len(sel_neg))].astype(int)
    tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)
    a2p, a2p_set, p2a = graph_dicts(train_pos)

    log("loading held-out score dumps ...")

    def _dump(name):
        # base/pool dumps are split-seed-tied; seed 0 uses the canonical file, other
        # seeds require a re-dumped logs/<name>_s<seed>.npz (else numbers are invalid).
        path = f"logs/{name}.npz" if seed == 0 else f"logs/{name}_s{seed}.npz"
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"missing held-out dump '{path}' for split seed {seed}. The base/pool "
                f"dumps are tied to the split seed; re-dump with tools/eval_cnsgnn.py / "
                f"tools/eval_fusion_holdout.py using --split-seed {seed} before evaluating "
                f"this seed (reusing the seed-0 dumps would silently misalign labels).")
        return np.load(path)

    d13h = _dump("d13_pure_hold"); warm = _dump("cns_warm")
    cv = _dump("n2vAB_n2v"); mt = _dump("n2vAB_meta"); dp = _dump("n2vAB_drop")
    base_s = 0.5 * (mr(d13h, "sel") + mr(warm, "sel"))
    base_t = 0.5 * (mr(d13h, "tst") + mr(warm, "tst"))
    pool_s = np.mean([mr(x, "sel") for x in (cv, mt, dp)], axis=0)
    pool_t = np.mean([mr(x, "tst") for x in (cv, mt, dp)], axis=0)

    ctx = {"raw": raw, "n2v": n2v, "content": content, "p2p": p2p,
           "cite_deg": cite_deg, "coauth": coauth, "sel_y": sel_y, "tst_y": tst_y,
           "sel_pairs": sel_pairs, "tst_pairs": tst_pairs, "train_pos": train_pos,
           "seed": seed}
    log("computing signal columns (select) ...")
    ctx["cols_s"] = build_columns(sel_pairs, base_s, pool_s, a2p, a2p_set, p2a, ctx)
    log("computing signal columns (test) ...")
    ctx["cols_t"] = build_columns(tst_pairs, base_t, pool_t, a2p, a2p_set, p2a, ctx)

    # per-pair author reference degree (for E3)
    arefdeg = np.zeros(raw.num_authors)
    for a, ps in a2p_set.items():
        arefdeg[a] = len(ps)
    ctx["tst_author_deg"] = arefdeg[tst_pairs[:, 0]]

    # individual SSL members (for E4): select/test mean-rank over seeds
    ctx["ssl"] = {
        "drop": (mr(dp, "sel"), mr(dp, "tst")),
        "crossview": (mr(cv, "sel"), mr(cv, "tst")),
        "meta": (mr(mt, "sel"), mr(mt, "tst")),
    }
    log(f"context ready: select={len(sel_pairs)} test={len(tst_pairs)} pairs")
    return ctx


# ----------------------------- main -----------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="custom",
                    choices=["custom", "e1", "e2", "e3", "e4", "e6", "e8", "all"])
    ap.add_argument("--fusion", default="blend", choices=["linear", "gbdt", "blend"])
    ap.add_argument("--blend-w", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    # sensitivity knobs (linear-anchor weights + GBDT hyperparameters)
    ap.add_argument("--lin-w", nargs=3, type=float, default=None,
                    metavar=("W_BASE", "W_N2VMAX", "W_POOL"),
                    help="override linear-anchor weights for base / n2v_max / pool")
    ap.add_argument("--gbdt-lr", type=float, default=None)
    ap.add_argument("--gbdt-leaves", type=int, default=None)
    ap.add_argument("--gbdt-iter", type=int, default=None)
    ap.add_argument("--gbdt-l2", type=float, default=None)
    ap.add_argument("--enable", nargs="*", default=[], metavar="SIGNAL",
                    help="explicitly enable signals (others default on unless --disable)")
    ap.add_argument("--disable", nargs="*", default=[], metavar="SIGNAL",
                    help="turn these signal pathways off")
    ap.add_argument("--only", nargs="*", default=[], metavar="SIGNAL",
                    help="use ONLY these signals (overrides defaults)")
    ap.add_argument("--list-signals", action="store_true")
    ap.add_argument("--out", default=None, help="write a JSON results file here")
    args = ap.parse_args()

    if args.list_signals:
        print("Available signal pathways:")
        for n in SIGNAL_ORDER:
            print(f"  {n:<14} {SIGNAL_DESC[n]}")
        print("\nLinear-anchor pathways:", ", ".join(LINEAR_W))
        return

    for s in args.enable + args.disable + args.only:
        if s not in SIGNAL_ORDER:
            ap.error(f"unknown signal '{s}'. Valid: {', '.join(SIGNAL_ORDER)}")

    if args.lin_w is not None:
        LINEAR_W["base"], LINEAR_W["n2v_max"], LINEAR_W["pool"] = args.lin_w
    if args.gbdt_lr is not None:
        GBDT_PARAMS["learning_rate"] = args.gbdt_lr
    if args.gbdt_leaves is not None:
        GBDT_PARAMS["max_leaf_nodes"] = args.gbdt_leaves
    if args.gbdt_iter is not None:
        GBDT_PARAMS["max_iter"] = args.gbdt_iter
    if args.gbdt_l2 is not None:
        GBDT_PARAMS["l2_regularization"] = args.gbdt_l2

    if args.only:
        enabled = {n: (n in args.only) for n in SIGNAL_ORDER}
    else:
        enabled = {n: True for n in SIGNAL_ORDER}
        for s in args.disable:
            enabled[s] = False
        for s in args.enable:
            enabled[s] = True

    lines = []

    def log(msg=""):
        print(msg, flush=True)
        lines.append(msg)

    ctx = build_context(args.seed, log)

    results = []
    todo = [args.exp] if args.exp != "all" else ["e1", "e2", "e3", "e4", "e6", "e8"]
    for exp in todo:
        if exp == "custom":
            results.append(exp_custom(ctx, enabled, args.fusion, args.blend_w, log))
        elif exp == "e1":
            results.append(exp_e1_ablation(ctx, args.fusion, args.blend_w, log))
        elif exp == "e2":
            results.append(exp_e2_connector(ctx, args.fusion, args.blend_w, log))
        elif exp == "e3":
            results.append(exp_e3_coldwarm(ctx, args.fusion, args.blend_w, log))
        elif exp == "e4":
            results.append(exp_e4_ssl(ctx, log))
        elif exp == "e6":
            results.append(exp_e6_importance(ctx, log))
        elif exp == "e8":
            results.append(exp_e8_threshold(ctx, args.fusion, args.blend_w, log))

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        payload = {"exp": args.exp, "fusion": args.fusion, "blend_w": args.blend_w,
                   "seed": args.seed, "enabled": [n for n in SIGNAL_ORDER if enabled[n]],
                   "results": results}
        ext = os.path.splitext(args.out)[1].lower()
        with open(args.out, "w") as f:
            if ext == ".md":
                f.write("# Experiment results\n\n```\n" + "\n".join(lines) + "\n```\n\n")
                f.write("## JSON\n\n```json\n" + json.dumps(payload, indent=2) + "\n```\n")
            else:
                json.dump(payload, f, indent=2)
        log(f"\nwrote results -> {args.out}")


if __name__ == "__main__":
    main()

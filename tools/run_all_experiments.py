"""Overnight driver that runs the full report experiment plan in one process.

Builds the held-out context once (per seed), then runs the Main table, Ablations,
Analyses and Sensitivity sweeps from paper_report/REPORT_TODO.md, writing a single
markdown report. Every experiment is wrapped so one failure does not abort the run.

Usage:
  nohup python tools/run_all_experiments.py --out outputs/experiments/full_run.md \
        > outputs/experiments/full_run.log 2>&1 &
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tools.run_experiments as R  # noqa: E402
from src.baselines import BASELINES  # noqa: E402


def make_logger(lines):
    def log(msg=""):
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}" if msg else ""
        print(line, flush=True)
        lines.append(msg)
    return log


def safe(log, name, fn, *a, **k):
    log(f"\n########## {name} ##########")
    t0 = time.time()
    try:
        out = fn(*a, **k)
        log(f"-- {name} done in {time.time() - t0:.1f}s")
        return out
    except Exception:
        log(f"!! {name} FAILED:\n{traceback.format_exc()}")
        return {"experiment": name, "error": True}


def only(*names):
    return {n: (n in names) for n in R.SIGNAL_ORDER}


# ---------- main-table helpers ----------
def main_table(ctx, log):
    log("\n=== 1. MAIN TABLE (held-out test Macro-F1) ===")
    rows = []

    # M0: structural baseline (no GNN), 0.2 jaccard + 0.4 metapath_ra + 0.4 metapath_cocite
    try:
        raw, tp = ctx["raw"], ctx["train_pos"]
        feats = ["jaccard", "metapath_ra", "metapath_cocite"]
        w = {"jaccard": 0.2, "metapath_ra": 0.4, "metapath_cocite": 0.4}
        fitted = {n: BASELINES[n]().fit(raw, tp) for n in feats}
        sel_s = sum(w[n] * R.rk(np.asarray(fitted[n].score(ctx["sel_pairs"]), float)) for n in feats)
        tst_s = sum(w[n] * R.rk(np.asarray(fitted[n].score(ctx["tst_pairs"]), float)) for n in feats)
        m_thr, m_best, auc, _ = R.report_mf1(ctx["sel_y"], ctx["tst_y"], sel_s, tst_s)
        log(f"M0 structural baseline : select-thr={m_thr:.4f}  best-thr={m_best:.4f}  AUC={auc:.4f}")
        rows.append({"id": "M0", "name": "structural baseline", "mf1_select_thr": m_thr,
                     "mf1_best": m_best, "auc": auc})
    except Exception:
        log(f"!! M0 FAILED:\n{traceback.format_exc()}")

    plan = [
        ("M1", "GNN base only", only("base"), "linear", 0.5),
        ("M2", "+ SSL pool", only("base", "pool"), "linear", 0.5),
        ("M3", "linear anchor (+n2v MAX)", only("base", "pool", "n2v_max"), "linear", 0.5),
        ("M4", "full meta-stack (blend)", {n: True for n in R.SIGNAL_ORDER}, "blend", 0.5),
    ]
    for mid, name, en, fusion, bw in plan:
        ss, ts, _ = R.final_score(en, ctx["cols_s"], ctx["cols_t"], ctx["sel_y"], fusion, bw)
        m_thr, m_best, auc, _ = R.report_mf1(ctx["sel_y"], ctx["tst_y"], ss, ts)
        log(f"{mid} {name:<26}: select-thr={m_thr:.4f}  best-thr={m_best:.4f}  AUC={auc:.4f}")
        rows.append({"id": mid, "name": name, "fusion": fusion,
                     "mf1_select_thr": m_thr, "mf1_best": m_best, "auc": auc})
    return {"experiment": "main_table", "rows": rows}


def a2_fusion(ctx, log):
    log("\n=== A2. fusion-mode ablation (all signals) ===")
    rows = []
    allon = {n: True for n in R.SIGNAL_ORDER}
    for fusion in ("linear", "gbdt", "blend"):
        ss, ts, _ = R.final_score(allon, ctx["cols_s"], ctx["cols_t"], ctx["sel_y"], fusion, 0.5)
        m_thr, m_best, auc, _ = R.report_mf1(ctx["sel_y"], ctx["tst_y"], ss, ts)
        log(f"  {fusion:<8} select-thr={m_thr:.4f}  best-thr={m_best:.4f}  AUC={auc:.4f}")
        rows.append({"fusion": fusion, "mf1_select_thr": m_thr, "mf1_best": m_best, "auc": auc})
    return {"experiment": "a2_fusion", "rows": rows}


def s2_blend(ctx, log):
    log("\n=== S2. blend-weight sensitivity (all signals) ===")
    allon = {n: True for n in R.SIGNAL_ORDER}
    rows = []
    for w in (0.0, 0.3, 0.5, 0.55, 0.6, 0.65, 0.7, 1.0):
        ss, ts, _ = R.final_score(allon, ctx["cols_s"], ctx["cols_t"], ctx["sel_y"], "blend", w)
        _, m_best, _, _ = R.report_mf1(ctx["sel_y"], ctx["tst_y"], ss, ts)
        log(f"  blend_w={w:<4} best-thr Macro-F1={m_best:.4f}")
        rows.append({"blend_w": w, "mf1_best": m_best})
    return {"experiment": "s2_blend", "rows": rows}


def s3_linw(ctx, log):
    log("\n=== S3. linear-anchor weight sensitivity ===")
    en = only("base", "pool", "n2v_max")
    variants = [(0.44, 0.11, 0.45), (0.6, 0.1, 0.3), (0.5, 0.0, 0.5), (0.34, 0.33, 0.33)]
    saved = copy.deepcopy(R.LINEAR_W)
    rows = []
    for wb, wn, wp in variants:
        R.LINEAR_W["base"], R.LINEAR_W["n2v_max"], R.LINEAR_W["pool"] = wb, wn, wp
        ss, ts, _ = R.final_score(en, ctx["cols_s"], ctx["cols_t"], ctx["sel_y"], "linear", 0.5)
        _, m_best, _, _ = R.report_mf1(ctx["sel_y"], ctx["tst_y"], ss, ts)
        log(f"  base:n2v_max:pool={wb}:{wn}:{wp}  best-thr Macro-F1={m_best:.4f}")
        rows.append({"weights": [wb, wn, wp], "mf1_best": m_best})
    R.LINEAR_W.update(saved)
    return {"experiment": "s3_linw", "rows": rows}


def s4_gbdt(ctx, log):
    log("\n=== S4. GBDT hyperparameter sensitivity (one-at-a-time) ===")
    allon = {n: True for n in R.SIGNAL_ORDER}
    saved = copy.deepcopy(R.GBDT_PARAMS)
    grid = {
        "learning_rate": [0.03, 0.05, 0.1],
        "max_leaf_nodes": [15, 31, 63],
        "max_iter": [150, 300, 600],
        "l2_regularization": [0.0, 1.0, 5.0],
    }
    rows = []
    for key, vals in grid.items():
        for v in vals:
            R.GBDT_PARAMS.update(saved)
            R.GBDT_PARAMS[key] = v
            ss, ts, _ = R.final_score(allon, ctx["cols_s"], ctx["cols_t"], ctx["sel_y"], "blend", 0.5)
            _, m_best, _, _ = R.report_mf1(ctx["sel_y"], ctx["tst_y"], ss, ts)
            log(f"  {key}={v:<6} best-thr Macro-F1={m_best:.4f}")
            rows.append({"param": key, "value": v, "mf1_best": m_best})
    R.GBDT_PARAMS.update(saved)
    return {"experiment": "s4_gbdt", "rows": rows}


def cross_seed(seeds, ctx0, log):
    """Split-seed stability of the final blend.

    IMPORTANT: the reused held-out dumps (base = d13_pure_hold + cns_warm, pool =
    crossview/meta/drop) were generated ONLY for split seed 0. Recomputing the cheap
    signals for another seed while keeping the seed-0 dumps would misalign the dumped
    scores with the new split's labels (lengths match because per-author counts are
    seed-independent, so it would NOT crash -- it would silently report invalid
    numbers). We therefore only evaluate seeds for which valid dumps exist (seed 0).
    A true multi-seed stability sweep requires re-dumping base/pool per seed, e.g.:
        python tools/eval_cnsgnn.py --split-seed <s> --dump d13_pure_hold_s<s> ...
        python tools/eval_fusion_holdout.py --split-seed <s> --dump n2vAB_*_s<s> ...
    """
    log("\n=== S5 / S1. split-seed stability (full blend) ===")
    log("NOTE: held-out base/pool dumps exist only for seed 0; other seeds are skipped "
        "to avoid invalid (misaligned) numbers. Re-dump per seed for a real sweep.")
    rows = []
    for s in seeds:
        if s != 0:
            log(f"  seed {s}: SKIPPED (no matching base/pool dump; would be invalid)")
            continue
        allon = {n: True for n in R.SIGNAL_ORDER}
        ss, ts, _ = R.final_score(allon, ctx0["cols_s"], ctx0["cols_t"], ctx0["sel_y"], "blend", 0.5)
        m_thr, m_best, auc, thr = R.report_mf1(ctx0["sel_y"], ctx0["tst_y"], ss, ts)
        log(f"  seed {s}: select-thr={m_thr:.4f}  best-thr={m_best:.4f}  AUC={auc:.4f}  thr*={thr:.4f}")
        rows.append({"seed": s, "mf1_select_thr": m_thr, "mf1_best": m_best,
                     "auc": auc, "thr_star": float(thr)})
    return {"experiment": "cross_seed", "rows": rows,
            "note": "only seed 0 valid; re-dump base/pool per seed for a real sweep"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/experiments/full_run.md")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4],
                    help="split seeds for the stability sweep (S5/S1)")
    args = ap.parse_args()

    lines = []
    log = make_logger(lines)
    results = []
    t_start = time.time()
    log("=== REPORT EXPERIMENT BATCH START ===")

    log("\nbuilding held-out context (seed 0) ...")
    ctx = R.build_context(0, log)

    results.append(safe(log, "main_table", main_table, ctx, log))
    results.append(safe(log, "A1_signal_ablation", R.exp_e1_ablation, ctx, "blend", 0.5, log))
    results.append(safe(log, "A2_fusion", a2_fusion, ctx, log))
    results.append(safe(log, "A3_ssl_members", R.exp_e4_ssl, ctx, log))
    results.append(safe(log, "B1_connector_regime", R.exp_e2_connector, ctx, "blend", 0.5, log))
    results.append(safe(log, "B2_cold_warm", R.exp_e3_coldwarm, ctx, "blend", 0.5, log))
    results.append(safe(log, "B3_gbdt_importance", R.exp_e6_importance, ctx, log))
    results.append(safe(log, "S1_threshold", R.exp_e8_threshold, ctx, "blend", 0.5, log))
    results.append(safe(log, "S2_blend_weight", s2_blend, ctx, log))
    results.append(safe(log, "S3_linear_weights", s3_linw, ctx, log))
    results.append(safe(log, "S4_gbdt_hparams", s4_gbdt, ctx, log))
    results.append(safe(log, "S5_seed_stability", cross_seed, args.seeds, ctx, log))

    log(f"\n=== BATCH DONE in {(time.time() - t_start) / 60:.1f} min ===")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        f.write("# Full experiment run\n\n```\n" + "\n".join(lines) + "\n```\n\n")
        f.write("## JSON\n\n```json\n" + json.dumps(results, indent=2) + "\n```\n")
    log(f"wrote report -> {args.out}")


if __name__ == "__main__":
    main()

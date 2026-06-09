"""Thin orchestration CLI for the Academic-GNN-Recommender pipeline.

Examples
--------
    python run.py baseline --name feature_sim
    python run.py baseline --name popularity
    python run.py hgnn --epochs 100
    python run.py lightgcn --epochs 200
    python run.py cnsgnn --coauthor --ens-seeds 0 1 2
"""
from __future__ import annotations

import argparse

import numpy as np

from src import config
from src.baselines import BASELINES
from src.data import describe, load_raw
from src.logging_utils import log_experiment
from src.metrics import evaluate
from src.predict import (
    make_submission_calibrated,
    save_scores,
    save_val,
    score_in_batches,
)
from src.splits import make_split


def _prepare(cfg: config.Config):
    config.ensure_dirs()
    config.set_seed(cfg.seed)
    raw = load_raw()
    print(describe(raw))
    split = make_split(raw, cfg)
    print(f"\nsplit -> train_pos={len(split.train_pos)} "
          f"val_pos={len(split.val_pos)} val_neg={len(split.val_neg)}")
    return raw, split


def _val_arrays(split):
    val_pairs = np.concatenate([split.val_pos, split.val_neg], axis=0)
    val_y = np.concatenate(
        [np.ones(len(split.val_pos)), np.zeros(len(split.val_neg))]
    ).astype(np.int64)
    return val_pairs, val_y


def run_baseline(args) -> None:
    cfg = config.Config(seed=args.seed, device=args.device)
    if getattr(args, "tune_metric", None) is not None:
        cfg.tune_metric = args.tune_metric
    if getattr(args, "target_pos_rate", None) is not None:
        cfg.target_pos_rate = args.target_pos_rate
    raw, split = _prepare(cfg)

    model = BASELINES[args.name]()
    print(f"\nfitting baseline: {model.name}")
    model.fit(raw, split.train_pos)

    val_pairs, val_y = _val_arrays(split)
    val_scores = score_in_batches(model.score, val_pairs, cfg.score_batch_size, verbose=False)
    metrics, thr = evaluate(val_y, val_scores, tune_metric=cfg.tune_metric)
    print("validation:", {k: round(v, 4) for k, v in metrics.items()})
    save_val(model.name, val_scores, val_y)

    print("\nscoring test pairs...")
    test_scores = score_in_batches(model.score, raw.test_refs, cfg.score_batch_size)
    save_scores(model.name, test_scores)
    save_scores(f"{model.name}__val", val_scores)
    save_scores("val__labels", val_y)

    path, stats = make_submission_calibrated(
        test_scores, thr.threshold, name=f"baseline_{model.name}",
        target_pos_rate=cfg.target_pos_rate,
    )
    print(f"submission -> {path}  ({stats['num_pred_pos']} positives, "
          f"frac={stats['frac_pred_pos']:.4f})")

    log_experiment({
        "model": f"baseline:{model.name}",
        "config": f"seed={cfg.seed}_tune={cfg.tune_metric}"
                  + (f"_pr{cfg.target_pos_rate}" if cfg.target_pos_rate else ""),
        "val_f1": metrics["f1"],
        "val_roc_auc": metrics["roc_auc"],
        "val_pr_auc": metrics["pr_auc"],
        "threshold": thr.threshold,
        "frac_pred_pos": stats["frac_pred_pos"],
        "notes": "baseline",
    })


def run_hgnn(args) -> None:
    from src.train import train_hgnn
    train_hgnn(args)


def run_lightgcn(args) -> None:
    from src.train import train_lightgcn
    train_lightgcn(args)


def run_ensemble_cmd(args) -> None:
    from src.ensemble import run_ensemble
    run_ensemble(args)


def run_stack_cmd(args) -> None:
    from src.stack import run_stack
    run_stack(args)


def run_cnsgnn(args) -> None:
    from src.cnsgnn_pipeline import train_cnsgnn
    train_cnsgnn(args)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Academic-GNN-Recommender pipeline")
    sub = p.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--device", type=str, default=None,
                        help="force device (cuda/mps/cpu); default auto")
    common.add_argument("--tune-metric", choices=["accuracy", "f1", "macro_f1"], default=None,
                        help="metric for val threshold / model selection (default: config)")
    common.add_argument("--target-pos-rate", type=float, default=None,
                        help="calibrate final test threshold to predict this fraction positive")

    b = sub.add_parser("baseline", parents=[common], help="run a baseline")
    b.add_argument("--name", choices=list(BASELINES), required=True)
    b.set_defaults(func=run_baseline)

    h = sub.add_parser("hgnn", parents=[common], help="train the HGNN")
    h.add_argument("--epochs", type=int, default=None)
    h.add_argument("--loss", choices=["bce", "ranking"], default=None)
    h.add_argument("--hidden", type=int, default=None)
    h.add_argument("--out", type=int, default=None)
    h.add_argument("--layers", type=int, default=None)
    h.add_argument("--hard-frac", type=float, default=0.0,
                   help="fraction of training negatives drawn from hard pool")
    h.add_argument("--no-attention", action="store_true",
                   help="disable relation-level attention (use uniform mean)")
    h.add_argument("--no-author-feat", action="store_true",
                   help="disable initializing author vectors from paper features")
    h.add_argument("--patience", type=int, default=None,
                   help="early-stopping patience (epochs without selection-metric gain)")
    h.add_argument("--lr", type=float, default=None, help="learning rate")
    h.add_argument("--batch-size", type=int, default=None,
                   help="train edge minibatch size (default: full batch over all positives)")
    h.add_argument("--full-batch", action="store_true",
                   help="use all training positives in one batch per step (default behavior)")
    h.add_argument("--lr-schedule", choices=["none", "cosine"], default="cosine",
                   help="learning-rate schedule (default cosine)")
    h.add_argument("--grad-clip", type=float, default=1.0,
                   help="gradient-norm clip (0 to disable)")
    h.add_argument("--neg-ratio", type=int, default=None,
                   help="negatives per positive during training")
    h.add_argument("--tag", type=str, default=None,
                   help="cache/submission name suffix, e.g. s1 -> hgnn_s1 (for ensembling variants)")
    h.add_argument("--jk", action="store_true",
                   help="enable Jumping-Knowledge (concat all layer outputs -> out_dim)")
    h.add_argument("--feat-fusion", action="store_true",
                   help="SEAL-style: feed structural/content heuristics into the decoder, "
                        "train on a fixed pair set, select on test-matched val_random")
    h.set_defaults(func=run_hgnn)

    g = sub.add_parser("lightgcn", parents=[common], help="train LightGCN")
    g.add_argument("--epochs", type=int, default=None)
    g.add_argument("--dim", type=int, default=None)
    g.add_argument("--layers", type=int, default=None)
    g.set_defaults(func=run_lightgcn)

    e = sub.add_parser("ensemble", help="fuse cached model scores")
    e.add_argument("--models", nargs="+", required=True,
                   help="cached score names, e.g. hgnn feature_sim graph_heuristic")
    e.add_argument("--step", type=float, default=0.1)
    e.add_argument("--tune-metric", choices=["accuracy", "f1", "macro_f1"], default="accuracy",
                   help="metric for weight search / val threshold (default accuracy)")
    e.add_argument("--method", choices=["auto", "grid", "greedy"], default="auto",
                   help="weight search: grid (<=5 models) or greedy selection (many models)")
    e.add_argument("--rounds", type=int, default=60,
                   help="greedy selection rounds")
    e.add_argument("--target-pos-rate", type=float, default=None,
                   help="calibrate final test threshold to predict this fraction positive")
    e.set_defaults(func=run_ensemble_cmd)

    s = sub.add_parser("stack", help="non-linear stacking meta-learner over cached scores")
    s.add_argument("--models", nargs="+", required=True,
                   help="cached score names to stack")
    s.add_argument("--learner", choices=["hgb", "logreg"], default="hgb")
    s.add_argument("--folds", type=int, default=5)
    s.add_argument("--target-pos-rate", type=float, default=None,
                   help="calibrate final test threshold to predict this fraction positive")
    s.set_defaults(func=run_stack_cmd)

    c = sub.add_parser("cnsgnn", parents=[common],
                       help="train CNS-GNN (meta-path-instance link predictor)")
    c.add_argument("--lr", type=float, default=2e-3)
    c.add_argument("--wd", type=float, default=1e-5)
    c.add_argument("--hidden", type=int, default=128)
    c.add_argument("--dropout", type=float, default=0.3)
    c.add_argument("--batch", type=int, default=16384)
    c.add_argument("--neg-ratio", type=int, default=2)
    c.add_argument("--max-epochs", type=int, default=40)
    c.add_argument("--ens-seeds", type=int, nargs="+", default=[0])
    c.add_argument("--coauthor", action="store_true",
                   help="add the A-coauthor-A-cite-P instance channel (v14 champion)")
    c.add_argument("--select-splits", type=int, default=1,
                   help="per-author Phase-A holdouts; median epoch/pos-rate")
    c.add_argument("--ens-agg", choices=["mean", "rank", "logit"], default="mean")
    c.add_argument("--heads", type=int, default=1)
    c.add_argument("--learn-temp", action="store_true")
    c.add_argument("--id-emb", type=int, default=0)
    c.add_argument("--paper-id", action="store_true")
    c.add_argument("--id-wd", type=float, default=None)
    c.add_argument("--name", type=str, default="cnsgnn",
                   help="submission / score-cache name")
    c.set_defaults(func=run_cnsgnn)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

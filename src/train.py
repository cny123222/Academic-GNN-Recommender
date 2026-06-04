"""Training loops for the HGNN (and LightGCN) with early stopping on val F1.

Key invariant: the score function used to compute the loss is the *same* one
used to evaluate validation and to score the test set, so the training objective
is aligned with the leaderboard metric.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import config
from .data import build_hetero_data, describe, load_raw
from .logging_utils import log_experiment
from .metrics import evaluate
from .models.hgnn import HeteroRecommender
from .predict import make_submission_calibrated, save_scores, save_val
from .splits import NegativeSampler, make_split


# --------------------------------------------------------------------------- #
# shared helpers
# --------------------------------------------------------------------------- #
def _val_arrays(split):
    val_pairs = np.concatenate([split.val_pos, split.val_neg], axis=0)
    val_y = np.concatenate(
        [np.ones(len(split.val_pos)), np.zeros(len(split.val_neg))]
    ).astype(np.int64)
    return val_pairs, val_y


def _to_edge_index(pairs_np: np.ndarray, device) -> torch.Tensor:
    return torch.as_tensor(pairs_np.T, dtype=torch.long, device=device)


def _author_feat_init(raw, train_pos: np.ndarray) -> torch.Tensor:
    """Each author's mean referenced-paper feature (cold-start content prior)."""
    feat = raw.paper_feature  # (P, D) float on cpu
    prof = torch.zeros(raw.num_authors, feat.size(1))
    cnt = torch.zeros(raw.num_authors, 1)
    a = torch.as_tensor(train_pos[:, 0], dtype=torch.long)
    p = torch.as_tensor(train_pos[:, 1], dtype=torch.long)
    prof.index_add_(0, a, feat[p])
    cnt.index_add_(0, a, torch.ones(len(a), 1))
    return prof / cnt.clamp(min=1.0)


def _override(cfg: config.Config, args) -> config.Config:
    if getattr(args, "epochs", None) is not None:
        cfg.num_epochs = args.epochs
    if getattr(args, "loss", None) is not None:
        cfg.loss = args.loss
    if getattr(args, "hidden", None) is not None:
        cfg.hidden_dim = args.hidden
    if getattr(args, "out", None) is not None:
        cfg.out_dim = args.out
    if getattr(args, "layers", None) is not None:
        cfg.num_layers = args.layers
    if getattr(args, "tune_metric", None) is not None:
        cfg.tune_metric = args.tune_metric
    if getattr(args, "target_pos_rate", None) is not None:
        cfg.target_pos_rate = args.target_pos_rate
    if getattr(args, "patience", None) is not None:
        cfg.patience = args.patience
    if getattr(args, "lr", None) is not None:
        cfg.lr = args.lr
    return cfg


# --------------------------------------------------------------------------- #
# HGNN
# --------------------------------------------------------------------------- #
def train_hgnn(args) -> None:
    cfg = _override(config.Config(seed=args.seed, device=args.device), args)
    device = cfg.resolved_device()
    config.ensure_dirs()
    config.set_seed(cfg.seed)
    print(f"device: {device}")

    raw = load_raw()
    print(describe(raw))
    split = make_split(raw, cfg)
    print(f"\nsplit -> train_pos={len(split.train_pos)} "
          f"val_pos={len(split.val_pos)} val_neg={len(split.val_neg)}")

    # Build graph from TRAIN positives only (no validation leakage).
    data = build_hetero_data(raw, ref_edges=split.train_pos, device=device)

    use_attention = not getattr(args, "no_attention", False)
    author_feat_init = (
        None if getattr(args, "no_author_feat", False)
        else _author_feat_init(raw, split.train_pos)
    )

    model = HeteroRecommender(
        data.metadata(),
        num_authors=raw.num_authors,
        num_papers=raw.num_papers,
        paper_in_dim=raw.feat_dim,
        hidden_dim=cfg.hidden_dim,
        out_dim=cfg.out_dim,
        author_in_dim=cfg.author_in_dim,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
        use_attention=use_attention,
        author_feat_init=author_feat_init,
    ).to(device)
    print(f"relation_attention={use_attention} author_feat_init={author_feat_init is not None}")
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    pos_edges = _to_edge_index(split.train_pos, device)
    sampler = NegativeSampler(raw, raw.train_refs, seed=cfg.seed)
    hard_frac = float(getattr(args, "hard_frac", 0.0) or 0.0)
    batch = min(cfg.train_edge_batch_size, pos_edges.size(1))

    val_pairs, val_y = _val_arrays(split)
    val_edge_index = _to_edge_index(val_pairs, device)

    sel_metric = cfg.select_metric  # early stopping on ranking quality (stable)
    best_val, best_state, best_thr, best_epoch = -1.0, None, 0.5, -1
    patience = cfg.patience

    for epoch in range(cfg.num_epochs):
        model.train()
        optimizer.zero_grad()

        perm = torch.randperm(pos_edges.size(1), device=device)[:batch]
        pos_batch = pos_edges[:, perm]

        # negatives anchored on the positive batch's authors
        anchor_authors = pos_batch[0].detach().cpu().numpy()
        neg_np = _sample_train_negatives(anchor_authors, sampler, hard_frac, cfg.seed + epoch)
        neg_batch = _to_edge_index(neg_np, device)

        z_dict = model.encode(data)
        pos_score = model.score(z_dict, pos_batch)
        neg_score = model.score(z_dict, neg_batch)

        if cfg.loss == "ranking":
            loss = (cfg.margin - pos_score + neg_score).clamp(min=0).mean()
        else:  # bce on logits
            logits = torch.cat([pos_score, neg_score])
            labels = torch.cat([torch.ones_like(pos_score), torch.zeros_like(neg_score)])
            loss = F.binary_cross_entropy_with_logits(logits, labels)

        loss.backward()
        optimizer.step()

        # validation
        model.eval()
        with torch.no_grad():
            z_eval = model.encode(data)
            # Probability space, matching the sigmoid used when scoring test pairs.
            val_scores = torch.sigmoid(model.score(z_eval, val_edge_index)).detach().cpu().numpy()
        metrics, thr = evaluate(val_y, val_scores, tune_metric=cfg.tune_metric)

        improved = metrics[sel_metric] > best_val
        if improved:
            best_val = metrics[sel_metric]
            best_thr = thr.threshold
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        if epoch % 5 == 0 or improved:
            print(f"epoch {epoch:03d} loss={loss.item():.4f} "
                  f"val_{sel_metric}={metrics[sel_metric]:.4f} f1={metrics['f1']:.4f} "
                  f"acc={metrics['accuracy']:.4f} auc={metrics['roc_auc']:.4f} "
                  f"thr={thr.threshold:.3f}{'  *' if improved else ''}")

        if epoch - best_epoch >= patience:
            print(f"early stopping at epoch {epoch} (best epoch {best_epoch}, "
                  f"{sel_metric}={best_val:.4f})")
            break

    # restore best, re-evaluate, score test
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(best_state, config.CKPT_DIR / "hgnn_best.pt")

    model.eval()
    with torch.no_grad():
        z_eval = model.encode(data)
        z_cpu = {k: v.detach() for k, v in z_eval.items()}
        val_scores = torch.sigmoid(model.score(z_eval, val_edge_index)).detach().cpu().numpy()
    metrics, thr = evaluate(val_y, val_scores, tune_metric=cfg.tune_metric)
    print(f"\nbest val: select_{sel_metric}={metrics[sel_metric]:.4f} f1={metrics['f1']:.4f} "
          f"acc={metrics['accuracy']:.4f} auc={metrics['roc_auc']:.4f} "
          f"pr_auc={metrics['pr_auc']:.4f} thr={thr.threshold:.3f}")
    save_val("hgnn", val_scores, val_y)

    print("scoring test pairs...")
    test_scores = _score_test(model, z_cpu, raw.test_refs, device, cfg.score_batch_size)
    save_scores("hgnn", test_scores)
    save_scores("hgnn__val", val_scores)
    save_scores("val__labels", val_y)
    cfg_str = f"L{cfg.num_layers}_h{cfg.hidden_dim}_o{cfg.out_dim}_{cfg.loss}_e{best_epoch}"
    path, stats = make_submission_calibrated(
        test_scores, thr.threshold, name=f"hgnn_{cfg_str}",
        target_pos_rate=cfg.target_pos_rate,
    )
    print(f"submission -> {path}  (frac_pos={stats['frac_pred_pos']:.4f})")

    log_experiment({
        "model": "hgnn",
        "config": cfg_str + f"_tune={sel_metric}"
                  + (f"_hardneg{hard_frac}" if hard_frac else "")
                  + (f"_pr{cfg.target_pos_rate}" if cfg.target_pos_rate else ""),
        "val_f1": metrics["f1"],
        "val_roc_auc": metrics["roc_auc"],
        "val_pr_auc": metrics["pr_auc"],
        "threshold": thr.threshold,
        "frac_pred_pos": stats["frac_pred_pos"],
        "notes": f"best_epoch={best_epoch}",
    })


def _sample_train_negatives(anchor_authors, sampler: NegativeSampler, hard_frac, seed):
    n = len(anchor_authors)
    if hard_frac <= 0:
        return sampler.sample_random(anchor_authors)
    n_hard = int(round(n * hard_frac))
    parts = []
    if n_hard:
        parts.append(sampler.sample_hard(anchor_authors[:n_hard]))
    if n - n_hard:
        parts.append(sampler.sample_random(anchor_authors[n_hard:]))
    return np.concatenate(parts, axis=0)


def _score_test(model, z_dict, test_pairs, device, batch_size):
    n = len(test_pairs)
    out = np.empty(n, dtype=np.float64)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            pe = torch.as_tensor(test_pairs[start:end].T, dtype=torch.long, device=device)
            out[start:end] = torch.sigmoid(model.score(z_dict, pe)).detach().cpu().numpy()
            print(f"  scored {end}/{n}", end="\r")
    print()
    return out


def train_lightgcn(args) -> None:
    from .models.lightgcn import train_lightgcn_impl
    train_lightgcn_impl(args)

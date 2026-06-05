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
from .features import (
    FUSION_FEATURES,
    apply_standardizer,
    feature_matrix,
    fit_baselines,
    standardizer,
    test_feature_matrix,
)
from .logging_utils import log_experiment
from .metrics import evaluate
from .models.hgnn import HeteroRecommender
from .predict import (
    make_submission_calibrated,
    save_scores,
    save_val,
    save_val_random,
    val_random_exists,
    load_val_random_pairs,
    load_val_random_labels,
)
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
    if getattr(args, "neg_ratio", None) is not None:
        cfg.train_neg_ratio = args.neg_ratio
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

    if getattr(args, "feat_fusion", False):
        return _train_hgnn_fusion(args, cfg, raw, split, data, device,
                                  author_feat_init, use_attention)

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
        jk=getattr(args, "jk", False),
    ).to(device)
    print(f"relation_attention={use_attention} author_feat_init={author_feat_init is not None} "
          f"jk={getattr(args, 'jk', False)}")
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    lr_schedule = getattr(args, "lr_schedule", "cosine") or "cosine"
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.num_epochs, 1))
        if lr_schedule == "cosine" else None
    )
    grad_clip = float(getattr(args, "grad_clip", 1.0) or 0.0)

    pos_edges = _to_edge_index(split.train_pos, device)
    sampler = NegativeSampler(raw, raw.train_refs, seed=cfg.seed)
    hard_frac = float(getattr(args, "hard_frac", 0.0) or 0.0)
    neg_ratio = max(1, int(cfg.train_neg_ratio))

    num_pos = pos_edges.size(1)
    if getattr(args, "full_batch", False) or getattr(args, "batch_size", None) is None:
        batch = num_pos                      # full coverage in a single step
    else:
        batch = min(int(args.batch_size), num_pos)
    steps_per_epoch = (num_pos + batch - 1) // batch
    print(f"train edges={num_pos} batch={batch} steps/epoch={steps_per_epoch} "
          f"neg_ratio={neg_ratio} lr_schedule={lr_schedule} grad_clip={grad_clip}")

    val_pairs, val_y = _val_arrays(split)
    val_edge_index = _to_edge_index(val_pairs, device)

    sel_metric = cfg.select_metric  # early stopping on ranking quality (stable)
    best_val, best_state, best_thr, best_epoch = -1.0, None, 0.5, -1
    patience = cfg.patience

    for epoch in range(cfg.num_epochs):
        model.train()
        perm_all = torch.randperm(num_pos, device=device)
        epoch_loss = 0.0
        for step in range(steps_per_epoch):
            optimizer.zero_grad()
            idx = perm_all[step * batch:(step + 1) * batch]
            pos_batch = pos_edges[:, idx]

            # negatives anchored on the positive batch's authors (neg_ratio per pos)
            anchor_authors = pos_batch[0].detach().cpu().numpy()
            if neg_ratio > 1:
                anchor_authors = np.repeat(anchor_authors, neg_ratio)
            neg_np = _sample_train_negatives(
                anchor_authors, sampler, hard_frac,
                cfg.seed + epoch * steps_per_epoch + step,
            )
            neg_batch = _to_edge_index(neg_np, device)

            z_dict = model.encode(data)
            pos_score = model.score(z_dict, pos_batch)
            neg_score = model.score(z_dict, neg_batch)

            if cfg.loss == "ranking":
                # broadcast each positive against its neg_ratio negatives
                ps = pos_score.repeat_interleave(neg_ratio) if neg_ratio > 1 else pos_score
                loss = (cfg.margin - ps + neg_score).clamp(min=0).mean()
            else:  # bce on logits
                logits = torch.cat([pos_score, neg_score])
                labels = torch.cat([torch.ones_like(pos_score), torch.zeros_like(neg_score)])
                loss = F.binary_cross_entropy_with_logits(logits, labels)

            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            epoch_loss += loss.item()

        if scheduler is not None:
            scheduler.step()
        epoch_loss /= steps_per_epoch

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
            lr_now = optimizer.param_groups[0]["lr"]
            print(f"epoch {epoch:03d} loss={epoch_loss:.4f} lr={lr_now:.2e} "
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
    tag = getattr(args, "tag", None)
    cache = f"hgnn_{tag}" if tag else "hgnn"
    torch.save(best_state, config.CKPT_DIR / "hgnn_best.pt")
    # Per-tag checkpoint so individual variants can be re-scored later (the
    # generic hgnn_best.pt is overwritten by every run).
    torch.save(best_state, config.CKPT_DIR / f"{cache}_best.pt")

    model.eval()
    with torch.no_grad():
        z_eval = model.encode(data)
        z_cpu = {k: v.detach() for k, v in z_eval.items()}
        val_scores = torch.sigmoid(model.score(z_eval, val_edge_index)).detach().cpu().numpy()
    metrics, thr = evaluate(val_y, val_scores, tune_metric=cfg.tune_metric)
    print(f"\nbest val: select_{sel_metric}={metrics[sel_metric]:.4f} f1={metrics['f1']:.4f} "
          f"acc={metrics['accuracy']:.4f} auc={metrics['roc_auc']:.4f} "
          f"pr_auc={metrics['pr_auc']:.4f} thr={thr.threshold:.3f}")

    save_val(cache, val_scores, val_y)

    # Cache final embeddings (per tag) so any pair set can be re-scored cheaply.
    np.savez(
        config.SCORE_DIR / f"{cache}_emb.npz",
        author=z_cpu["author"].cpu().numpy().astype(np.float32),
        paper=z_cpu["paper"].cpu().numpy().astype(np.float32),
    )

    # Score the test-matched val_random set (if it has been built) so this model
    # joins the honest-measurement comparison without retraining.
    if val_random_exists():
        vr_pairs = load_val_random_pairs()
        vr_scores = _score_test(model, z_cpu, vr_pairs, device, cfg.score_batch_size)
        save_val_random(cache, vr_scores)
        vr_y = load_val_random_labels()
        vr_metrics, _ = evaluate(vr_y, vr_scores, tune_metric="macro_f1")
        print(f"val_random: macro_f1={vr_metrics['macro_f1']:.4f} "
              f"roc_auc={vr_metrics['roc_auc']:.4f}")

    print("scoring test pairs...")
    test_scores = _score_test(model, z_cpu, raw.test_refs, device, cfg.score_batch_size)
    save_scores(cache, test_scores)
    save_scores(f"{cache}__val", val_scores)
    save_scores("val__labels", val_y)
    cfg_str = f"L{cfg.num_layers}_h{cfg.hidden_dim}_o{cfg.out_dim}_{cfg.loss}_e{best_epoch}"
    path, stats = make_submission_calibrated(
        test_scores, thr.threshold, name=f"{cache}_{cfg_str}",
        target_pos_rate=cfg.target_pos_rate,
    )
    print(f"submission -> {path}  (frac_pos={stats['frac_pred_pos']:.4f})")

    log_experiment({
        "model": cache,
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


def _train_hgnn_fusion(args, cfg, raw, split, data, device, author_feat_init, use_attention):
    """SEAL-style fusion: structural/content heuristics fed into the decoder.

    Differs from the plain path in three deliberate ways aimed at the val/test
    mismatch that sank v4/v5:
      * a FIXED training pair set (pos + sampled negs) with precomputed feature
        rows, so heuristics need not be recomputed every epoch;
      * a realistic (mostly-random) training negative mix matching the test;
      * model selection on the test-matched ``val_random`` ROC-AUC, not hard-val.
    """
    from .splits import make_val_random

    config.set_seed(cfg.seed)
    names = FUSION_FEATURES
    hard_frac = float(getattr(args, "hard_frac", 0.0) or 0.0)
    neg_ratio = max(1, int(cfg.train_neg_ratio))

    # ---- fixed training pairs (pos + sampled negs) ----
    train_pos = split.train_pos
    sampler = NegativeSampler(raw, raw.train_refs, seed=cfg.seed)
    anchor = np.repeat(train_pos[:, 0], neg_ratio)
    train_neg = _sample_train_negatives(anchor, sampler, hard_frac, cfg.seed)
    train_pairs = np.concatenate([train_pos, train_neg], axis=0)
    train_labels = np.concatenate(
        [np.ones(len(train_pos)), np.zeros(len(train_neg))]
    ).astype(np.float32)

    # ---- val_random (test-matched) for honest selection ----
    _, vr_pairs, vr_y = make_val_random(raw, cfg)

    # ---- feature matrices (fit baselines on train_pos only -> no leakage) ----
    print(f"fitting {len(names)} fusion baselines: {names}")
    fitted = fit_baselines(raw, train_pos, names)
    train_feat = feature_matrix(fitted, train_pairs, names)
    mean, std = standardizer(train_feat)
    train_feat = apply_standardizer(train_feat, mean, std)
    vr_feat = apply_standardizer(feature_matrix(fitted, vr_pairs, names), mean, std)
    print(f"train_pairs={len(train_pairs)} val_random={len(vr_pairs)} feat_dim={len(names)}")

    # ---- model ----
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
        jk=getattr(args, "jk", False),
        extra_feat_dim=len(names),
    ).to(device)
    print(f"FUSION model: relation_attention={use_attention} jk={getattr(args, 'jk', False)} "
          f"extra_feat_dim={len(names)}")

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    lr_schedule = getattr(args, "lr_schedule", "cosine") or "cosine"
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.num_epochs, 1))
        if lr_schedule == "cosine" else None
    )
    grad_clip = float(getattr(args, "grad_clip", 1.0) or 0.0)

    tr_edge = _to_edge_index(train_pairs, device)
    tr_feat_t = torch.as_tensor(train_feat, dtype=torch.float, device=device)
    tr_y_t = torch.as_tensor(train_labels, dtype=torch.float, device=device)
    vr_edge = _to_edge_index(vr_pairs, device)
    vr_feat_t = torch.as_tensor(vr_feat, dtype=torch.float, device=device)

    sel_metric = "roc_auc"
    best_val, best_state, best_thr, best_epoch = -1.0, None, 0.5, -1
    patience = cfg.patience

    for epoch in range(cfg.num_epochs):
        model.train()
        optimizer.zero_grad()
        z_dict = model.encode(data)
        logits = model.score(z_dict, tr_edge, extra_feat=tr_feat_t)
        loss = F.binary_cross_entropy_with_logits(logits, tr_y_t)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        model.eval()
        with torch.no_grad():
            z_eval = model.encode(data)
            vr_scores = torch.sigmoid(
                model.score(z_eval, vr_edge, extra_feat=vr_feat_t)
            ).detach().cpu().numpy()
        metrics, thr = evaluate(vr_y, vr_scores, tune_metric=cfg.tune_metric)

        improved = metrics[sel_metric] > best_val
        if improved:
            best_val = metrics[sel_metric]
            best_thr = thr.threshold
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch % 5 == 0 or improved:
            lr_now = optimizer.param_groups[0]["lr"]
            print(f"epoch {epoch:03d} loss={loss.item():.4f} lr={lr_now:.2e} "
                  f"vr_{sel_metric}={metrics[sel_metric]:.4f} vr_macroF1={metrics['macro_f1']:.4f} "
                  f"vr_f1={metrics['f1']:.4f} thr={thr.threshold:.3f}{'  *' if improved else ''}")
        if epoch - best_epoch >= patience:
            print(f"early stopping at epoch {epoch} (best {best_epoch}, {sel_metric}={best_val:.4f})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    tag = getattr(args, "tag", None)
    cache = f"hgnn_{tag}" if tag else "hgnn_fusion"
    torch.save(best_state, config.CKPT_DIR / f"{cache}_best.pt")
    np.savez(config.SCORE_DIR / f"{cache}_featnorm.npz",
             mean=mean.astype(np.float64), std=std.astype(np.float64),
             names=np.array(names))

    model.eval()
    with torch.no_grad():
        z_eval = model.encode(data)
        z_cpu = {k: v.detach() for k, v in z_eval.items()}
        vr_scores = torch.sigmoid(
            model.score(z_eval, vr_edge, extra_feat=vr_feat_t)
        ).detach().cpu().numpy()
    vr_metrics, vr_thr = evaluate(vr_y, vr_scores, tune_metric="macro_f1")
    print(f"\nbest fusion val_random: roc_auc={vr_metrics['roc_auc']:.4f} "
          f"macro_f1={vr_metrics['macro_f1']:.4f} f1={vr_metrics['f1']:.4f} "
          f"thr={vr_thr.threshold:.3f}")

    save_val_random(cache, vr_scores)
    np.savez(config.SCORE_DIR / f"{cache}_emb.npz",
             author=z_cpu["author"].cpu().numpy().astype(np.float32),
             paper=z_cpu["paper"].cpu().numpy().astype(np.float32))

    # ---- score test pairs with cached baseline features ----
    print("building test feature matrix from cached baseline scores...")
    test_feat = apply_standardizer(test_feature_matrix(names), mean, std)
    test_feat_t = torch.as_tensor(test_feat, dtype=torch.float)
    test_scores = _score_test_fusion(
        model, z_cpu, raw.test_refs, test_feat_t, device, cfg.score_batch_size
    )
    save_scores(cache, test_scores)

    cfg_str = (f"fusion_L{cfg.num_layers}_h{cfg.hidden_dim}_o{cfg.out_dim}_"
               f"hard{hard_frac}_e{best_epoch}")
    path, stats = make_submission_calibrated(
        test_scores, vr_thr.threshold, name=f"{cache}_{cfg_str}",
        target_pos_rate=cfg.target_pos_rate,
    )
    print(f"submission -> {path}  (frac_pos={stats['frac_pred_pos']:.4f})")

    log_experiment({
        "model": cache,
        "config": cfg_str + "_sel=vr_roc_auc"
                  + (f"_pr{cfg.target_pos_rate}" if cfg.target_pos_rate else ""),
        "val_f1": vr_metrics["f1"],
        "val_roc_auc": vr_metrics["roc_auc"],
        "val_pr_auc": vr_metrics["pr_auc"],
        "threshold": vr_thr.threshold,
        "frac_pred_pos": stats["frac_pred_pos"],
        "notes": f"SEAL-fusion on val_random; macro_f1={vr_metrics['macro_f1']:.4f} "
                 f"best_epoch={best_epoch}",
    })


def _score_test_fusion(model, z_dict, test_pairs, test_feat_t, device, batch_size):
    n = len(test_pairs)
    out = np.empty(n, dtype=np.float64)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            pe = torch.as_tensor(test_pairs[start:end].T, dtype=torch.long, device=device)
            ef = test_feat_t[start:end].to(device)
            out[start:end] = torch.sigmoid(
                model.score(z_dict, pe, extra_feat=ef)
            ).detach().cpu().numpy()
            print(f"  scored {end}/{n}", end="\r")
    print()
    return out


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

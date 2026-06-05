"""LightGCN over the author-paper bipartite graph.

Classic LightGCN (He et al., 2020): no feature transforms, no nonlinearities;
just normalized neighbour aggregation over learnable ID embeddings, with the
layer outputs averaged. Trained with BPR loss. Provides a strong collaborative
filtering signal that is complementary to the feature-driven HGNN, so it is a
good ensemble component.

Runs on CPU by default because sparse matmul support on MPS is limited; the
graph is small enough that CPU is fast.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn

from .. import config
from ..data import describe, load_raw
from ..logging_utils import log_experiment
from ..metrics import evaluate
from ..predict import make_submission_calibrated, save_scores, save_val
from ..splits import make_split


def build_norm_adj(train_pos: np.ndarray, num_authors: int, num_papers: int) -> torch.Tensor:
    """Symmetric-normalized sparse adjacency of the bipartite graph.

    Nodes: authors [0, num_authors), papers [num_authors, num_authors+num_papers).
    Returns a coalesced sparse FloatTensor (N, N) = D^-1/2 (A) D^-1/2.
    """
    n = num_authors + num_papers
    a = torch.as_tensor(train_pos[:, 0], dtype=torch.long)
    p = torch.as_tensor(train_pos[:, 1], dtype=torch.long) + num_authors

    src = torch.cat([a, p])
    dst = torch.cat([p, a])  # undirected
    idx = torch.stack([src, dst], dim=0)
    vals = torch.ones(idx.size(1))

    deg = torch.zeros(n)
    deg.index_add_(0, src, torch.ones(src.size(0)))
    dinv = deg.clamp(min=1.0).pow(-0.5)
    norm_vals = dinv[src] * dinv[dst]

    adj = torch.sparse_coo_tensor(idx, norm_vals, (n, n)).coalesce()
    return adj


class LightGCN(nn.Module):
    def __init__(self, num_authors: int, num_papers: int, dim: int = 64, num_layers: int = 3):
        super().__init__()
        self.num_authors = num_authors
        self.num_papers = num_papers
        self.num_layers = num_layers
        self.emb = nn.Embedding(num_authors + num_papers, dim)
        nn.init.normal_(self.emb.weight, std=0.1)

    def propagate(self, adj: torch.Tensor) -> torch.Tensor:
        x = self.emb.weight
        out = x
        for _ in range(self.num_layers):
            x = torch.sparse.mm(adj, x)
            out = out + x
        return out / (self.num_layers + 1)

    def author_paper(self, all_emb: torch.Tensor):
        return all_emb[: self.num_authors], all_emb[self.num_authors:]


def train_lightgcn_impl(args) -> None:
    cfg = config.Config(seed=args.seed, device=args.device)
    if getattr(args, "epochs", None) is not None:
        cfg.lgcn_epochs = args.epochs
    if getattr(args, "dim", None) is not None:
        cfg.lgcn_dim = args.dim
    if getattr(args, "layers", None) is not None:
        cfg.lgcn_layers = args.layers
    if getattr(args, "tune_metric", None) is not None:
        cfg.tune_metric = args.tune_metric
    if getattr(args, "target_pos_rate", None) is not None:
        cfg.target_pos_rate = args.target_pos_rate

    # CUDA supports sparse mm; fall back to auto-selected device (cpu if no GPU).
    device = cfg.resolved_device()
    print(f"device: {device}")
    config.ensure_dirs()
    config.set_seed(cfg.seed)

    raw = load_raw()
    print(describe(raw))
    split = make_split(raw, cfg)
    print(f"\nsplit -> train_pos={len(split.train_pos)} "
          f"val_pos={len(split.val_pos)} val_neg={len(split.val_neg)}")

    adj = build_norm_adj(split.train_pos, raw.num_authors, raw.num_papers).to(device)
    model = LightGCN(raw.num_authors, raw.num_papers, cfg.lgcn_dim, cfg.lgcn_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lgcn_lr, weight_decay=cfg.lgcn_weight_decay)

    pos = torch.as_tensor(split.train_pos, dtype=torch.long, device=device)
    n_pos = pos.size(0)
    batch_size = min(100_000, n_pos)
    steps_per_epoch = (n_pos + batch_size - 1) // batch_size
    rng = np.random.default_rng(cfg.seed)

    val_pairs = np.concatenate([split.val_pos, split.val_neg], axis=0)
    val_y = np.concatenate([np.ones(len(split.val_pos)), np.zeros(len(split.val_neg))]).astype(np.int64)
    val_a = torch.as_tensor(val_pairs[:, 0], dtype=torch.long, device=device)
    val_p = torch.as_tensor(val_pairs[:, 1], dtype=torch.long, device=device)

    sel_metric = cfg.select_metric  # early stopping on ranking quality (stable)
    best_val, best_state, best_thr, best_epoch = -1.0, None, 0.5, -1
    patience = 20

    for epoch in range(cfg.lgcn_epochs):
        model.train()
        perm = torch.as_tensor(rng.permutation(n_pos), dtype=torch.long, device=device)
        epoch_loss = 0.0
        for step in range(steps_per_epoch):
            optimizer.zero_grad()
            sel = perm[step * batch_size:(step + 1) * batch_size]
            batch = pos[sel]
            neg_p = torch.as_tensor(
                rng.integers(0, raw.num_papers, size=sel.size(0)),
                dtype=torch.long, device=device,
            )
            all_emb = model.propagate(adj)
            a_emb, p_emb = model.author_paper(all_emb)
            ea = a_emb[batch[:, 0]]
            pos_score = (ea * p_emb[batch[:, 1]]).sum(-1)
            neg_score = (ea * p_emb[neg_p]).sum(-1)
            loss = -torch.nn.functional.logsigmoid(pos_score - neg_score).mean()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        loss = torch.tensor(epoch_loss / steps_per_epoch)

        model.eval()
        with torch.no_grad():
            all_emb = model.propagate(adj)
            a_emb, p_emb = model.author_paper(all_emb)
            val_scores = torch.sigmoid((a_emb[val_a] * p_emb[val_p]).sum(-1)).cpu().numpy()
        metrics, thr = evaluate(val_y, val_scores, tune_metric=cfg.tune_metric)

        improved = metrics[sel_metric] > best_val
        if improved:
            best_val, best_thr, best_epoch = metrics[sel_metric], thr.threshold, epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch % 10 == 0 or improved:
            print(f"epoch {epoch:03d} loss={loss.item():.4f} "
                  f"val_{sel_metric}={metrics[sel_metric]:.4f} f1={metrics['f1']:.4f} "
                  f"acc={metrics['accuracy']:.4f} auc={metrics['roc_auc']:.4f}{'  *' if improved else ''}")
        if epoch - best_epoch >= patience:
            print(f"early stopping at epoch {epoch} (best {best_epoch}, {sel_metric}={best_val:.4f})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(best_state, config.CKPT_DIR / "lightgcn_best.pt")

    model.eval()
    with torch.no_grad():
        all_emb = model.propagate(adj)
        a_emb, p_emb = model.author_paper(all_emb)
        val_scores = torch.sigmoid((a_emb[val_a] * p_emb[val_p]).sum(-1)).cpu().numpy()
    metrics, thr = evaluate(val_y, val_scores, tune_metric=cfg.tune_metric)
    print(f"\nbest val: select_{sel_metric}={metrics[sel_metric]:.4f} f1={metrics['f1']:.4f} "
          f"acc={metrics['accuracy']:.4f} auc={metrics['roc_auc']:.4f} "
          f"pr_auc={metrics['pr_auc']:.4f} thr={thr.threshold:.3f}")
    save_val("lightgcn", val_scores, val_y)

    print("scoring test pairs...")
    test = raw.test_refs
    a_emb = a_emb.detach()
    p_emb = p_emb.detach()
    n = len(test)
    scores = np.empty(n, dtype=np.float64)
    bs = cfg.score_batch_size
    with torch.no_grad():
        for start in range(0, n, bs):
            end = min(start + bs, n)
            ta = torch.as_tensor(test[start:end, 0], dtype=torch.long, device=device)
            tp = torch.as_tensor(test[start:end, 1], dtype=torch.long, device=device)
            scores[start:end] = torch.sigmoid((a_emb[ta] * p_emb[tp]).sum(-1)).cpu().numpy()
            print(f"  scored {end}/{n}", end="\r")
    print()
    save_scores("lightgcn", scores)
    save_scores("lightgcn__val", val_scores)
    save_scores("val__labels", val_y)
    cfg_str = f"d{cfg.lgcn_dim}_L{cfg.lgcn_layers}_e{best_epoch}"
    path, stats = make_submission_calibrated(
        scores, thr.threshold, name=f"lightgcn_{cfg_str}",
        target_pos_rate=cfg.target_pos_rate,
    )
    print(f"submission -> {path}  (frac_pos={stats['frac_pred_pos']:.4f})")

    log_experiment({
        "model": "lightgcn",
        "config": cfg_str + f"_tune={sel_metric}"
                  + (f"_pr{cfg.target_pos_rate}" if cfg.target_pos_rate else ""),
        "val_f1": metrics["f1"],
        "val_roc_auc": metrics["roc_auc"],
        "val_pr_auc": metrics["pr_auc"],
        "threshold": thr.threshold,
        "frac_pred_pos": stats["frac_pred_pos"],
        "notes": f"best_epoch={best_epoch}",
    })

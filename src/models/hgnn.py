"""Relation-aware heterogeneous GNN recommender.

Improvements over the starter:
  * A single MLP decoder over ``[h_a, h_p, h_a * h_p, |h_a - h_p|]`` is used for
    BOTH training and evaluation, so the objective the model optimizes is exactly
    the score we threshold at inference (the starter trained on dot-product but
    evaluated on cosine).
  * Encoder uses per-relation mean aggregation (``HeteroMeanConv``) with residual
    self-transforms, ReLU, and dropout.
  * ``score(z_dict, pairs)`` is the shared scoring function consumed by the
    trainer, the validator, and the test predictor.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class HeteroMeanConv(nn.Module):
    """Per-relation mean aggregation with relation-level attention.

    Each destination node averages incoming source features per relation and
    applies a relation-specific linear map. The self transform and the incoming
    relations are then combined with *learnable, softmax-normalized* relation
    weights (per destination node type) instead of a uniform mean, so the model
    can adaptively down-weight noisy relations (e.g. coauthor vs citation).
    Setting ``use_attention=False`` recovers the original uniform mean.
    """

    def __init__(self, metadata, in_dims: dict[str, int], out_dim: int,
                 use_attention: bool = True):
        super().__init__()
        node_types, edge_types = metadata
        self.node_types = list(node_types)
        self.edge_types = list(edge_types)
        self.use_attention = use_attention
        self.rel_lins = nn.ModuleDict({
            self._key(et): nn.Linear(in_dims[et[0]], out_dim, bias=False)
            for et in self.edge_types
        })
        self.self_lins = nn.ModuleDict({
            nt: nn.Linear(in_dims[nt], out_dim) for nt in self.node_types
        })
        # One learnable logit for the self term (per node type) and one per
        # relation; softmax over {self + relations into a node type} gives the
        # relation-level attention weights.
        self.self_logit = nn.ParameterDict({
            nt: nn.Parameter(torch.zeros(())) for nt in self.node_types
        })
        self.rel_logit = nn.ParameterDict({
            self._key(et): nn.Parameter(torch.zeros(())) for et in self.edge_types
        })

    @staticmethod
    def _key(edge_type) -> str:
        return "__".join(edge_type)

    def reset_parameters(self) -> None:
        for layer in self.rel_lins.values():
            layer.reset_parameters()
        for layer in self.self_lins.values():
            layer.reset_parameters()
        for p in self.self_logit.values():
            nn.init.zeros_(p)
        for p in self.rel_logit.values():
            nn.init.zeros_(p)

    def forward(self, x_dict, edge_index_dict, num_nodes_dict):
        self_out = {nt: self.self_lins[nt](x_dict[nt]) for nt in self.node_types}
        # collected (logit, value) contributions per destination node type
        contribs: dict[str, list] = {nt: [(self.self_logit[nt], self_out[nt])]
                                     for nt in self.node_types}

        for edge_type, edge_index in edge_index_dict.items():
            src_type, _, dst_type = edge_type
            src, dst = edge_index
            src_x = x_dict[src_type]
            agg = src_x.new_zeros((num_nodes_dict[dst_type], src_x.size(-1)))
            deg = src_x.new_zeros((num_nodes_dict[dst_type], 1))
            agg.index_add_(0, dst, src_x[src])
            deg.index_add_(0, dst, torch.ones((dst.numel(), 1), dtype=src_x.dtype, device=src_x.device))
            agg = agg / deg.clamp(min=1.0)
            key = self._key(edge_type)
            contribs[dst_type].append((self.rel_logit[key], self.rel_lins[key](agg)))

        out = {}
        for nt, items in contribs.items():
            if self.use_attention and len(items) > 1:
                logits = torch.stack([lg for lg, _ in items])
                weights = torch.softmax(logits, dim=0)
                out[nt] = sum(w * v for w, (_, v) in zip(weights, items))
            else:
                out[nt] = sum(v for _, v in items) / len(items)
        return out


class HeteroRecommender(nn.Module):
    def __init__(
        self,
        metadata,
        num_authors: int,
        num_papers: int,
        paper_in_dim: int,
        hidden_dim: int = 64,
        out_dim: int = 64,
        author_in_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
        use_attention: bool = True,
        author_feat_init: torch.Tensor | None = None,
        jk: bool = False,
        extra_feat_dim: int = 0,
        feat_residual: bool = False,
        feat_init_weights: list[float] | None = None,
    ):
        super().__init__()
        self.num_nodes_dict = {"author": num_authors, "paper": num_papers}
        self.dropout = dropout
        self.jk = jk
        self.extra_feat_dim = int(extra_feat_dim)
        self.feat_residual = bool(feat_residual)

        self.author_emb = nn.Embedding(num_authors, author_in_dim)
        self.paper_lin = nn.Linear(paper_in_dim, author_in_dim)

        # Optional content-based prior for authors: a fixed (num_authors,
        # paper_in_dim) tensor of each author's mean referenced-paper feature,
        # projected and added to the learnable embedding. This warm-starts
        # cold-start authors (few/no training links) with semantic content.
        if author_feat_init is not None:
            self.register_buffer("author_feat", author_feat_init)
            self.author_feat_lin = nn.Linear(paper_in_dim, author_in_dim)
        else:
            self.author_feat = None
            self.author_feat_lin = None

        dims = [author_in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            in_d = dims[i]
            self.convs.append(
                HeteroMeanConv(metadata, {"author": in_d, "paper": in_d}, dims[i + 1],
                               use_attention=use_attention)
            )

        # Jumping Knowledge: concat every layer's output (per node type) and
        # project to ``out_dim``. Mitigates over-smoothing and lets the decoder
        # see both shallow (content) and deep (structure) representations.
        if jk:
            jk_in = sum(dims[1:])  # hidden*(L-1) + out_dim
            self.jk_lins = nn.ModuleDict({
                nt: nn.Linear(jk_in, out_dim) for nt in self.num_nodes_dict
            })
        else:
            self.jk_lins = None

        # SEAL-style feature fusion: pairwise structural/content heuristics that
        # the message-passing encoder provably cannot represent are fed straight
        # into the decoder.
        #
        # Two fusion modes:
        #  * concat (default): [h_a,h_p,h_a*h_p,|h_a-h_p|, BN(feats)] -> MLP -> logit.
        #  * residual: logit = w.feats (linear head init to the known-good blend)
        #    + alpha * MLP(embeddings), with alpha init 0. The model then STARTS at
        #    the structural blend and learns an additive GNN correction, so honest
        #    val_random selection can only improve on (never regress below) the
        #    heuristic -- the path that the plain concat fusion failed to find.
        if self.extra_feat_dim > 0 and not self.feat_residual:
            self.feat_bn = nn.BatchNorm1d(self.extra_feat_dim)
        else:
            self.feat_bn = None

        if self.feat_residual and self.extra_feat_dim > 0:
            self.feat_head = nn.Linear(self.extra_feat_dim, 1, bias=True)
            self.gnn_gate = nn.Parameter(torch.zeros(()))
            dec_in = 4 * out_dim
        else:
            self.feat_head = None
            self.gnn_gate = None
            dec_in = 4 * out_dim + self.extra_feat_dim

        self.decoder = nn.Sequential(
            nn.Linear(dec_in, out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, 1),
        )
        self.reset_parameters()
        # Initialize the structural head to the supplied blend weights (e.g. the
        # v10 blend) and scale up so the logit has a usable BCE range; the GNN
        # gate starts at 0 so the initial score equals the structural blend.
        if self.feat_head is not None:
            with torch.no_grad():
                if feat_init_weights is not None:
                    w = torch.tensor(feat_init_weights, dtype=torch.float)
                    self.feat_head.weight.copy_(8.0 * w.view(1, -1))
                self.feat_head.bias.zero_()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.author_emb.weight)
        self.paper_lin.reset_parameters()
        if self.author_feat_lin is not None:
            self.author_feat_lin.reset_parameters()
        for conv in self.convs:
            conv.reset_parameters()
        if self.jk_lins is not None:
            for lin in self.jk_lins.values():
                lin.reset_parameters()

    def encode(self, data) -> dict[str, torch.Tensor]:
        author_x = self.author_emb.weight
        if self.author_feat is not None:
            author_x = author_x + self.author_feat_lin(self.author_feat)
        x_dict = {
            "author": author_x,
            "paper": self.paper_lin(data["paper"].x),
        }
        layer_outs = []
        for i, conv in enumerate(self.convs):
            x_dict = conv(x_dict, data.edge_index_dict, self.num_nodes_dict)
            if i < len(self.convs) - 1:
                x_dict = {k: F.dropout(F.relu(v), p=self.dropout, training=self.training)
                          for k, v in x_dict.items()}
            layer_outs.append(x_dict)
        if self.jk_lins is not None:
            x_dict = {
                nt: self.jk_lins[nt](torch.cat([lo[nt] for lo in layer_outs], dim=-1))
                for nt in self.num_nodes_dict
            }
        return x_dict

    def score(self, z_dict, pairs, extra_feat: torch.Tensor | None = None) -> torch.Tensor:
        """Shared scoring used for train/eval/predict. ``pairs``: (2, E) author,paper.

        ``extra_feat`` (E, extra_feat_dim) supplies per-pair structural/content
        heuristics for the fusion decoder; required iff ``extra_feat_dim > 0``.
        Returns raw logits (apply sigmoid for probabilities).
        """
        a = z_dict["author"][pairs[0]]
        p = z_dict["paper"][pairs[1]]
        parts = [a, p, a * p, (a - p).abs()]
        if self.feat_residual and self.extra_feat_dim > 0:
            if extra_feat is None:
                raise ValueError("extra_feat required when extra_feat_dim > 0")
            struct = self.feat_head(extra_feat).squeeze(-1)
            gnn = self.decoder(torch.cat(parts, dim=-1)).squeeze(-1)
            return struct + self.gnn_gate * gnn
        if self.extra_feat_dim > 0:
            if extra_feat is None:
                raise ValueError("extra_feat required when extra_feat_dim > 0")
            parts.append(self.feat_bn(extra_feat))
        return self.decoder(torch.cat(parts, dim=-1)).squeeze(-1)

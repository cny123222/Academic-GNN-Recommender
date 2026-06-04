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
    """Per-relation mean aggregation + relation-specific linear maps.

    Each destination node averages incoming source features per relation, applies
    a relation-specific linear map, and adds a self transform; the result is the
    mean over (self + incoming relations).
    """

    def __init__(self, metadata, in_dims: dict[str, int], out_dim: int):
        super().__init__()
        node_types, edge_types = metadata
        self.node_types = list(node_types)
        self.edge_types = list(edge_types)
        self.rel_lins = nn.ModuleDict({
            self._key(et): nn.Linear(in_dims[et[0]], out_dim, bias=False)
            for et in self.edge_types
        })
        self.self_lins = nn.ModuleDict({
            nt: nn.Linear(in_dims[nt], out_dim) for nt in self.node_types
        })

    @staticmethod
    def _key(edge_type) -> str:
        return "__".join(edge_type)

    def reset_parameters(self) -> None:
        for layer in self.rel_lins.values():
            layer.reset_parameters()
        for layer in self.self_lins.values():
            layer.reset_parameters()

    def forward(self, x_dict, edge_index_dict, num_nodes_dict):
        out = {nt: self.self_lins[nt](x_dict[nt]) for nt in self.node_types}
        rel_count = {nt: 1 for nt in self.node_types}  # self term

        for edge_type, edge_index in edge_index_dict.items():
            src_type, _, dst_type = edge_type
            src, dst = edge_index
            src_x = x_dict[src_type]
            agg = src_x.new_zeros((num_nodes_dict[dst_type], src_x.size(-1)))
            deg = src_x.new_zeros((num_nodes_dict[dst_type], 1))
            agg.index_add_(0, dst, src_x[src])
            deg.index_add_(0, dst, torch.ones((dst.numel(), 1), dtype=src_x.dtype, device=src_x.device))
            agg = agg / deg.clamp(min=1.0)
            out[dst_type] = out[dst_type] + self.rel_lins[self._key(edge_type)](agg)
            rel_count[dst_type] += 1

        return {nt: out[nt] / rel_count[nt] for nt in self.node_types}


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
    ):
        super().__init__()
        self.num_nodes_dict = {"author": num_authors, "paper": num_papers}
        self.dropout = dropout

        self.author_emb = nn.Embedding(num_authors, author_in_dim)
        self.paper_lin = nn.Linear(paper_in_dim, author_in_dim)

        dims = [author_in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            in_d = dims[i]
            self.convs.append(
                HeteroMeanConv(metadata, {"author": in_d, "paper": in_d}, dims[i + 1])
            )

        # Unified decoder: [h_a, h_p, h_a*h_p, |h_a-h_p|] -> scalar logit.
        self.decoder = nn.Sequential(
            nn.Linear(4 * out_dim, out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, 1),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.author_emb.weight)
        self.paper_lin.reset_parameters()
        for conv in self.convs:
            conv.reset_parameters()

    def encode(self, data) -> dict[str, torch.Tensor]:
        x_dict = {
            "author": self.author_emb.weight,
            "paper": self.paper_lin(data["paper"].x),
        }
        for i, conv in enumerate(self.convs):
            x_dict = conv(x_dict, data.edge_index_dict, self.num_nodes_dict)
            if i < len(self.convs) - 1:
                x_dict = {k: F.dropout(F.relu(v), p=self.dropout, training=self.training)
                          for k, v in x_dict.items()}
        return x_dict

    def score(self, z_dict, pairs) -> torch.Tensor:
        """Shared scoring used for train/eval/predict. ``pairs``: (2, E) author,paper.

        Returns raw logits (apply sigmoid for probabilities).
        """
        a = z_dict["author"][pairs[0]]
        p = z_dict["paper"][pairs[1]]
        feats = torch.cat([a, p, a * p, (a - p).abs()], dim=-1)
        return self.decoder(feats).squeeze(-1)

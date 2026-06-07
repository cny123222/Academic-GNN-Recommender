"""Self-supervised graph-learning (SGL) augmentation for the heterogeneous GNN.

Implements the SGL recipe (Wu et al., 2010.10783) adapted to our HeteroData:
generate two stochastically edge-dropped VIEWS of the graph, encode each with the
SAME model, and add an InfoNCE/NT-Xent auxiliary loss that pulls the two views of a
node together and pushes different nodes apart. This regularizes the embeddings
against hub-dominance and edge noise -- a *generalization* lever, and crucially
different from supervised hard-negative mining (which mis-calibrated the random-
negative test). Total loss = L_bce + ssl_weight * L_ssl.

`ssl_weight == 0` -> these helpers are never called, so training is unchanged.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData

# the relations the MAGNN encoder reads; we drop edges on all of them per view
_AUG_RELATIONS = [
    ("author", "ref", "paper"),
    ("paper", "beref", "author"),
    ("paper", "cite", "paper"),
    ("author", "coauthor", "author"),
]


def make_edge_dropout_view(data: HeteroData, drop_p: float) -> HeteroData:
    """Return a new HeteroData sharing node features but with a random ``drop_p``
    fraction of edges removed on every message-passing relation (SGL ED view)."""
    view = HeteroData()
    view["author"].num_nodes = data["author"].num_nodes
    view["paper"].num_nodes = data["paper"].num_nodes
    view["paper"].x = data["paper"].x  # share the (frozen) feature tensor
    for rel in _AUG_RELATIONS:
        ei = data[rel].edge_index
        if drop_p > 0.0 and ei.size(1) > 0:
            keep = torch.rand(ei.size(1), device=ei.device) >= drop_p
            ei = ei[:, keep]
        view[rel].edge_index = ei
    return view


def info_nce(z1: torch.Tensor, z2: torch.Tensor, idx: torch.Tensor,
             tau: float = 0.2) -> torch.Tensor:
    """Symmetric NT-Xent over a sampled batch of nodes.

    ``z1[idx]`` and ``z2[idx]`` are the two views of the same nodes; for node i the
    positive is its other view and the negatives are the other in-batch nodes.
    """
    a = F.normalize(z1[idx], dim=-1)
    b = F.normalize(z2[idx], dim=-1)
    logits = (a @ b.t()) / tau                       # (N, N)
    labels = torch.arange(a.size(0), device=a.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def ssl_loss(model, data, drop_p: float, batch: int, tau: float) -> torch.Tensor:
    """Two edge-dropout views -> NT-Xent on a sampled batch of authors and papers."""
    z1 = model.encode(make_edge_dropout_view(data, drop_p))
    z2 = model.encode(make_edge_dropout_view(data, drop_p))
    dev = z1["author"].device
    na, npp = z1["author"].size(0), z1["paper"].size(0)
    ia = torch.randperm(na, device=dev)[:min(batch, na)]
    ip = torch.randperm(npp, device=dev)[:min(batch, npp)]
    return info_nce(z1["author"], z2["author"], ia, tau) + \
        info_nce(z1["paper"], z2["paper"], ip, tau)

"""MAGNN-style metapath-aggregated heterogeneous GNN (from scratch).

This is a *GNN-dominant* recommender: instead of bolting fixed structural
heuristics onto a decoder (the residual-fusion ``HeteroRecommender``), the model
**learns** the metapath aggregation internally, including a learnable analogue of
the ``1/deg`` hub down-weighting (``metapath_ra``) that we proved is the key
citation signal.

Design (tractable MAGNN for an 80k-paper graph):
  * Type-specific projection of paper content + author embedding/content init.
  * Intra-metapath aggregation = **attention-weighted sparse propagation per
    relation hop** (GAT-style), with a *learnable degree term* in the attention
    logit so the model can discover the RA-style hub penalty (down-weight
    intermediate hub papers) rather than having it hard-coded.
      - Papers: multi-hop attention over the (undirected) citation graph
        -> citation-aware paper embedding ``z_P`` (the ``P-cite-P`` metapath).
      - Authors: attention over their referenced papers' citation-aware
        embeddings (the ``A-ref-P-cite-P`` metapath, == metapath_ra in spirit).
      - (Phase 2) Authors also aggregate collaborators (``A-coauthor-A``).
  * Inter-metapath **semantic attention** (HAN/MAGNN-style) to weight the author
    metapaths when more than one is enabled.
  * MLP decoder over ``[z_A, z_P, z_A*z_P, |z_A-z_P|]`` (same as ``hgnn.score``).

``score(z_dict, pairs)`` mirrors ``HeteroRecommender.score`` so the existing
train / eval / predict harness logic transfers directly. An optional
``extra_feat`` residual head (``feat_residual``) is supported for a Phase 3
leaderboard fusion, defaulting OFF so the GNN drives the prediction.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import softmax as scatter_softmax


def _standardized_logdeg(src_idx: torch.Tensor, num_src: int) -> torch.Tensor:
    """Per-node standardized log-degree (count of out-edges in ``src_idx``).

    Returned as a (num_src,) tensor, standardized to zero mean / unit std so the
    learnable degree coefficient in the attention logit operates on a stable
    scale. This is the raw material the model uses to learn a hub down-weighting.
    """
    deg = torch.zeros(num_src, device=src_idx.device)
    deg.index_add_(0, src_idx, torch.ones_like(src_idx, dtype=torch.float))
    ld = torch.log(deg.clamp(min=1.0))
    mean = ld.mean()
    std = ld.std().clamp(min=1e-6)
    return (ld - mean) / std


class MetapathAttnConv(nn.Module):
    """Multi-head attention-weighted propagation along ONE relation (src -> dst).

    Attention logit for edge ``(j -> i)`` (head h)::

        e_ij^h = LeakyReLU( a_src^h . (W_src x_j) + a_dst^h . (W_dst x_i)
                            + gamma^h * logdeg(j) )

    softmax-normalized over the in-neighbours of ``i`` (scatter softmax over the
    destination index). The ``gamma * logdeg`` term is the **learnable hub
    weighting**: a negative ``gamma`` down-weights high-degree source nodes,
    recovering the resource-allocation ``1/deg`` penalty -- but learned, and
    modulated by content attention, rather than fixed.
    """

    def __init__(self, in_dim: int, out_dim: int, heads: int = 4,
                 dropout: float = 0.2, use_degree: bool = True,
                 neg_slope: float = 0.2):
        super().__init__()
        assert out_dim % heads == 0, "out_dim must be divisible by heads"
        self.heads = heads
        self.out_dim = out_dim
        self.head_dim = out_dim // heads
        self.dropout = dropout
        self.neg_slope = neg_slope
        self.use_degree = use_degree

        self.lin_src = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_dst = nn.Linear(in_dim, out_dim, bias=False)
        self.att_src = nn.Parameter(torch.empty(1, heads, self.head_dim))
        self.att_dst = nn.Parameter(torch.empty(1, heads, self.head_dim))
        if use_degree:
            self.deg_coef = nn.Parameter(torch.zeros(heads))
        else:
            self.register_parameter("deg_coef", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.lin_src.reset_parameters()
        self.lin_dst.reset_parameters()
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)
        if self.deg_coef is not None:
            nn.init.zeros_(self.deg_coef)

    def forward(self, x_src: torch.Tensor, x_dst: torch.Tensor,
                edge_index: torch.Tensor, num_dst: int,
                src_logdeg: torch.Tensor | None = None) -> torch.Tensor:
        H, D = self.heads, self.head_dim
        h_src = self.lin_src(x_src).view(-1, H, D)
        h_dst = self.lin_dst(x_dst).view(-1, H, D)
        src, dst = edge_index[0], edge_index[1]

        a_src = (h_src * self.att_src).sum(dim=-1)   # (N_src, H)
        a_dst = (h_dst * self.att_dst).sum(dim=-1)   # (N_dst, H)
        e = a_src[src] + a_dst[dst]                  # (E, H)
        if self.use_degree and src_logdeg is not None:
            e = e + self.deg_coef.view(1, H) * src_logdeg[src].view(-1, 1)
        e = F.leaky_relu(e, self.neg_slope)
        alpha = scatter_softmax(e, dst, num_nodes=num_dst)        # (E, H)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        msg = h_src[src] * alpha.unsqueeze(-1)        # (E, H, D)
        out = h_src.new_zeros((num_dst, H, D))
        out.index_add_(0, dst, msg)
        return out.reshape(num_dst, self.out_dim)


class SemanticAttention(nn.Module):
    """HAN/MAGNN inter-metapath attention: weight & fuse per-metapath embeddings.

    Given ``M`` embeddings ``z^m`` (each (N, d)) for one node type, computes a
    scalar importance ``beta_m = softmax_m( mean_i q . tanh(W z^m_i + b) )`` and
    returns ``sum_m beta_m z^m``. Lets the model learn which metapath matters.
    """

    def __init__(self, dim: int, hidden: int = 64):
        super().__init__()
        self.proj = nn.Linear(dim, hidden)
        self.q = nn.Linear(hidden, 1, bias=False)

    def forward(self, zs: list[torch.Tensor]) -> torch.Tensor:
        if len(zs) == 1:
            return zs[0]
        stacked = torch.stack(zs, dim=0)                  # (M, N, d)
        w = self.q(torch.tanh(self.proj(stacked))).mean(dim=1)   # (M, 1)
        beta = torch.softmax(w, dim=0).view(-1, 1, 1)     # (M, 1, 1)
        return (beta * stacked).sum(dim=0)                # (N, d)


class MetapathGNN(nn.Module):
    """Metapath-aggregated heterogeneous GNN recommender.

    Phase 1 (default): citation-hop paper encoder + ``A-ref-P`` author encoder.
    Phase 2: set ``use_coauthor=True`` to add ``A-coauthor-A`` with semantic
    attention over the author metapaths.
    """

    def __init__(
        self,
        num_authors: int,
        num_papers: int,
        paper_in_dim: int,
        hidden: int = 128,
        out_dim: int | None = None,
        author_in_dim: int = 256,
        cite_hops: int = 2,
        heads: int = 4,
        dropout: float = 0.3,
        use_degree: bool = True,
        use_coauthor: bool = False,
        l2_normalize: bool = False,
        author_feat_init: torch.Tensor | None = None,
        extra_feat_dim: int = 0,
        feat_residual: bool = False,
        feat_init_weights: list[float] | None = None,
    ):
        super().__init__()
        out_dim = out_dim or hidden
        self.num_nodes_dict = {"author": num_authors, "paper": num_papers}
        self.hidden = hidden
        self.out_dim = out_dim
        self.dropout = dropout
        self.use_degree = use_degree
        self.use_coauthor = use_coauthor
        self.l2_normalize = bool(l2_normalize)
        self.extra_feat_dim = int(extra_feat_dim)
        self.feat_residual = bool(feat_residual)

        # ---- type-specific projections ----
        self.paper_proj = nn.Linear(paper_in_dim, hidden)
        self.author_emb = nn.Embedding(num_authors, author_in_dim)
        self.author_proj = nn.Linear(author_in_dim, hidden)
        if author_feat_init is not None:
            self.register_buffer("author_feat", author_feat_init)
            self.author_feat_proj = nn.Linear(paper_in_dim, hidden)
        else:
            self.author_feat = None
            self.author_feat_proj = None

        # ---- intra-metapath: paper citation encoder (multi-hop attention) ----
        self.cite_convs = nn.ModuleList()
        self.cite_self = nn.ModuleList()
        for i in range(cite_hops):
            d_in = hidden
            d_out = hidden if i < cite_hops - 1 else out_dim
            self.cite_convs.append(
                MetapathAttnConv(d_in, d_out, heads=heads, dropout=dropout,
                                 use_degree=use_degree)
            )
            self.cite_self.append(nn.Linear(d_in, d_out))

        # ---- intra-metapath: author <- referenced papers (A-ref-P) ----
        self.aref_conv = MetapathAttnConv(out_dim, out_dim, heads=heads,
                                          dropout=dropout, use_degree=use_degree)
        self.aref_self = nn.Linear(hidden, out_dim)

        # ---- (Phase 2) author <- collaborators (A-coauthor-A) ----
        if use_coauthor:
            self.coauthor_conv = MetapathAttnConv(hidden, out_dim, heads=heads,
                                                  dropout=dropout,
                                                  use_degree=use_degree)
            self.author_semantic = SemanticAttention(out_dim, hidden=out_dim)
        else:
            self.coauthor_conv = None
            self.author_semantic = None

        # ---- heuristic-into-GNN fusion (Phase 3) ----
        # Two ways to feed the explicit structural metapath scores into the GNN:
        #  * residual: logit = struct_head(feats, init to v10 blend) + gate*MLP(emb),
        #    gate init 0 -> STARTS at the heuristic, GNN learns an additive correction.
        #  * concat: decoder MLP sees [emb parts, BN(feats)] jointly and can combine
        #    them NON-linearly (use the heuristic's sharp boundary where it helps and
        #    the GNN's superior ranking elsewhere) -- a convex blend cannot do this.
        # Either way the whole model is one GNN whose output drives the score.
        self.feat_bn = None
        if self.feat_residual and self.extra_feat_dim > 0:
            self.feat_head = nn.Linear(self.extra_feat_dim, 1, bias=True)
            self.gnn_gate = nn.Parameter(torch.zeros(()))
            dec_in = 4 * out_dim
        elif self.extra_feat_dim > 0:
            self.feat_head = None
            self.gnn_gate = None
            self.feat_bn = nn.BatchNorm1d(self.extra_feat_dim)
            dec_in = 4 * out_dim + self.extra_feat_dim
        else:
            self.feat_head = None
            self.gnn_gate = None
            dec_in = 4 * out_dim

        self.decoder = nn.Sequential(
            nn.Linear(dec_in, out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, 1),
        )

        self.reset_parameters()
        if self.feat_head is not None:
            with torch.no_grad():
                if feat_init_weights is not None:
                    w = torch.tensor(feat_init_weights, dtype=torch.float)
                    self.feat_head.weight.copy_(8.0 * w.view(1, -1))
                self.feat_head.bias.zero_()

        # degree caches keyed by relation name (filled lazily per graph)
        self._deg_cache: dict[str, torch.Tensor] = {}

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.author_emb.weight)
        self.paper_proj.reset_parameters()
        self.author_proj.reset_parameters()
        if self.author_feat_proj is not None:
            self.author_feat_proj.reset_parameters()
        for c in self.cite_convs:
            c.reset_parameters()
        for s in self.cite_self:
            s.reset_parameters()
        self.aref_conv.reset_parameters()
        self.aref_self.reset_parameters()
        if self.coauthor_conv is not None:
            self.coauthor_conv.reset_parameters()

    def _logdeg(self, key: str, src_idx: torch.Tensor, num_src: int) -> torch.Tensor:
        """Cache standardized source log-degree per relation (graph is fixed)."""
        if not self.use_degree:
            return None
        cached = self._deg_cache.get(key)
        if cached is None or cached.numel() != num_src:
            cached = _standardized_logdeg(src_idx, num_src)
            self._deg_cache[key] = cached
        return cached

    def encode(self, data) -> dict[str, torch.Tensor]:
        A = self.num_nodes_dict["author"]
        P = self.num_nodes_dict["paper"]

        hp = self.paper_proj(data["paper"].x)
        ha = self.author_proj(self.author_emb.weight)
        if self.author_feat is not None:
            ha = ha + self.author_feat_proj(self.author_feat)

        # paper citation encoder (P-cite-P, multi-hop learned hub-weighted)
        cite_ei = data["paper", "cite", "paper"].edge_index
        cite_ld = self._logdeg("cite", cite_ei[0], P)
        for i, (conv, self_lin) in enumerate(zip(self.cite_convs, self.cite_self)):
            m = conv(hp, hp, cite_ei, P, cite_ld)
            hp = self_lin(hp) + m
            if i < len(self.cite_convs) - 1:
                hp = F.dropout(F.relu(hp), p=self.dropout, training=self.training)
        zP = hp  # citation-aware paper embeddings

        # author from referenced papers (A-ref-P-cite-P via zP), beref: paper->author
        ha_out = self.aref_self(ha)  # author self-transform to out_dim
        beref_ei = data["paper", "beref", "author"].edge_index
        beref_ld = self._logdeg("beref", beref_ei[0], P)
        zA_ref = self.aref_conv(zP, ha_out, beref_ei, A, beref_ld) + ha_out

        author_metapaths = [zA_ref]
        if self.coauthor_conv is not None:
            co_ei = data["author", "coauthor", "author"].edge_index
            co_ld = self._logdeg("coauthor", co_ei[0], A)
            zA_co = self.coauthor_conv(ha, ha, co_ei, A, co_ld)
            author_metapaths.append(zA_co)

        if self.author_semantic is not None and len(author_metapaths) > 1:
            zA = self.author_semantic(author_metapaths)
        else:
            zA = author_metapaths[0]

        if self.l2_normalize:
            # project onto the unit sphere -- standard in recsys; sharpens the
            # score distribution near the decision boundary (better calibration).
            zA = F.normalize(zA, dim=-1)
            zP = F.normalize(zP, dim=-1)

        return {"author": zA, "paper": zP}

    def score(self, z_dict, pairs, extra_feat: torch.Tensor | None = None) -> torch.Tensor:
        a = z_dict["author"][pairs[0]]
        p = z_dict["paper"][pairs[1]]
        parts = [a, p, a * p, (a - p).abs()]
        if self.feat_residual and self.feat_head is not None:
            if extra_feat is None:
                raise ValueError("extra_feat required when feat_residual is set")
            gnn = self.decoder(torch.cat(parts, dim=-1)).squeeze(-1)
            struct = self.feat_head(extra_feat).squeeze(-1)
            return struct + self.gnn_gate * gnn
        if self.feat_bn is not None:
            if extra_feat is None:
                raise ValueError("extra_feat required when extra_feat_dim > 0")
            parts.append(self.feat_bn(extra_feat))
        return self.decoder(torch.cat(parts, dim=-1)).squeeze(-1)

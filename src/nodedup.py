"""NodeDup cold-start augmentation (Guo et al., 2402.09711) for author cold-start.

Low-degree authors (few referenced papers) get poor GNN embeddings because their
A-ref-P-cite-P aggregation has almost no support. NodeDup duplicates each low-degree
author into a twin that shares its referenced papers, and links the original to the
twin with a coauthor edge. The twin acts as an extra consistent neighbour during
message passing, improving cold-author embeddings without touching high-degree authors
(the paper reports large isolated/low-degree gains, ~0 change for warm nodes).

We append twins at indices ``[num_authors, num_authors + n_cold)`` so the ORIGINAL
author ids (which the scorer uses) are unchanged. Returns the augmented graph plus an
extended author-feature-init tensor.
"""
from __future__ import annotations

import numpy as np
import torch

from .data import RawData, build_hetero_data


def make_nodedup_graph(
    raw: RawData,
    ref_edges: np.ndarray,
    author_feat_init: torch.Tensor,
    tau: int,
    device=None,
):
    """Return (data, aug_num_authors, aug_author_feat_init).

    ``ref_edges`` are the author->paper edges exposed for message passing (the
    reduced/honest train graph). ``author_feat_init`` is the (num_authors, feat_dim)
    mean-referenced-paper init; twins copy their original's row. ``tau`` = max
    ref-degree to be considered cold (twin only authors with 1..tau refs).
    """
    A = raw.num_authors
    deg = np.bincount(ref_edges[:, 0].astype(np.int64), minlength=A)
    cold = np.where((deg >= 1) & (deg <= tau))[0]
    n_new = len(cold)
    if n_new == 0:
        data = build_hetero_data(raw, ref_edges=ref_edges, device=device)
        return data, A, author_feat_init

    dup_ids = np.arange(A, A + n_new, dtype=np.int64)
    a2dup = {int(a): int(d) for a, d in zip(cold, dup_ids)}

    # twin inherits the original's referenced papers
    mask = np.isin(ref_edges[:, 0], cold)
    cold_refs = ref_edges[mask]
    dup_src = np.fromiter((a2dup[int(a)] for a in cold_refs[:, 0]), dtype=np.int64, count=len(cold_refs))
    dup_refs = np.column_stack([dup_src, cold_refs[:, 1]])
    aug_ref = np.concatenate([ref_edges, dup_refs], axis=0)

    # link original <-> twin via the coauthor relation (undirected added in builder)
    dup_co = np.column_stack([cold, dup_ids])
    aug_co = np.concatenate([raw.coauthor, dup_co], axis=0)

    aug_A = A + n_new
    data = build_hetero_data(
        raw, ref_edges=aug_ref, device=device,
        coauthor_edges=aug_co, num_authors=aug_A,
    )
    aug_feat = torch.cat([author_feat_init, author_feat_init[torch.as_tensor(cold, dtype=torch.long)]], dim=0)
    return data, aug_A, aug_feat

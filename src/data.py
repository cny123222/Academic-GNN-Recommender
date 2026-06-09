"""Data loading and heterogeneous graph construction.

Ports the starter notebook's reading / graph-building logic into reusable
functions. The key design choice: ``build_hetero_data`` takes the *training*
author->paper edges as an explicit argument so that, when we later hold out a
validation set, those held-out positives never leak into message passing.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pickle as pkl
import torch

from . import config

if TYPE_CHECKING:
    from torch_geometric.data import HeteroData


def read_txt(path: Path) -> np.ndarray:
    """Read a whitespace-separated integer edge list into an (N, 2) array."""
    rows: list[list[int]] = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append([int(x) for x in line.split()])
    if not rows:
        return np.zeros((0, 2), dtype=np.int64)
    return np.asarray(rows, dtype=np.int64)


@dataclass
class RawData:
    citation: np.ndarray        # (E_c, 2) paper -> paper (directed)
    train_refs: np.ndarray      # (E_r, 2) author -> paper, all known positives
    test_refs: np.ndarray       # (E_t, 2) author -> paper pairs to predict
    coauthor: np.ndarray        # (E_a, 2) author -- author
    paper_feature: torch.Tensor  # (num_papers, feat_dim)
    num_authors: int
    num_papers: int

    @property
    def feat_dim(self) -> int:
        return int(self.paper_feature.size(-1))


def load_raw(data_dir: Path | None = None) -> RawData:
    """Load every raw file and infer node counts."""
    data_dir = data_dir or config.resolve_data_dir()

    citation = read_txt(data_dir / config.CITE_FILE)
    train_refs = read_txt(data_dir / config.TRAIN_REF_FILE)
    test_refs = read_txt(data_dir / config.TEST_REF_FILE)
    coauthor = read_txt(data_dir / config.COAUTHOR_FILE)

    with open(data_dir / config.FEATURE_FILE, "rb") as f:
        paper_feature = pkl.load(f)
    paper_feature = torch.as_tensor(paper_feature, dtype=torch.float)

    def _max(arr: np.ndarray, col: int) -> int:
        return int(arr[:, col].max()) if arr.size else -1

    num_authors = (
        max(
            _max(train_refs, 0),
            _max(test_refs, 0),
            _max(coauthor, 0),
            _max(coauthor, 1),
        )
        + 1
    )
    num_papers = (
        max(
            _max(citation, 0),
            _max(citation, 1),
            _max(train_refs, 1),
            _max(test_refs, 1),
            paper_feature.size(0) - 1,
        )
        + 1
    )

    # Pad / trim paper features so row i corresponds to paper id i.
    if paper_feature.size(0) < num_papers:
        pad = torch.zeros(
            num_papers - paper_feature.size(0),
            paper_feature.size(1),
            dtype=paper_feature.dtype,
        )
        paper_feature = torch.cat([paper_feature, pad], dim=0)
    elif paper_feature.size(0) > num_papers:
        paper_feature = paper_feature[:num_papers]

    return RawData(
        citation=citation,
        train_refs=train_refs,
        test_refs=test_refs,
        coauthor=coauthor,
        paper_feature=paper_feature,
        num_authors=num_authors,
        num_papers=num_papers,
    )


def build_hetero_data(
    raw: RawData,
    ref_edges: np.ndarray | None = None,
    device: torch.device | None = None,
    coauthor_edges: np.ndarray | None = None,
    num_authors: int | None = None,
) -> "HeteroData":
    """Construct a ``HeteroData`` graph.

    ``ref_edges`` is the set of author->paper positives to expose for message
    passing (defaults to all training refs). Citation and coauthor edges are
    made undirected by adding reverse edges, matching the starter code.

    ``coauthor_edges`` / ``num_authors`` override the defaults so callers (e.g.
    NodeDup augmentation) can inject duplicate author nodes + extra coauthor links.
    """
    if ref_edges is None:
        ref_edges = raw.train_refs
    if coauthor_edges is None:
        coauthor_edges = raw.coauthor
    if num_authors is None:
        num_authors = raw.num_authors

    from torch_geometric.data import HeteroData

    ref_t = torch.as_tensor(ref_edges, dtype=torch.long)
    cite_t = torch.as_tensor(raw.citation, dtype=torch.long)
    coauthor_t = torch.as_tensor(coauthor_edges, dtype=torch.long)

    data = HeteroData()
    data["author"].num_nodes = num_authors
    data["paper"].num_nodes = raw.num_papers
    data["paper"].x = raw.paper_feature

    # author -> paper and the reverse relation for two-way message passing.
    data["author", "ref", "paper"].edge_index = ref_t.t().contiguous()
    data["paper", "beref", "author"].edge_index = ref_t[:, [1, 0]].t().contiguous()

    # citation (paper->paper) and coauthor (author--author) as undirected.
    data["paper", "cite", "paper"].edge_index = torch.cat(
        [cite_t, cite_t[:, [1, 0]]], dim=0
    ).t().contiguous()
    data["author", "coauthor", "author"].edge_index = torch.cat(
        [coauthor_t, coauthor_t[:, [1, 0]]], dim=0
    ).t().contiguous()

    if device is not None:
        data = data.to(device)
    return data


def describe(raw: RawData) -> str:
    """Human-readable summary used for sanity-checking counts."""
    lines = [
        f"authors:          {raw.num_authors}",
        f"papers:           {raw.num_papers}",
        f"feature dim:      {raw.feat_dim}",
        f"citation edges:   {len(raw.citation)}",
        f"train refs (pos): {len(raw.train_refs)}",
        f"test pairs:       {len(raw.test_refs)}",
        f"coauthor edges:   {len(raw.coauthor)}",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raw = load_raw()
    print(describe(raw))
    data = build_hetero_data(raw)
    print(data)
    print("metadata:", data.metadata())

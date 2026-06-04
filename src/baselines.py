"""Simple but informative baselines.

Every baseline exposes the same interface::

    b = SomeBaseline()
    b.fit(raw, train_pos)
    scores = b.score(pairs)          # pairs: (N, 2) int array -> (N,) float

so they plug directly into ``metrics.evaluate`` and ``predict.write_submission``.
Scores are continuous; thresholding happens later via validation tuning.
"""
from __future__ import annotations

import numpy as np
import torch

from .data import RawData


def _group_targets(pairs: np.ndarray, num_src: int) -> dict[int, np.ndarray]:
    if pairs.size == 0:
        return {}
    src, dst = pairs[:, 0], pairs[:, 1]
    order = np.argsort(src, kind="stable")
    src_s, dst_s = src[order], dst[order]
    uniq, starts = np.unique(src_s, return_index=True)
    ends = np.append(starts[1:], len(src_s))
    return {int(u): dst_s[s:e] for u, s, e in zip(uniq, starts, ends)}


class Baseline:
    name = "baseline"

    def fit(self, raw: RawData, train_pos: np.ndarray) -> "Baseline":  # noqa: D401
        raise NotImplementedError

    def score(self, pairs: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class PopularityBaseline(Baseline):
    """Score = how often the paper was referenced in training (author-agnostic)."""

    name = "popularity"

    def fit(self, raw: RawData, train_pos: np.ndarray) -> "PopularityBaseline":
        pop = np.zeros(raw.num_papers, dtype=np.float64)
        np.add.at(pop, train_pos[:, 1], 1.0)
        # log1p compresses the heavy tail; keeps ordering, plays nicer in ensembles.
        self.paper_pop = np.log1p(pop)
        return self

    def score(self, pairs: np.ndarray) -> np.ndarray:
        return self.paper_pop[pairs[:, 1]]


class FeatureSimilarityBaseline(Baseline):
    """Author profile = mean of referenced paper features; score = cosine sim."""

    name = "feature_sim"

    def fit(self, raw: RawData, train_pos: np.ndarray) -> "FeatureSimilarityBaseline":
        feat = raw.paper_feature  # (P, D) torch float
        num_authors = raw.num_authors
        dim = feat.size(1)

        profile = torch.zeros(num_authors, dim)
        count = torch.zeros(num_authors, 1)
        a_idx = torch.as_tensor(train_pos[:, 0], dtype=torch.long)
        p_idx = torch.as_tensor(train_pos[:, 1], dtype=torch.long)
        profile.index_add_(0, a_idx, feat[p_idx])
        count.index_add_(0, a_idx, torch.ones(len(a_idx), 1))
        profile = profile / count.clamp(min=1.0)

        self.author_profile = torch.nn.functional.normalize(profile, dim=1)
        self.paper_feat = torch.nn.functional.normalize(feat, dim=1)
        return self

    def score(self, pairs: np.ndarray, batch_size: int = 500_000) -> np.ndarray:
        a = torch.as_tensor(pairs[:, 0], dtype=torch.long)
        p = torch.as_tensor(pairs[:, 1], dtype=torch.long)
        out = np.empty(len(pairs), dtype=np.float64)
        for start in range(0, len(pairs), batch_size):
            sl = slice(start, start + batch_size)
            va = self.author_profile[a[sl]]
            vp = self.paper_feat[p[sl]]
            out[sl] = (va * vp).sum(dim=1).numpy()
        return out


class GraphHeuristicBaseline(Baseline):
    """Common-neighbour style score combining coauthor and citation evidence.

    For a candidate (author a, paper p):
      * ``coauthor_signal`` = how many of a's coauthors referenced p, and
      * ``citation_signal`` = how many of a's own papers are citation neighbours
        of p.
    """

    name = "graph_heuristic"

    def fit(self, raw: RawData, train_pos: np.ndarray) -> "GraphHeuristicBaseline":
        self.num_papers = raw.num_papers
        self._ref_keys = set(
            (train_pos[:, 0].astype(np.int64) * np.int64(raw.num_papers)
             + train_pos[:, 1].astype(np.int64)).tolist()
        )
        self.author_papers = _group_targets(train_pos, raw.num_authors)
        und_coauthor = np.concatenate([raw.coauthor, raw.coauthor[:, [1, 0]]], axis=0)
        self.coauthors = _group_targets(und_coauthor, raw.num_authors)
        und_cite = np.concatenate([raw.citation, raw.citation[:, [1, 0]]], axis=0)
        cite_groups = _group_targets(und_cite, raw.num_papers)
        self.cite_nbrs = {k: set(v.tolist()) for k, v in cite_groups.items()}
        self._empty = np.zeros(0, dtype=np.int64)
        return self

    def score(self, pairs: np.ndarray) -> np.ndarray:
        P = self.num_papers
        ref = self._ref_keys
        out = np.empty(len(pairs), dtype=np.float64)
        for i in range(len(pairs)):
            a = int(pairs[i, 0])
            p = int(pairs[i, 1])
            co = self.coauthors.get(a, self._empty)
            coauthor_signal = 0
            if co.size:
                base = co.astype(np.int64) * P + p
                coauthor_signal = int(sum(1 for k in base.tolist() if k in ref))
            cn = self.cite_nbrs.get(p)
            citation_signal = 0
            if cn:
                ap = self.author_papers.get(a, self._empty)
                if ap.size:
                    citation_signal = int(sum(1 for q in ap.tolist() if q in cn))
            out[i] = coauthor_signal + citation_signal
        return out


BASELINES: dict[str, type[Baseline]] = {
    PopularityBaseline.name: PopularityBaseline,
    FeatureSimilarityBaseline.name: FeatureSimilarityBaseline,
    GraphHeuristicBaseline.name: GraphHeuristicBaseline,
}

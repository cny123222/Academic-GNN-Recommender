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
import scipy.sparse as sp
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


class StructuralBaseline(Baseline):
    """Vectorized structural link-prediction scores over two common-neighbour paths.

    For a candidate (author ``a``, paper ``p``) we accumulate evidence along:
      * the **coauthor path** ``a -coauthor- c -referenced- p`` (common neighbour
        is author ``c``), and
      * the **citation path** ``a -referenced- q -cites- p`` (common neighbour is
        paper ``q``).

    Each common neighbour is weighted by the chosen index:
      * ``adamic_adar``: ``1 / log(deg)`` -- rare hubs count more,
      * ``resource_allocation``: ``1 / deg`` -- even sharper hub penalty,
      * ``jaccard``: ``|common| / |union|`` -- size-normalized overlap.

    Everything is expressed as sparse matrix products, so scoring the full 2M
    test pairs is fast (grouped per author, one sparse row-matmul each).
    """

    variant = "adamic_adar"
    # metapath_katz hyperparameters (truncated path length + decay); overridable
    # per-instance for tuning on val_random.
    katz_L = 3
    katz_beta = 0.3

    def fit(self, raw: RawData, train_pos: np.ndarray) -> "StructuralBaseline":
        A, P = raw.num_authors, raw.num_papers
        self.num_papers = P

        # author -> paper references (binary)
        R = sp.csr_matrix(
            (np.ones(len(train_pos)), (train_pos[:, 0], train_pos[:, 1])),
            shape=(A, P),
        )
        R.sum_duplicates()
        R.data[:] = 1.0

        # coauthor adjacency (symmetric, binary)
        co = np.concatenate([raw.coauthor, raw.coauthor[:, [1, 0]]], axis=0)
        C = sp.csr_matrix((np.ones(len(co)), (co[:, 0], co[:, 1])), shape=(A, A))
        C.sum_duplicates()
        C.data[:] = 1.0

        # citation adjacency (symmetric, binary)
        ci = np.concatenate([raw.citation, raw.citation[:, [1, 0]]], axis=0)
        Cite = sp.csr_matrix((np.ones(len(ci)), (ci[:, 0], ci[:, 1])), shape=(P, P))
        Cite.sum_duplicates()
        Cite.data[:] = 1.0

        self.R, self.C, self.Cite = R.tocsr(), C.tocsr(), Cite.tocsr()

        # common-neighbour degrees:
        #   coauthor path neighbour = author c -> its reference count
        #   citation path neighbour = paper q -> its citation degree
        self.author_refdeg = np.asarray(R.sum(axis=1)).ravel()   # (A,)
        self.paper_citedeg = np.asarray(Cite.sum(axis=1)).ravel()  # (P,)
        # endpoint sizes (for jaccard unions)
        self.n_coauthors = np.asarray(C.sum(axis=1)).ravel()      # (A,)
        self.n_referencers = np.asarray(R.sum(axis=0)).ravel()    # (P,)

        # inverse-log citation degree, used to down-weight hub papers on
        # multi-hop citation paths (metapath_aa)
        self.w_citedeg = 1.0 / np.log(np.clip(self.paper_citedeg, np.e, None))
        # sharper resource-allocation hub penalty (1/deg) -- separates the 2-hop
        # citation metapath better under macro-F1 than the 1/log (AA) penalty.
        self.w_citedeg_ra = 1.0 / np.clip(self.paper_citedeg, 1.0, None)

        # directed citation graph (paper -> paper) for co-citation /
        # bibliographic-coupling metapaths -- the symmetric Cite above destroys
        # the citation direction that these bibliometric measures rely on.
        if self.variant in ("metapath_cocite", "metapath_bibcoup"):
            cit = raw.citation
            Din = sp.csr_matrix(
                (np.ones(len(cit)), (cit[:, 0], cit[:, 1])), shape=(P, P)
            )
            Din.sum_duplicates(); Din.data[:] = 1.0
            self.Din = Din.tocsr()            # Din[x, q] = x cites q
            self.DinT = Din.T.tocsr()
            outdeg = np.asarray(Din.sum(axis=1)).ravel()   # papers x cites
            indeg = np.asarray(Din.sum(axis=0)).ravel()    # papers citing z
            self.w_out = 1.0 / np.clip(outdeg, 1.0, None)  # tame prolific citers
            self.w_in = 1.0 / np.clip(indeg, 1.0, None)    # tame hub references

        if self.variant in ("adamic_adar", "resource_allocation"):
            if self.variant == "adamic_adar":
                wc = 1.0 / np.log(np.clip(self.author_refdeg, np.e, None))
                wq = 1.0 / np.log(np.clip(self.paper_citedeg, np.e, None))
            else:  # resource_allocation
                wc = 1.0 / np.clip(self.author_refdeg, 1.0, None)
                wq = 1.0 / np.clip(self.paper_citedeg, 1.0, None)
            # fold neighbour weights into the middle of each path product
            self.Cw = C.multiply(wc[np.newaxis, :]).tocsr()       # A x A
            self.Rw = R.multiply(wq[np.newaxis, :]).tocsr()       # A x P
        return self

    def _author_vectors(self, a: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (coauthor_path, citation_path) dense score vectors over papers."""
        if self.variant in ("adamic_adar", "resource_allocation"):
            co_vec = np.asarray((self.Cw[a] @ self.R).todense()).ravel()
            ci_vec = np.asarray((self.Rw[a] @ self.Cite).todense()).ravel()
            return co_vec, ci_vec
        if self.variant == "common_neighbors":
            # raw common-neighbour counts on each channel (unweighted)
            co_vec = np.asarray((self.C[a] @ self.R).todense()).ravel()
            ci_vec = np.asarray((self.R[a] @ self.Cite).todense()).ravel()
            return co_vec, ci_vec
        if self.variant == "metapath_cite2":
            # A-P-P-P: author's referenced papers -> 2-hop citation neighbourhood.
            r1 = self.R[a] @ self.Cite              # 1 x P sparse (1-hop)
            ci_vec = np.asarray((r1 @ self.Cite).todense()).ravel()  # 2-hop
            return np.zeros(self.num_papers, dtype=np.float64), ci_vec
        if self.variant == "metapath_aa":
            # A-P-P-P like metapath_cite2 but each intermediate (1-hop) paper is
            # down-weighted by 1/log(citation degree), so traversal through hub
            # papers (cited by everything) contributes less -- an Adamic-Adar
            # style refinement of the 2-hop citation metapath.
            r1 = self.R[a] @ self.Cite              # 1 x P sparse (1-hop)
            r1w = r1.multiply(self.w_citedeg)       # hub-penalized
            ci_vec = np.asarray((r1w @ self.Cite).todense()).ravel()
            return np.zeros(self.num_papers, dtype=np.float64), ci_vec
        if self.variant == "metapath_ra":
            # A-P-P-P 2-hop citation metapath with a resource-allocation hub
            # penalty (1/deg) on the intermediate paper -- a sharper hub
            # down-weighting than metapath_aa (1/log) that separates better
            # under macro-F1.
            r1 = self.R[a] @ self.Cite              # 1 x P sparse (1-hop)
            r1w = r1.multiply(self.w_citedeg_ra)    # RA hub-penalized
            ci_vec = np.asarray((r1w @ self.Cite).todense()).ravel()
            return np.zeros(self.num_papers, dtype=np.float64), ci_vec
        if self.variant == "metapath_cocite":
            # Co-citation (Small 1973): papers m cited together with the author's
            # references q (path q <- x -> m), each shared citer x down-weighted
            # by 1/out-degree (a paper citing everything is weak evidence).
            v = self.R[a] @ self.DinT               # 1 x P over citing papers x
            vw = v.multiply(self.w_out)
            ci_vec = np.asarray((vw @ self.Din).todense()).ravel()
            return np.zeros(self.num_papers, dtype=np.float64), ci_vec
        if self.variant == "metapath_bibcoup":
            # Bibliographic coupling (Kessler 1963): papers m citing the same
            # references z as the author's references q (path q -> z <- m), each
            # shared reference z down-weighted by 1/in-degree (a hub reference
            # cited by everyone is weak evidence).
            u = self.R[a] @ self.Din                # 1 x P over cited papers z
            uw = u.multiply(self.w_in)
            ci_vec = np.asarray((uw @ self.DinT).todense()).ravel()
            return np.zeros(self.num_papers, dtype=np.float64), ci_vec
        if self.variant == "metapath_katz":
            # Truncated, hub-weighted Katz over the citation graph, seeded by the
            # author's referenced papers: sum over path lengths l=2..L of beta^l
            # times the (hub-down-weighted) count of length-l citation paths from
            # R[a] to p. The l=2 term is proportional to metapath_aa; deeper terms
            # add the global path evidence by which Katz / RWR methods beat
            # distance-2 methods on citation link prediction (Kucuktunc et al.).
            cur = self.R[a] @ self.Cite             # l=1 citation reach (1 x P)
            acc = np.zeros(self.num_papers, dtype=np.float64)
            for l in range(2, self.katz_L + 1):
                cur = cur.multiply(self.w_citedeg)  # down-weight hub papers
                cur = cur @ self.Cite               # one more citation hop
                acc += (self.katz_beta ** l) * np.asarray(cur.todense()).ravel()
            return np.zeros(self.num_papers, dtype=np.float64), acc
        if self.variant == "coauthor_cite":
            # A-A-P-P: papers referenced by the author's coauthors, expanded one
            # citation hop. Reaches papers near the collaboration neighbourhood's
            # reading list -- a collaboration x citation hybrid that the pure
            # coauthor (jaccard co-channel) and pure citation (metapath) paths miss.
            co_refs = self.C[a] @ self.R            # 1 x P (coauthors' references)
            ci_vec = np.asarray((co_refs @ self.Cite).todense()).ravel()
            return np.zeros(self.num_papers, dtype=np.float64), ci_vec
        if self.variant == "metapath_coauthor":
            # A-coauthor-A-cite-P: fraction of the author's coauthors who directly
            # reference paper p. This is the ONLY signal that lights up on
            # citation-"invisible" pairs (no 2-hop citation path / no common paper
            # neighbour): if your collaborators cite p, you very likely would too.
            # diag_rescue_features.py: on the invisible subset its top picks are
            # ~90-100% precise (vs the GNN's ~42% and content's ~22%), so it can
            # rescue invisible-positives without a net macro-F1 loss.
            cn_co = np.asarray((self.C[a] @ self.R).todense()).ravel()  # coauthors citing each paper
            denom = max(float(self.n_coauthors[a]), 1.0)
            return cn_co / denom, np.zeros(self.num_papers, dtype=np.float64)
        # jaccard: counts then size-normalized
        cn_co = np.asarray((self.C[a] @ self.R).todense()).ravel()       # over papers
        cn_ci = np.asarray((self.R[a] @ self.Cite).todense()).ravel()
        union_co = self.n_coauthors[a] + self.n_referencers - cn_co
        co_vec = np.divide(cn_co, union_co, out=np.zeros_like(cn_co), where=union_co > 0)
        # citation union: a's referenced papers + p's citation neighbours - overlap
        n_aref = float(self.author_refdeg[a])
        union_ci = n_aref + self.paper_citedeg - cn_ci
        ci_vec = np.divide(cn_ci, union_ci, out=np.zeros_like(cn_ci), where=union_ci > 0)
        return co_vec, ci_vec

    def score(self, pairs: np.ndarray) -> np.ndarray:
        authors = pairs[:, 0].astype(np.int64)
        papers = pairs[:, 1].astype(np.int64)
        out = np.zeros(len(pairs), dtype=np.float64)
        order = np.argsort(authors, kind="stable")
        a_sorted = authors[order]
        uniq, starts = np.unique(a_sorted, return_index=True)
        ends = np.append(starts[1:], len(a_sorted))
        for a, s, e in zip(uniq.tolist(), starts, ends):
            idx = order[s:e]
            co_vec, ci_vec = self._author_vectors(int(a))
            out[idx] = co_vec[papers[idx]] + ci_vec[papers[idx]]
        return out


class AdamicAdarBaseline(StructuralBaseline):
    name = "adamic_adar"
    variant = "adamic_adar"


class ResourceAllocationBaseline(StructuralBaseline):
    name = "resource_allocation"
    variant = "resource_allocation"


class JaccardBaseline(StructuralBaseline):
    name = "jaccard"
    variant = "jaccard"


class CommonNeighborsBaseline(StructuralBaseline):
    name = "common_neighbors"
    variant = "common_neighbors"


class MetapathCite2Baseline(StructuralBaseline):
    name = "metapath_cite2"
    variant = "metapath_cite2"


class MetapathAABaseline(StructuralBaseline):
    name = "metapath_aa"
    variant = "metapath_aa"


class MetapathRABaseline(StructuralBaseline):
    name = "metapath_ra"
    variant = "metapath_ra"


class MetapathCociteBaseline(StructuralBaseline):
    name = "metapath_cocite"
    variant = "metapath_cocite"


class MetapathBibcoupBaseline(StructuralBaseline):
    name = "metapath_bibcoup"
    variant = "metapath_bibcoup"


class MetapathKatzBaseline(StructuralBaseline):
    name = "metapath_katz"
    variant = "metapath_katz"


class CoauthorCiteBaseline(StructuralBaseline):
    name = "coauthor_cite"
    variant = "coauthor_cite"


class MetapathCoauthorBaseline(StructuralBaseline):
    name = "metapath_coauthor"
    variant = "metapath_coauthor"


class PreferentialAttachmentBaseline(Baseline):
    """Score = log-degree(author) * log-degree(paper).

    Preferential-attachment link-prediction index: high-activity authors and
    popular papers are more likely to connect. Log-compressed to tame the tail.
    """

    name = "pref_attach"

    def fit(self, raw: RawData, train_pos: np.ndarray) -> "PreferentialAttachmentBaseline":
        self.author_deg = np.zeros(raw.num_authors, dtype=np.float64)
        np.add.at(self.author_deg, train_pos[:, 0], 1.0)
        self.paper_deg = np.zeros(raw.num_papers, dtype=np.float64)
        np.add.at(self.paper_deg, train_pos[:, 1], 1.0)
        return self

    def score(self, pairs: np.ndarray) -> np.ndarray:
        a = pairs[:, 0]
        p = pairs[:, 1]
        return np.log1p(self.author_deg[a]) * np.log1p(self.paper_deg[p])


class FeatureSimMaxBaseline(Baseline):
    """Max cosine similarity between paper p and the author's referenced papers.

    The mean-profile ``feature_sim`` baseline blurs an author's interests; the
    MAX over referenced papers captures a single strong niche match, which is
    often the real reason a specific paper is relevant. Computed per author on
    the GPU when available.
    """

    name = "feat_sim_max"

    def fit(self, raw: RawData, train_pos: np.ndarray) -> "FeatureSimMaxBaseline":
        from . import config

        self.device = config.Config().resolved_device()
        self.feat = torch.nn.functional.normalize(raw.paper_feature, dim=1)
        self.author_papers = _group_targets(train_pos, raw.num_authors)
        self._empty = np.zeros(0, dtype=np.int64)
        return self

    def score(self, pairs: np.ndarray) -> np.ndarray:
        authors = pairs[:, 0].astype(np.int64)
        papers = pairs[:, 1].astype(np.int64)
        out = np.zeros(len(pairs), dtype=np.float64)
        order = np.argsort(authors, kind="stable")
        a_sorted = authors[order]
        uniq, starts = np.unique(a_sorted, return_index=True)
        ends = np.append(starts[1:], len(a_sorted))
        for a, s, e in zip(uniq.tolist(), starts, ends):
            ref = self.author_papers.get(int(a), self._empty)
            idx = order[s:e]
            if ref.size == 0:
                continue
            cand = papers[idx]
            cf = self.feat[torch.as_tensor(cand, dtype=torch.long)].to(self.device)
            rf = self.feat[torch.as_tensor(ref, dtype=torch.long)].to(self.device)
            sims = cf @ rf.T                       # (m, k) cosine sims
            out[idx] = sims.max(dim=1).values.detach().cpu().numpy()
        return out


class BetweennessGapBaseline(Baseline):
    """Betweenness-centrality gap between paper p and the author's reference portfolio.

    Shibata et al. (2012) found the betweenness-centrality *asymmetry* between the
    citing and cited paper is a consistently strong citation-link feature, not
    captured by overlap/degree. Here, per (author a, paper p):

        score(a, p) = Bc(p) - mean(Bc(r) for r in refs(a))

    where Bc is an approximate betweenness centrality on the undirected citation
    graph (networkx k-source sampling -- exact Brandes is too slow at ~80k nodes).
    The author term is a per-author constant (bias), so the scalar orders papers by
    how much more "bridging" the target is than the author's typical reference --
    a tie-breaker among connected pairs orthogonal to citation degree/overlap.

    Cached to outputs/scores/ keyed by (num_papers, num_citation_edges, k) so repeated
    held-out A/B runs do not recompute the ~minute-scale betweenness.
    """

    name = "betweenness_gap"
    k_sources = 512           # sampled BFS sources for approximate betweenness (proxy; ~80k nodes)
    seed = 0

    def fit(self, raw: RawData, train_pos: np.ndarray) -> "BetweennessGapBaseline":
        import os
        from . import config

        P = raw.num_papers
        cit = np.asarray(raw.citation)
        cache = config.SCORE_DIR / f"betweenness_p{P}_e{len(cit)}_k{self.k_sources}.npy"
        if cache.exists():
            self.bc = np.load(cache)
        else:
            import networkx as nx

            G = nx.Graph()
            G.add_nodes_from(range(P))
            G.add_edges_from(cit.tolist())
            k = min(self.k_sources, P)
            bc_dict = nx.betweenness_centrality(G, k=k, normalized=True, seed=self.seed)
            self.bc = np.array([bc_dict.get(i, 0.0) for i in range(P)], dtype=np.float64)
            os.makedirs(config.SCORE_DIR, exist_ok=True)
            np.save(cache, self.bc)

        # per-author mean betweenness of their referenced papers (the portfolio bias)
        refs = _group_targets(train_pos, raw.num_authors)
        self.author_bias = np.zeros(raw.num_authors, dtype=np.float64)
        for a, ps in refs.items():
            if len(ps):
                self.author_bias[a] = float(self.bc[ps].mean())
        return self

    def score(self, pairs: np.ndarray) -> np.ndarray:
        a = pairs[:, 0].astype(np.int64)
        p = pairs[:, 1].astype(np.int64)
        return self.bc[p] - self.author_bias[a]


BASELINES: dict[str, type[Baseline]] = {
    PopularityBaseline.name: PopularityBaseline,
    FeatureSimilarityBaseline.name: FeatureSimilarityBaseline,
    GraphHeuristicBaseline.name: GraphHeuristicBaseline,
    AdamicAdarBaseline.name: AdamicAdarBaseline,
    ResourceAllocationBaseline.name: ResourceAllocationBaseline,
    JaccardBaseline.name: JaccardBaseline,
    CommonNeighborsBaseline.name: CommonNeighborsBaseline,
    MetapathCite2Baseline.name: MetapathCite2Baseline,
    MetapathAABaseline.name: MetapathAABaseline,
    MetapathRABaseline.name: MetapathRABaseline,
    MetapathCociteBaseline.name: MetapathCociteBaseline,
    MetapathBibcoupBaseline.name: MetapathBibcoupBaseline,
    MetapathKatzBaseline.name: MetapathKatzBaseline,
    CoauthorCiteBaseline.name: CoauthorCiteBaseline,
    MetapathCoauthorBaseline.name: MetapathCoauthorBaseline,
    PreferentialAttachmentBaseline.name: PreferentialAttachmentBaseline,
    FeatureSimMaxBaseline.name: FeatureSimMaxBaseline,
    BetweennessGapBaseline.name: BetweennessGapBaseline,
}

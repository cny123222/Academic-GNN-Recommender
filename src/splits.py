"""Train/validation splitting and negative sampling.

Two design goals:
1. The validation positives are held out *per author* so that every author still
   appears in the training graph (no cold author at eval time) while we measure
   the model's ability to rank unseen author-paper links.
2. Negative sampling is vectorized (no per-edge Python ``while`` loops) and
   supports both random negatives and "hard" negatives drawn from the author's
   coauthor / citation neighbourhood, which are far more informative.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import RawData


@dataclass
class Split:
    train_pos: np.ndarray  # (Ntr, 2) author -> paper used for the graph + training
    val_pos: np.ndarray    # (Nvp, 2) held-out positives
    val_neg: np.ndarray    # (Nvn, 2) sampled negatives for validation


def _pos_keys(pairs: np.ndarray, num_papers: int) -> np.ndarray:
    """Encode (author, paper) as a single int64 key for fast set membership."""
    return pairs[:, 0].astype(np.int64) * np.int64(num_papers) + pairs[:, 1].astype(np.int64)


def make_author_split(raw: RawData, val_frac: float = 0.1, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Hold out a fraction of each author's positives for validation.

    Authors with a single positive keep it in train (so they stay in the graph).
    Returns ``(train_pos, val_pos)``.
    """
    rng = np.random.default_rng(seed)
    refs = raw.train_refs
    authors = refs[:, 0]

    order = np.argsort(authors, kind="stable")
    sorted_refs = refs[order]
    sorted_authors = authors[order]

    _, starts, counts = np.unique(sorted_authors, return_index=True, return_counts=True)
    val_mask = np.zeros(len(refs), dtype=bool)
    for s, c in zip(starts, counts):
        if c < 2:
            continue
        n_val = max(1, int(round(c * val_frac)))
        n_val = min(n_val, c - 1)  # always keep >=1 positive in train
        local = rng.permutation(c)[:n_val]
        val_mask[s + local] = True

    return sorted_refs[~val_mask], sorted_refs[val_mask]


class NegativeSampler:
    """Samples negative author->paper pairs, random or hard.

    Hard candidates for an author come from:
      * papers referenced by the author's coauthors, and
      * papers connected (via citation, either direction) to the author's own
        papers,
    excluding the author's known positives.
    """

    def __init__(self, raw: RawData, known_pos: np.ndarray, seed: int = 0):
        self.num_authors = raw.num_authors
        self.num_papers = raw.num_papers
        self.rng = np.random.default_rng(seed)
        self._known = set(_pos_keys(known_pos, raw.num_papers).tolist())

        # author -> array of its (known) papers
        self.author_papers = _group_targets(known_pos, raw.num_authors)
        # author -> array of coauthors (undirected)
        und_coauthor = np.concatenate([raw.coauthor, raw.coauthor[:, [1, 0]]], axis=0)
        self.coauthors = _group_targets(und_coauthor, raw.num_authors)
        # paper -> array of citation neighbours (undirected)
        und_cite = np.concatenate([raw.citation, raw.citation[:, [1, 0]]], axis=0)
        self.cite_nbrs = _group_targets(und_cite, raw.num_papers)

    # ------------------------------------------------------------------ #
    def _is_neg(self, a: int, p: int) -> bool:
        return (a * self.num_papers + p) not in self._known

    def sample_random(self, authors: np.ndarray) -> np.ndarray:
        """One random negative paper per supplied author (vectorized w/ retries)."""
        authors = authors.astype(np.int64)
        papers = self.rng.integers(0, self.num_papers, size=len(authors))
        keys = authors * self.num_papers + papers
        # resample the few collisions with known positives
        for _ in range(10):
            bad = np.array([k in self._known for k in keys.tolist()])
            if not bad.any():
                break
            papers[bad] = self.rng.integers(0, self.num_papers, size=int(bad.sum()))
            keys = authors * self.num_papers + papers
        return np.stack([authors, papers], axis=1)

    def _hard_pool(self, author: int) -> np.ndarray:
        own = self.author_papers.get(author, _EMPTY)
        pool_parts = []
        for co in self.coauthors.get(author, _EMPTY):
            cp = self.author_papers.get(int(co))
            if cp is not None:
                pool_parts.append(cp)
        for p in own:
            nb = self.cite_nbrs.get(int(p))
            if nb is not None:
                pool_parts.append(nb)
        if not pool_parts:
            return _EMPTY
        pool = np.unique(np.concatenate(pool_parts))
        if own.size:
            pool = pool[~np.isin(pool, own)]
        return pool

    def _build_hard_pools(self) -> None:
        """Precompute every author's hard-negative pool as a CSR (offsets+data).

        Each pool already excludes the author's known positives (see ``_hard_pool``),
        so any entry is guaranteed to be a valid negative -- no per-pick re-check
        is needed at sample time. Built once, lazily.
        """
        offsets = np.zeros(self.num_authors + 1, dtype=np.int64)
        pools: list[np.ndarray] = []
        for a in range(self.num_authors):
            pool = self._hard_pool(a)
            pools.append(pool)
            offsets[a + 1] = offsets[a] + pool.size
        self._pool_offsets = offsets
        self._pool_data = (
            np.concatenate(pools).astype(np.int64) if offsets[-1] > 0
            else np.zeros(0, dtype=np.int64)
        )

    def sample_hard(self, authors: np.ndarray) -> np.ndarray:
        """One hard negative per author (vectorized); random fallback if no pool."""
        authors = authors.astype(np.int64)
        n = len(authors)
        if n == 0:
            return np.zeros((0, 2), dtype=np.int64)
        if not hasattr(self, "_pool_offsets"):
            self._build_hard_pools()

        starts = self._pool_offsets[authors]
        sizes = self._pool_offsets[authors + 1] - starts
        has_pool = sizes > 0

        out = np.empty(n, dtype=np.int64)
        if has_pool.any():
            # uniform pick within each author's pool block
            r = self.rng.random(int(has_pool.sum()))
            picks = (r * sizes[has_pool]).astype(np.int64)
            picks = np.minimum(picks, sizes[has_pool] - 1)
            out[has_pool] = self._pool_data[starts[has_pool] + picks]

        # authors without a hard pool fall back to vectorized random negatives
        if (~has_pool).any():
            rand_authors = authors[~has_pool]
            rand_pairs = self.sample_random(rand_authors)
            out[~has_pool] = rand_pairs[:, 1]

        return np.stack([authors, out], axis=1)


def build_val_negatives(
    raw: RawData,
    val_pos: np.ndarray,
    sampler: NegativeSampler,
    neg_ratio: float = 1.0,
    hard_frac: float = 0.5,
    seed: int = 0,
) -> np.ndarray:
    """Create validation negatives anchored on the validation authors."""
    rng = np.random.default_rng(seed)
    n_total = int(round(len(val_pos) * neg_ratio))
    base_authors = val_pos[:, 0]
    authors = base_authors[rng.integers(0, len(base_authors), size=n_total)]

    n_hard = int(round(n_total * hard_frac))
    hard_authors = authors[:n_hard]
    rand_authors = authors[n_hard:]

    parts = []
    if hard_authors.size:
        parts.append(sampler.sample_hard(hard_authors))
    if rand_authors.size:
        parts.append(sampler.sample_random(rand_authors))
    return np.concatenate(parts, axis=0) if parts else np.zeros((0, 2), dtype=np.int64)


def make_val_random(raw: RawData, cfg) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Test-matched validation: held-out positives + 100% RANDOM negatives.

    Uses the *same* per-author held-out positives as ``make_split`` (deterministic
    from ``cfg.seed``), but draws every validation negative uniformly at random
    instead of from hard neighbourhoods. The hypothesis (supported by public
    0.896 >> hard-val 0.80 and hard-neg features helping val but hurting public)
    is that the Kaggle test set uses random negatives, so this split's macro-F1
    should track the leaderboard far better than the hard-negative val.

    Returns ``(train_pos, pairs, labels)`` where ``train_pos`` is the message-
    passing / fitting set (val positives excluded -> no leakage).
    """
    train_pos, val_pos = make_author_split(raw, cfg.val_frac, cfg.seed)
    sampler = NegativeSampler(raw, raw.train_refs, seed=cfg.seed)
    val_neg = build_val_negatives(
        raw, val_pos, sampler,
        neg_ratio=cfg.val_neg_ratio,
        hard_frac=0.0,
        seed=cfg.seed,
    )
    pairs = np.concatenate([val_pos, val_neg], axis=0)
    labels = np.concatenate(
        [np.ones(len(val_pos)), np.zeros(len(val_neg))]
    ).astype(np.int64)
    return train_pos, pairs, labels


def make_split(raw: RawData, cfg) -> Split:
    """Full split: per-author train/val positives + mixed validation negatives."""
    train_pos, val_pos = make_author_split(raw, cfg.val_frac, cfg.seed)
    # Filter negatives against ALL known positives, not just the training subset.
    sampler = NegativeSampler(raw, raw.train_refs, seed=cfg.seed)
    val_neg = build_val_negatives(
        raw, val_pos, sampler,
        neg_ratio=cfg.val_neg_ratio,
        hard_frac=cfg.val_hard_neg_frac,
        seed=cfg.seed,
    )
    return Split(train_pos=train_pos, val_pos=val_pos, val_neg=val_neg)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
_EMPTY = np.zeros(0, dtype=np.int64)


def _group_targets(pairs: np.ndarray, num_src: int) -> dict[int, np.ndarray]:
    """Group column-1 targets by column-0 source into a dict of arrays."""
    if pairs.size == 0:
        return {}
    src = pairs[:, 0]
    dst = pairs[:, 1]
    order = np.argsort(src, kind="stable")
    src_s, dst_s = src[order], dst[order]
    uniq, starts = np.unique(src_s, return_index=True)
    ends = np.append(starts[1:], len(src_s))
    return {int(u): dst_s[s:e] for u, s, e in zip(uniq, starts, ends)}


if __name__ == "__main__":
    from .config import Config
    from .data import load_raw

    cfg = Config()
    raw = load_raw()
    split = make_split(raw, cfg)
    print(f"train_pos: {len(split.train_pos)}")
    print(f"val_pos:   {len(split.val_pos)}")
    print(f"val_neg:   {len(split.val_neg)}")
    # sanity: no val negative is a known positive
    keys = _pos_keys(split.val_neg, raw.num_papers)
    known = set(_pos_keys(raw.train_refs, raw.num_papers).tolist())
    leaked = sum(1 for k in keys.tolist() if k in known)
    print(f"leaked negatives: {leaked}")

"""Board-faithful INDUCTIVE cold-start holdout.

The existing three_way_split holds out a fraction of each author's citation
edges, but the *target papers stay richly cited by other authors*, so every
held-out positive is "warm/connected". The board, by contrast, is ~58%
disconnected and 12.6% zero-popularity (cold/unseen) papers. That mismatch is
why held-out gains have not transferred.

This builds a ruler that matches the board:
  1. pick a set of COLD papers C,
  2. delete ALL graph information about them -- their citation edges (both
     directions) AND every author->paper reference to them -- so they become
     content-only nodes (a brand-new paper nobody has cited yet),
  3. the deleted author->C edges become DISCONNECTED cold positives,
  4. add a warm/connected per-author holdout portion so the mix mirrors the
     board (~58% disconnected / ~42% connected),
  5. score fast baselines fitted ONLY on the masked graph and report macro-F1 /
     AUC split by subgroup. Structural-only signals should collapse on the cold
     subgroup (no paths survive) while content/coauthor signals survive -- the
     same regime the board scores.
"""
from __future__ import annotations

import dataclasses
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from src.data import load_raw                       # noqa: E402
from src.baselines import BASELINES                 # noqa: E402
from src.metrics import thresholded_metrics, ranking_metrics, _best_macro_f1_threshold  # noqa: E402

SEED = 0
COLD_PAPER_FRAC = 0.10     # fraction of eligible papers made cold
WARM_FRAC = 0.06           # per-author warm holdout fraction (connected positives)


def build_cold_split(raw, seed=SEED):
    rng = np.random.default_rng(seed)
    refs = raw.train_refs.astype(np.int64)
    P = raw.num_papers

    # paper referencer count: only papers cited by >=2 authors are eligible cold
    # targets (so removing them still leaves a positive author to predict).
    refcnt = np.bincount(refs[:, 1], minlength=P)
    eligible = np.where(refcnt >= 2)[0]
    n_cold = int(len(eligible) * COLD_PAPER_FRAC)
    cold_papers = rng.choice(eligible, size=n_cold, replace=False)
    cold_set = np.zeros(P, dtype=bool); cold_set[cold_papers] = True
    print(f"cold papers: {n_cold} / {len(eligible)} eligible (refcnt>=2)", flush=True)

    # ---- cold POSITIVES = author->coldpaper edges (removed from the graph) ----
    is_cold_edge = cold_set[refs[:, 1]]
    cold_pos = refs[is_cold_edge]
    graph_refs = refs[~is_cold_edge]          # author->paper edges kept in graph
    print(f"cold positive edges: {len(cold_pos)}  graph refs kept: {len(graph_refs)}", flush=True)

    # ---- warm holdout: per-author hold out WARM_FRAC of the REMAINING edges ----
    order = np.argsort(graph_refs[:, 0], kind="stable")
    gr = graph_refs[order]
    _, starts, counts = np.unique(gr[:, 0], return_index=True, return_counts=True)
    warm_mask = np.zeros(len(gr), dtype=bool)
    for s, c in zip(starts, counts):
        if c < 3:
            continue
        k = max(1, int(round(c * WARM_FRAC)))
        k = min(k, c - 1)
        warm_mask[s + rng.permutation(c)[:k]] = True
    warm_pos = gr[warm_mask]
    train_pos = gr[~warm_mask]                # final message-passing/fitting graph
    print(f"warm positive edges: {len(warm_pos)}  train_pos: {len(train_pos)}", flush=True)

    # ---- masked citation graph: drop any citation edge touching a cold paper ----
    cit = np.asarray(raw.citation).astype(np.int64)
    keep = ~(cold_set[cit[:, 0]] | cold_set[cit[:, 1]])
    cit_masked = cit[keep]
    print(f"citation edges: {len(cit)} -> {int(keep.sum())} after masking cold papers", flush=True)
    raw_masked = dataclasses.replace(raw, citation=cit_masked)

    # ---- negatives: one random paper per positive author (board uses random) ----
    known = set((refs[:, 0] * P + refs[:, 1]).tolist())

    def rand_neg(authors):
        authors = authors.astype(np.int64)
        papers = rng.integers(0, P, size=len(authors))
        for _ in range(8):
            bad = np.array([(a * P + p) in known for a, p in zip(authors, papers)])
            if not bad.any():
                break
            papers[bad] = rng.integers(0, P, size=int(bad.sum()))
        return np.stack([authors, papers], axis=1)

    cold_neg = rand_neg(cold_pos[:, 0])
    warm_neg = rand_neg(warm_pos[:, 0])

    return dict(
        raw_masked=raw_masked, train_pos=train_pos, cold_set=cold_set,
        cold_pos=cold_pos, cold_neg=cold_neg, warm_pos=warm_pos, warm_neg=warm_neg,
    )


def main():
    raw = load_raw()
    sp = build_cold_split(raw)
    raw_masked, train_pos = sp["raw_masked"], sp["train_pos"]

    # assemble the full holdout (cold + warm), tag subgroup
    pairs = np.concatenate([sp["cold_pos"], sp["cold_neg"], sp["warm_pos"], sp["warm_neg"]])
    y = np.concatenate([
        np.ones(len(sp["cold_pos"])), np.zeros(len(sp["cold_neg"])),
        np.ones(len(sp["warm_pos"])), np.zeros(len(sp["warm_neg"])),
    ]).astype(int)
    is_cold = np.concatenate([
        np.ones(len(sp["cold_pos"]) + len(sp["cold_neg"])),
        np.zeros(len(sp["warm_pos"]) + len(sp["warm_neg"])),
    ]).astype(bool)
    frac_disc = is_cold.mean()
    print(f"\nholdout: {len(pairs)} pairs  pos_rate={y.mean():.3f}  "
          f"disconnected(cold)={frac_disc:.3f}  (board ~0.585)\n", flush=True)

    np.savez("logs/cold_holdout.npz",
             pairs=pairs, y=y, is_cold=is_cold, train_pos=train_pos,
             citation=np.asarray(raw_masked.citation))
    print("saved logs/cold_holdout.npz\n", flush=True)

    methods = ["jaccard", "metapath_ra", "metapath_cocite", "coauthor_cite",
               "metapath_coauthor", "feature_sim", "feat_sim_max", "popularity"]
    print(f"{'method':18s} {'ALL_mF1':>8s} {'ALL_auc':>8s} {'COLD_mF1':>9s} "
          f"{'COLD_auc':>9s} {'WARM_mF1':>9s} {'WARM_auc':>9s}", flush=True)
    for m in methods:
        t0 = time.time()
        b = BASELINES[m]().fit(raw_masked, train_pos)
        s = np.asarray(b.score(pairs), dtype=np.float64)
        thr = _best_macro_f1_threshold(y, s).threshold
        amf1 = thresholded_metrics(y, s, threshold=thr)["macro_f1"]
        aauc = ranking_metrics(y, s)["roc_auc"]
        cmf1 = thresholded_metrics(y[is_cold], s[is_cold], threshold=thr)["macro_f1"]
        cauc = ranking_metrics(y[is_cold], s[is_cold])["roc_auc"]
        wmf1 = thresholded_metrics(y[~is_cold], s[~is_cold], threshold=thr)["macro_f1"]
        wauc = ranking_metrics(y[~is_cold], s[~is_cold])["roc_auc"]
        print(f"{m:18s} {amf1:8.4f} {aauc:8.4f} {cmf1:9.4f} {cauc:9.4f} "
              f"{wmf1:9.4f} {wauc:9.4f}   ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

# ACM Report TODO

This document lists the experiments and figures still needed to turn the current report draft into a stronger ACM-style paper.

## Experiments To Add

- Full ablation table: isolate the marginal contribution of the structural baseline, pair-centric GNN base, node2vec MAX axis, self-supervised pool, linear anchor, and GBDT stacker.
- Connector-regime analysis: report results by citation-overlap count, coauthor connector count, co-citing-author connector count, total connector count, and zero-connectivity cases.
- Cold/warm split: evaluate separately for authors with few references, authors with many references, sparse candidate pairs, and dense candidate pairs.
- Self-supervised member contribution: measure the standalone and ensemble performance of the dropout, cross-view, and meta-network variants.
- Feature-fusion ablation: compare paper content only, node2vec only, and content plus node2vec feature fusion inside the pair-centric encoder.
- GBDT interpretability: add feature importance, partial dependence, or grouped gain analysis to support the claim of connectivity-aware gating.
- Validation alignment: quantify how well the local ruler predicts public leaderboard movement across the main submissions.
- Threshold sensitivity: show Macro-F1 sensitivity around the selected operating point and report whether the best threshold is stable across validation splits.
- Failed-model evidence: summarize why LightGCN-style variants and extra hand-crafted axes did not add value after fusion.

## Figures To Add Or Redraw

- Final system overview: redraw the current system diagram in a cleaner academic style with the four score paths and the final meta-stacker.
- Pair-centric CNS-GNN schematic: show one target author--paper pair, the three connector channels, query-conditioned attention, and decoder.
- Connector selection diagram: illustrate citation, coauthor, and co-citing-author connector construction and ranking criteria.
- Self-supervised view diagram: show dropout, schema-vs-metapath, and meta-network views as training-only augmentations.
- Connectivity-aware GBDT gating figure: visualize how the stacker changes reliance on GNN, embedding, and content signals across connectivity regimes.
- Ablation gain chart: plot incremental Macro-F1 improvements from the main stages.
- Validation alignment plot: scatter local-ruler deltas against public leaderboard deltas.

## Text To Polish Later

- Replace temporary figure captions once the diagrams are redrawn.
- Add a fuller experimental protocol section if more local-validation details become available.
- Tighten the appendix after the final ablation table is available.
- Check all references for venue, page, and DOI completeness before final submission.

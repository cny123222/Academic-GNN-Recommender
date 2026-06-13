# Parameter analysis 2026-06-12

## Champion context
- **v23** public ~0.96209; main branch includes meta SSL, pool builders, neg-seed bagging.
- **crossview** (HeCo): held-out ~0.9525 (7-seed); best single SSL variant in Day 8.

## Auto-screen results
- **Batch1 best:** learn-temp 0.9488 (3-seed)
- **Batch2:** ssl-w0.3 0.9478
- **Overnight 6 configs:** ~0.9317 (likely GPU state degradation after long run)

## REJECTED (do not retry)
id-emb, focal, hard-neg, magnn-enc, featsim, item-CF, content blends.

## Transfer
Held-out → public ~0.1x for same-architecture tweaks; pool diversity can transfer better (~1:1 for v21).

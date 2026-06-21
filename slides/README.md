# Slides (Slidev)

Course presentation for this repo, aligned with [`../FINAL_SUMMARY.md`](../FINAL_SUMMARY.md).

| Item | Value |
|------|-------|
| Submission | `v51_bw60_pr4970` |
| Public LB | **0.96460** |
| Stack | CNS-GNN base + Node2Vec MAX-axis + pool → linear anchor + GBDT meta-learner |

## Quick start

```bash
cd slides
corepack enable
pnpm install
pnpm run dev
```

## Export

```bash
../compile_slides.sh
# → releases/v2/academic-gnn-v2.0.1.pptx
# → releases/v2/academic-gnn-v2.0.1.pdf
```

The script reads `version` from `package.json`, so future releases only need a version bump before compiling.

## Deploy (Netlify)

Monorepo: Netlify **Base directory** = `slides` (or use root [`netlify.toml`](../netlify.toml)).

Or locally:

```bash
pnpm run build
npx netlify deploy --prod --dir=dist
```

## Outline (11 slides)

Cover → research question → challenges → dataset → repo → journey → CNS-GNN → architecture → three-part base → GBDT fusion → conclusion.

See [`CHANGELOG.md`](./CHANGELOG.md) for deck history.

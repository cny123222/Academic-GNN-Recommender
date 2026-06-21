# Paper Report for Overleaf

Upload the contents of this folder to Overleaf:

- `main.tex`
- `references.bib`
- `ACM-Reference-Format.bst`
- `figures/`
- `tables/`

In Overleaf, set `main.tex` as the main document. The document uses:

```tex
\documentclass[sigconf,nonacm]{acmart}
```

Overleaf's ACM template environment normally already includes `acmart.cls`. If Overleaf asks for a bibliography style, `ACM-Reference-Format.bst` is included in this folder.

Figure provenance is documented in `figures/README.md`. The two architecture
schematics are AI-assisted and manually reviewed; the result charts are generated
from experiment logs by `tools/make_report_figures.py`.


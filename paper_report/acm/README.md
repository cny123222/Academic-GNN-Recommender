# ACM Conference Paper Report

This folder contains an ACM `sigconf` two-column report draft for the academic paper recommendation project.

## Files

- `main.tex`: report draft in ACM conference two-column format.
- `references.bib`: BibTeX references used by the report.
- `acmart.dtx` / `acmart.ins`: ACM `acmart` class source files from the maintained ACM/CTAN package.
- `ACM-Reference-Format.bst`: ACM BibTeX reference style.

## Build

This environment now has a working LaTeX toolchain installed. To rebuild the PDF, run:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

If `acmart.cls` is missing, either:

1. Use a TeX distribution that already includes `acmart`, or
2. Generate it from the included source files with:

```bash
latex acmart.ins
```

Current build output:

```text
main.pdf
```

The local build succeeds. The installed TeX Live distribution emits non-fatal ACM font warnings for Libertine/Inconsolata/newtxmath; the PDF still compiles correctly in ACM `sigconf` two-column format.

The report currently references the existing system overview figure at:

```text
../../slides/public/system_overview.png
```


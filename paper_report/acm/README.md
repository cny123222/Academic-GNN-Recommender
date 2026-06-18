# ACM Conference Paper Report

This folder contains an ACM `sigconf` two-column report draft for the academic paper recommendation project.

## Files

- `main.tex`: report draft in ACM conference two-column format.
- `references.bib`: BibTeX references used by the report.
- `acmart.dtx` / `acmart.ins`: ACM `acmart` class source files from the maintained ACM/CTAN package.
- `ACM-Reference-Format.bst`: ACM BibTeX reference style.

## Build

If your TeX distribution already includes `acmart`, run:

```bash
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

If `acmart.cls` is missing, either:

1. Use a TeX distribution that already includes `acmart`, or
2. Generate it from the included source files with:

```bash
latex acmart.ins
```

This environment does not currently have a LaTeX binary installed, so PDF compilation was not run here.

The report currently references the existing system overview figure at:

```text
../../slides/public/system_overview.png
```


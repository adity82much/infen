# CPU inference investigation

This directory contains the six-page preview paper, **Investigation Of CPU-based
Inference Engines for Large Language Models in Edge Applications**. It combines
focused literature discussion with Infen's documented Qwen3-0.6B CPU status and
development measurements. The body uses 11-point type.

## Deliverables

- `inference_engineering_report.tex` — editable IEEEtran source.
- `inference_engineering_report.pdf` — compiled report.
- `references.bib` — retained bibliography for the original 38-work collection;
  only works cited in the revised paper appear in the PDF.
- `temp/papers.tsv` — paper/topic manifest.
- `temp/papers/` — locally downloaded source papers used for the review.
- `temp/SHA256SUMS` — checksums for the downloaded papers.

## Rebuild

The PDF was built with Tectonic 0.15.0:

```sh
tectonic inference_engineering_report.tex
```

Run the command from this directory. Tectonic downloads the standard LaTeX
packages it needs on first use. The generated `.pdf` is retained; ordinary
LaTeX intermediate files are not required.

## Scope and provenance

The original collection covers 38 papers across model architecture, attention,
compression, and inference systems. The revised paper concentrates on CPU and
edge-relevant material. Most papers were fetched from arXiv using the IDs in
`temp/papers.tsv`. The Orca paper was obtained from USENIX and the Roofline paper
from UC Berkeley. Project-specific statements come from `../README.md` and
`../docs/design/07-cpu-inference-performance-plan.md`. Historical development
measurements are distinguished from current capabilities and unmeasured work;
the revision does not report new experiments or a matched external-engine study.

The `temp/` directory is research provenance, not a recommendation to commit
third-party PDFs to a public repository. Check redistribution requirements and
repository size policy before publishing it.

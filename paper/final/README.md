# Unified IEEE manuscript

Build from this directory with `tectonic manuscript.tex`. Alternatively run `latexmk -pdf manuscript.tex` with IEEEtran and BibTeX installed. The parent `paper` directory supplies the original bibliography and Phase 1 metrics. The local bibliography supplies the added references. The three generated table fragments and vector PDFs are included.

The submission source ZIP has this directory structure and is independently compilable. In the full repository, `python tools/build_review.py` regenerates the figures and table fragments from the evidence. SVG versions remain editable in the full review package.

# IEEE conference paper draft

- [LaTeX manuscript](phase1-paper.tex)
- [Compiled PDF](phase1-paper.pdf)
- [Verified bibliography](references.bib)
- [Generated Phase 1 number definitions](phase1-metrics.tex)

The manuscript uses the IEEEtran conference class. It presents the completed Phase 1 study and the proposed Phase 2 method separately. Replace the marked author and affiliation placeholders before submission.

From the repository root, run `python paper/build_metrics.py --check` to verify the LaTeX values against the immutable Phase 1 metrics. Add `--figure` with Matplotlib 3.10.9 to regenerate the paper's single-column validation plot. The training curves use the published Phase 1 figure directly. With a standard IEEEtran-capable TeX installation, change to the `paper` directory and run `latexmk -pdf phase1-paper.tex`.

The bundled Tectonic compiler can also build the manuscript. For its untrusted mode, copy `phase1-paper.tex`, `phase1-metrics.tex`, `references.bib`, `phase1-validation.png`, and the archived `results/phase1/head1-training.png` into a temporary directory and run `tectonic --untrusted phase1-paper.tex` there. This build needs the IEEEtran class and bibliography style from the TeX bundle. After compiling, return the PDF to this directory.

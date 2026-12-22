# AIE417 P2-014 publication

The final paper, LaTeX source, raw results and checksums are attached to the [P2-014 release](https://github.com/ZeyadAli999/aie417-mtp-research/releases/tag/p2-014). The [repository README](README.md) covers installation and the dashboard. The [supervisor-approved manuscript](paper/final/manuscript.pdf) and [defense slides](review/slides/defense.pdf) retain their reviewed bytes.

## Reproduce the findings

1. Install the Python 3.12 CPU environment using the README. Run `python -m pytest -q`, `python tools/publish_phase1.py --verify-only` and `python paper/build_metrics.py --check`.
2. Run `python tools/build_review.py` to verify and rebuild figures and tables from the released metrics and receipts.
3. Extract `AIE417_P2-014_Raw_Results.zip`, verify member hashes in `RAW-MANIFEST.json`, then run `python -B -m tools.analyze_phase2 --final --input-root <extracted>/P2-005 --output-dir <new-output>`. The archive includes all 31 training event streams with their original contents. Stable lane labels replace private provider identities and listing paths in the public evidence. The numerical results and frozen split, checkpoint and source identifiers are preserved.
4. Extract the standalone LaTeX source ZIP and run `tectonic manuscript.tex` from `paper/final`. It includes the bibliography, table fragments and figure PDFs.

The historical supervisor package, local paths, private checkpoints, tokenizer cache and prepared dataset files stay off the public release. The included score and token evidence records metrics and results from the project's benchmark and demonstration prompts.

## Licensing

The project has no MIT license grant. Documented unanimous consent to MIT was unavailable at publication. Upstream terms and citations are preserved. The release does not bundle third-party model or dataset files. [Pinned DistilGPT2 model card](https://huggingface.co/distilbert/distilgpt2/blob/2290a62682d06624634c1f46a6ad5be0f47f38aa/README.md) · [Pinned WikiText dataset card](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/README.md)

# AIE417 Multi-Token Prediction

Phase 1 established Base NTP and fixed-weight Standard MTP on DistilGPT2 and WikiText-2. The new head's initial loss motivated a gradient probe and the GA-MTP controller. In Phase 2, V1 trails Standard MTP in each of three matched validation and held-out seed pairs. The ablations explain how the original gate suppressed the auxiliary coefficient. The calibrated V2 has development results. The separate KV-cache study tests exact greedy-token agreement on a registered FP32 Tesla T4 grid.

## Review the candidate

- [Final IEEE paper PDF](paper/final/manuscript.pdf), [editable LaTeX](paper/final/manuscript.tex) and [PDF/SVG figures](paper/final/figures)
- [Exact university submission list](review/SUBMISSION.md), [supervisor handoff](review/HANDOFF.md), [rubric checklist](review/RUBRIC.md) and [scientific claim map](review/CLAIMS.md)
- [Defense deck](review/slides/defense.pdf), [editable Beamer deck](review/slides/defense.tex) and [individual defense questions](review/DEFENSE.md)
- [Official validation](results/phase2_final_validation/README.md), [official held-out receipts](results/review/held-out/held_out_report.json) and [development and bonus evidence](results/review/source-manifest.json)
- [Phase 1 paper](paper/phase1-paper.pdf), [Phase 1 archive](results/phase1/README.md), [proposal](docs/RESEARCH_PROPOSAL.md) and [frozen Phase 2 protocol](docs/PHASE2_PROTOCOL.md)

The release retains 31 Phase 2 runs and 15 held-out evaluations. The raw companion ZIP includes all training event streams. Weights, prepared data and credentials stay local. [Code reuse and AI assistance](docs/AI_ASSISTANCE.md) are documented. The review package records that the final public repository update and code license decision await owner approval.

## Open the dashboard

Run `python -m tools.review_server` from the repository root and open [the local archive](http://127.0.0.1:8174/). The evidence archive requires Python 3.12 and works offline. The [presentation laptop launcher](review/HANDOFF.md#launch-on-the-presentation-laptop) uses the local environment and verifies the three retained checkpoints before live inference.

## Install and verify

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements.txt -r requirements-review.txt
$env:CUDA_VISIBLE_DEVICES = '-1'
& $py -m pytest -q
& $py tools/publish_phase1.py --verify-only
& $py paper/build_metrics.py --check
& $py tools/build_review.py
```

The CUDA 12.8 environment uses [requirements-win-cu128.txt](requirements-win-cu128.txt). [Experiment settings](experiments/phase2.json) record the frozen Kaggle software versions. [Local verification receipts](review/receipts/README.md) describe the review machine and executed checks.

To rebuild the paper and defense PDF with Tectonic 0.17.0, run `tectonic manuscript.tex` from `paper/final` and `tectonic defense.tex` from `review/slides`. The first compilation may download TeX support files. IEEEtran and Beamer compilation require no model or dataset access.

To reanalyze official training logs, extract the raw companion and use its `P2-005` directory as the input to `python -B -m tools.analyze_phase2 --final --input-root <P2-005> --output-dir <new-output>`. The review build rederives all figure and table data from the archived CSV and JSON. Inference uses only the retained checkpoint files in the [demo handoff](review/HANDOFF.md). These commands perform CPU verification without resuming training or scoring the test corpus.

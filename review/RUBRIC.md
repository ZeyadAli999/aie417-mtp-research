# AIE417 submission checklist

Checked against the original four-page instructor handout, *MTP Implementation and Student-Designed Model Improvement*. See [exact files and upload decisions](SUBMISSION.md).

## Phase 2 · 20 marks

| Handout requirement | Deliverable and exact location | Status |
|---|---|---|
| Implement the research-informed improvement on Standard MTP (6) | [V1 controller](../mtp/controller.py), [objective tests](../tests/test_controller.py), manuscript Sec. IV and slides 2–4. The change is a detached auxiliary weight on the same two-head model. | Local candidate |
| Fair evaluation of Base NTP, Standard MTP and improved MTP (5) | [Registration](../experiments/phase2.json), [protocol](../docs/PHASE2_PROTOCOL.md), manuscript Secs. IV and VII. Three matched seeds, same split, tokenizer, starting policy, evaluation and budget. | Verified |
| Comparison table with validation/test loss, PPL, top-1, training time, memory and target metric | Manuscript Table II, slides 6 and 9, [validation data](../results/phase2_final_validation/terminal_metrics.csv) and [test receipts](../results/review/held-out/held_out_report.json). Registered target is epoch-30 Head 1 validation PPL. Table III gives primary paired contrasts. | Verified |
| At least two focused ablations and measured seed variation (3) | Manuscript Sec. VI, Tables II–III and slides 5–7. Alignment-only and cap-only each use all three official seeds. | Verified |
| Discuss parameters, compute, limitations and unsuccessful attempts | Manuscript Secs. V–VI and IX. Parameter matching, resource costs, possible overfitting, V1 negative finding, V2 and clipping follow-ups. | Included |
| IEEE two-column research paper, 4–6 pages excluding references, PDF and source (part of 2) | [Paper PDF](../paper/final/manuscript.pdf), [main TeX](../paper/final/manuscript.tex), [figure sources](../tools/build_review.py) and standalone LaTeX source ZIP. Full research sections and bibliography. | Included |
| Final public GitHub repository with source, README, requirements, configs, tests, raw data and figures (part of 2) | [Public repository](https://github.com/ZeyadAli999/aie417-mtp-research), candidate [README](../README.md), [models](../mtp), [configs](../experiments), [tests](../tests), [figures](../paper/final/figures), [evidence](../results) and raw evidence companion ZIP. | URL verified. Final release requires owner approval |
| Team presentation, comparison and working demo. Each student must defend the method, code, evidence and conclusions (4) | [Slides](slides/defense.pdf) 1–12, [defense guide](DEFENSE.md), [live and offline commands](HANDOFF.md), [CPU receipt](receipts/cpu-demo.json). | Local rehearsal verified. Speaking allocation and classroom rehearsal pending |

## Bonus · +5 marks

| Handout requirement | Exact deliverable |
|---|---|
| One inference optimization independent of MTP (2) | [KV cache implementation](../mtp/inference.py) and [parity tests](../tests/test_inference.py). Manuscript Sec. VIII and slide 10. |
| Same model, hardware, prompts and decoding. Measured latency, throughput and speedup (2) | [Registered FP32 T4 benchmark](../results/review/cache/benchmark.json), manuscript Table IV and slide 11. Includes memory, context scaling and exact output parity. |
| Working demo and trade-offs (1) | Slides 10–12, [demo guide](DEFENSE.md), [FP16 diagnostic](../results/review/cache/science_diagnostics.json) and the independently timed CPU demonstration. |

## Phase 1 and engineering rules

| Handout requirement | Exact deliverable |
|---|---|
| Base pipeline (4), two-head model and tests (7), initial matched comparison (3), improvement proposal with at least three relevant references (2), individual discussion (4) | [Original Phase 1 paper](../paper/phase1-paper.pdf), [config](../results/phase1/config.json), [metrics](../results/phase1/metrics.json), [tests](../tests/test_objective.py), [proposal](../docs/RESEARCH_PROPOSAL.md) and [discussion guide](../docs/DISCUSSION_GUIDE.md). Unified manuscript Secs. II–IV recover the design rationale. |
| Feasible Python/PyTorch/Hugging Face workflow on free T4. Seeds, data/version, budget, hardware, checkpoints and metrics reported | [Pinned requirements](../requirements.txt), [official environment](../experiments/phase2.json), [data pins](../results/phase1/config.json), [run manifest](../results/phase2_final_validation/evidence_manifest.json) and [test registration](../results/review/held-out/registration.json). |
| Cite relevant research and implementations. Identify original, adapted and reused code. Disclose AI assistance | Manuscript Code Availability and AI Disclosure, [bibliography](../paper/references.bib), [added citations](../paper/final/additional.bib) and [AI record](../docs/AI_ASSISTANCE.md). |
| Reproducibility and contribution understanding | [Claim map](CLAIMS.md), [verification receipts](receipts/README.md), [package manifest](SUBMISSION.md) and [individual questions](DEFENSE.md). Individual research contributions remain pending team confirmation. |

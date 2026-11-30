# Phase 2 controlled evaluation plan

**Status:** proposed. Phase 1 was measured locally. All future model training for this project will run on Kaggle.

## Comparison and ablations

| Variant | Effective objective | Role |
|---|---|---|
| Base NTP | $L_1$ | One-horizon reference |
| Standard MTP | $L_1+0.5 L_2$ | Principal comparator |
| GA-MTP | $L_1+\operatorname{sg}(0.5 A M)L_2$ | Proposed method |
| Alignment-only | $L_1+\operatorname{sg}(0.5 A)L_2$ | Removes the magnitude cap |
| Magnitude-cap-only | $L_1+\operatorname{sg}(0.5 M)L_2$ | Removes the alignment gate |

Here $A=\max(0,c)$, $M=\min(1,\lVert g_1\rVert_2/(0.5\lVert g_2\rVert_2+\epsilon))$, and $\operatorname{sg}$ stops gradients. Apply the same valid-target, zero-norm, and numerical safeguards to the adaptive variants. All variants with a second head use the same architecture and per-seed auxiliary initialization. Base NTP uses the same pretrained primary model.

## Freeze before official runs

- Keep the model, tokenizer, dataset revisions and packing defined by the [Phase 1 config](../results/phase1/config.json). Use the official splits, length 128, micro-batch 1, 19,015 optimizer updates and 2,393,698 input tokens per variant. Match shuffled order within each seed. Use AdamW at $10^{-4}$, weight decay $0.01$, and gradient clipping at $1.0$. Retain the terminal checkpoint for reporting. The matched budget does not imply equal FLOPs.
- Predefine seeds **417, 418, 419**. Run the complete principal triplet for seed 417 first, then the same triplet for 418 and 419 where resources permit. Run both ablations on the same seed set where possible. Report paired per-seed differences, descriptive mean and sample standard deviation when defined, and any missing variants or seeds. Avoid interpreting a small number of seeds as statistical proof.
- Use one Kaggle GPU type, one device per run, one recorded image/software configuration, and one validated precision policy for every result in the comparison. Record accelerator model, PyTorch/CUDA/library versions, and compute capability. Verify native precision support at runtime. Do not assume T4 supports native BF16. If FP16 is used, check loss scaling, controller reductions, finite gradients, and actual optimizer updates in a bounded stability check before freezing the official configuration. If stability or quotas block the common protocol, report the blocker and revise the protocol before any official comparison.
- Kaggle authentication and usable GPU quota are **unverified**. Demonstrate access and record the available allocation before scheduling runs. Local RTX 3050 timings are Phase 1 context and should not enter the Kaggle timing comparison.

## Metrics and reporting

- **Primary:** final full-validation Head 1 perplexity. Report the paired difference $\mathrm{PPL}_{\mathrm{GA}}-\mathrm{PPL}_{\mathrm{standard}}$ by seed, with negative values favoring GA-MTP.
- **Secondary:** Head 1 cross-entropy, top-1 accuracy, and the same held-out test metrics only after all configurations and selection rules are frozen. Use valid-token aggregation and report the denominator. Run test evaluation with the terminal checkpoint so test observations do not select training settings.
- **Resources:** active training and elapsed wall time, logging and checkpoint overhead, peak allocated/reserved CUDA memory, and trainable parameters. Use the same timing boundaries across variants and disclose failures or resumes.
- **Diagnostics:** log the cosine and adaptive-weight distributions, fraction of optimizer updates with zero auxiliary weight, and separate reasons for zero weight. Report undefined cosine counts and denominator. Log norm ratios and whether the magnitude cap binds so the two ablations are interpretable. NTP has no auxiliary diagnostics. If collecting comparable cosine diagnostics for Standard MTP, run a separately labeled Kaggle instrumentation pass at the matched setup and keep that diagnostic overhead out of its main runtime, or account for it explicitly in a separate timing row.
- Report degraded or null outcomes and the amount of auxiliary suppression. Separate conclusions about the primary metric from observations about training cost and controller behavior.

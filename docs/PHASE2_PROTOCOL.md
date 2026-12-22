# Phase 2 controlled evaluation plan

**Status:** frozen for official Phase 2 runs after the P2-003 Kaggle readiness check. Phase 1 was measured locally.

## Comparison and ablations

| Variant | Effective objective | Role |
|---|---|---|
| Base NTP | $L_1$ | One-horizon reference |
| Standard MTP | $L_1+0.5 L_2$ | Principal comparator |
| GA-MTP | $L_1+\operatorname{sg}(0.5 A M)L_2$ | Proposed method |
| Alignment-only | $L_1+\operatorname{sg}(0.5 A)L_2$ | Removes the magnitude cap |
| Magnitude-cap-only | $L_1+\operatorname{sg}(0.5 M)L_2$ | Removes the alignment gate |

Here $A=\max(0,c)$, $M=\min(1,\lVert g_1\rVert_2/(0.5\lVert g_2\rVert_2+\epsilon))$, and $\operatorname{sg}$ stops gradients. Apply the same valid-target, zero-norm, and numerical safeguards to the adaptive variants. All variants with a second head use the same architecture and per-seed auxiliary initialization. Base NTP uses the same pretrained primary model.

## Frozen training configuration

- Run all five variants for **30 epochs** each on seeds **417, 418, and 419**. Use one Tesla T4 per run, FP16 with loss scale 128, micro-batch 32, sequence length 128, AdamW at $10^{-4}$, weight decay $0.01$, and gradient clipping at $1.0$. The [machine-readable plan](../experiments/phase2.json) pins the software and per-epoch budget. The matched budget does not imply equal FLOPs.
- Keep the model, tokenizer, dataset revisions and packing defined by the [Phase 1 config](../results/phase1/config.json). Match shuffled order within each seed. Each epoch has 595 verified optimizer updates and 2,393,704 nonpadding input tokens. Prepare only training and validation for these jobs.
- Compare full Head 1 validation before training and after every epoch. Save recoverable state after each epoch and periodically during training. Keep the latest two recovery states and retain the terminal inference checkpoint, validation metrics, update diagnostics, and resource logs.
- Complete all five seed-417 configurations before starting seed 418, then repeat for 419. Start seed 417 with Base NTP, Standard MTP, and GA-MTP on one account and the two ablations on the other. Alternate the three-run assignment across subsequent seeds and confirm quota before each shard.
- The two accounts showed 29 and 28 hours of available T4 allocation when checked. The P2-002 sweep estimates 31.46 GPU-hours of training at 30 epochs across all 15 runs. The P2-003 readiness check passed 128 updates for both baselines and ablations, and ran GA-MTP for a full 595-update epoch including checkpoint recovery. Allow additional time for validation, checkpoints, notebook startup, and retries. Use the same source commit, image, and software on both accounts.

## Metrics and reporting

- **Primary:** final full-validation Head 1 perplexity. Report the paired difference $\mathrm{PPL}_{\mathrm{GA}}-\mathrm{PPL}_{\mathrm{standard}}$ by seed, with negative values favoring GA-MTP.
- **Secondary:** Head 1 cross-entropy and top-1 accuracy. Use valid-token aggregation and report the denominator. Keep the test split untouched throughout official training and validation. Run a separate held-out evaluation from terminal checkpoints once the training and evaluation rules are frozen, without using test observations to select settings.
- **Resources:** active training and elapsed wall time, logging and checkpoint overhead, peak allocated/reserved CUDA memory, and trainable parameters. Use the same timing boundaries across variants and disclose failures or resumes.
- **Diagnostics:** log the cosine and adaptive-weight distributions, fraction of optimizer updates with zero auxiliary weight, and separate reasons for zero weight. Report undefined cosine counts and denominator. Log norm ratios and whether the magnitude cap binds so the two ablations are interpretable. NTP has no auxiliary diagnostics. If collecting comparable cosine diagnostics for Standard MTP, run a separately labeled Kaggle instrumentation pass at the matched setup and keep that diagnostic overhead out of its main runtime, or account for it explicitly in a separate timing row.
- Report degraded or null outcomes and the amount of auxiliary suppression. Separate conclusions about the primary metric from observations about training cost and controller behavior.

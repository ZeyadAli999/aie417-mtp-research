# P2-005 three-seed validation review

All 15 registered Phase 2 runs passed evidence verification. Each completed 30 epochs, 17,850 optimizer updates, and 71,811,120 nonpadding input tokens. Each terminal result covers 245,511 validation targets. The official training revision is `fe272597e4df7c20bba46cb81e2b7b16725c9915`. The analysis is ready for scientific supervisor review and project owner approval.

## Registered comparison

The primary endpoint is terminal full-validation Head 1 perplexity at epoch 30. The paired difference is GA-MTP minus Standard MTP. The relative difference uses that seed's Standard MTP perplexity as its denominator.

| Seed | Standard MTP | GA-MTP | Difference | Relative difference |
|---|---:|---:|---:|---:|
| 417 | 59.478 | 80.391 | +20.913 | +35.16% |
| 418 | 60.554 | 79.293 | +18.739 | +30.95% |
| 419 | 59.881 | 79.788 | +19.907 | +33.24% |
| Mean ± sample SD | 59.971 ± 0.543 | 79.824 ± 0.550 | +19.853 ± 1.088 | +33.12 ± 2.11 percentage points |

GA-MTP finished with higher perplexity in all three matched seeds. All three differences are positive, so the absolute magnitudes have the same mean and sample SD as the signed differences. These are descriptive results for three seeds of this model, data, and training schedule. The aggregate records the arithmetic mean of run perplexities separately from the exponential of mean cross-entropy. For example, Standard MTP gives 59.971 and 59.969 respectively.

## Learning trajectories and ablations

Validation reached minimum perplexity at epoch 3 for NTP, epochs 3–4 for GA-MTP and alignment only, and epochs 8–9 for Standard MTP and magnitude cap only. The terminal increase over each run's minimum was 95.44–98.52 PPL for NTP, 39.26–40.27 for GA-MTP, 39.05–41.03 for alignment only, 19.25–20.38 for Standard MTP, and 18.31–19.74 for magnitude cap only. Mean training Head 1 loss fell between the best validation epoch and epoch 30 in all 15 runs. This pattern is consistent with possible overfitting. Training loss is the mean of per-update loss means, while validation loss is weighted by valid targets. Minimum perplexity by epoch is a secondary descriptive result. The registered endpoint and checkpoint selection use epoch 30.

The cap flag is counted only when the run recorded a Boolean diagnostic. In the three GA-MTP and three magnitude cap only runs, the cap activated on **0 of 17,850 eligible updates per run**. The count in seed 419 was 0 of 17,850 for each of those two variants. Alignment only has no cap diagnostic. Magnitude cap only kept λ = 0.5 at every update in all three seeds. Its terminal differences from Standard MTP, −0.920, −0.585, and +0.019 PPL, cannot be attributed to active magnitude capping. The code adds diagnostic gradient calculations for the cap variant, and the cause of the small metric differences remains unresolved.

GA-MTP's mean hidden gradient cosine was 0.0252–0.0261 across seeds. Cosine was defined on every recorded update for the adaptive variants. All zero-weight events for GA-MTP and alignment only were labeled nonpositive cosine, with counts of 11, 38, and 86 per 17,850 updates in the three seeds. GA-MTP's median primary-to-scaled-auxiliary norm ratio ranged from 1.621 to 1.627. Its mean λ ranged from 0.01262 to 0.01305, about 2.5–2.6% of Standard MTP's nominal auxiliary coefficient. The alignment gate accounts for this suppression when the cap is inactive. GA-MTP and alignment only had nearly equal mean terminal PPL, 79.824 and 79.828. Their validation trajectories and the two fixed-weight trajectories describe an association with the logged weights. The gradient diagnostic measures alignment at the shared hidden state, and these runs do not isolate a causal effect on validation or generalization.

GA-MTP averaged 149.3 minutes of active training against 122.4 minutes for Standard MTP. The run metrics distinguish active training from elapsed process time. Memory is the observed CUDA allocator peak on the device used by the process. Each shard exposed two Tesla T4 devices, and the training code uses one CUDA device without parallelism. There is no per-device utilization trace, individual notebook duration measurement, or per-kernel quota charge receipt in the manifest. Neither time measure is Kaggle billing.

## Evidence and supervisor reconciliation

The five seed-419 metrics and five event logs, plus the two completion receipts, are retained under `%LOCALAPPDATA%\AIE417-Kaggle\results` beside the seed-417 and seed-418 files. Each official version's file listing is archived as `published_files.json` at its shard root. The manifest identifies the kernel and version, evidence path relative to its shard root, file size in bytes and SHA-256 for metrics, event logs, status receipts and listing receipts. It records exact versions, provenance, terminal metrics, matched budgets, published terminal and recovery checkpoint paths, and times of the completion events in UTC.

The original local supervisor is stopped. Its preserved `progress.json` had last update `2026-12-15T05:49:00.153651+00:00`, with 10 complete runs and seed 419 still marked running. SHA-256 of that file is `4bdc0563fa6e18b00b55b05b9f45f50e30068d31f2abdf1c3b1d98ae662b8cbf`. The archived Kaggle receipts supersede this snapshot for status reporting. Both seed-419 official v1 shards completed, with the last run completion at 07:45:40 UTC on 15 December (Yousef) and 06:26:13 UTC (Zeyad). These are recorded configuration completion times. The scheduler was left stopped, and no duplicate submissions were made.

Successful official run histories contain no recorded failure, interruption, resume, or skipped-batch event. The earlier version 1 of the Yousef seed-417 shard returned `ERROR` and its logs show `nvidia-smi: command not found` and shell exit 127, with no initial checkpoint identity or epoch validation event. Its successful official version 2 supplies this shard's evidence. The KV-cache benchmark remains complete and separate from the Phase 2 training comparison.

Published listings establish availability for all 15 terminal checkpoints. Checkpoint byte integrity remains unverified. Large checkpoints were left in Kaggle. The recorded update and token cursors match within each seed under the frozen deterministic ordering implementation. The source logs do not contain per-example order hashes or auxiliary initialization hashes. The matched-run verification covers the recorded evidence and checks it for consistency with frozen source, budgets, data and backbone identity.

## Files and reproduction

| Artifact | Contents |
|---|---|
| [evidence_manifest.json](evidence_manifest.json) | Fifteen run records and six shard receipts |
| [terminal_metrics.csv](terminal_metrics.csv) | Terminal and best validation values, active and elapsed time, memory, and parameter counts |
| [per_epoch.csv](per_epoch.csv), [selected_epochs.csv](selected_epochs.csv) | All 450 epochs and the 90 requested observations at epochs 1, 5, 10, 15, 20, 30 |
| [paired_primary.csv](paired_primary.csv), [summary.json](summary.json) | Paired results, means and sample SDs, full trajectories and diagnostics |
| [controller_diagnostics.csv](controller_diagnostics.csv), [controller_by_run.csv](controller_by_run.csv) | Per-epoch and run-level controller exports. Empty cells indicate unavailable or inapplicable values. |
| [test_receipt.txt](test_receipt.txt) | CPU regression execution log with time, environment, command and revision |

Figure PDFs and matching PNGs are generated directly from the values exported to JSON and CSV. Line plots show means and bands of ±1 sample SD across seeds. Paired and terminal/resource plots show individual seed points and mark mean ±1 sample SD. Figures use a 7.16 inch two-column width or a 3.5 inch single-column width for the paired comparison. An independent check matched each CSV row against its JSON record, recalculated paired differences and sample SDs, and matched the terminal rows against the evidence manifest. A second generation reproduced all 20 generated files byte for byte. The regression suite also verifies the means and SD bands passed to the plotting library.

- [Validation trajectories](validation_trajectories.pdf)
- [Training versus validation](training_validation.pdf)
- [Terminal performance](terminal_performance.pdf)
- [Paired primary comparison](paired_primary.pdf)
- [Controller diagnostics](controller_diagnostics.pdf)
- [Resource comparison](resource_comparison.pdf)

From the repository root, use Python 3.12 with Matplotlib 3.10.9 to regenerate into a separate directory. The input root uses the existing shard layout documented above. The CPU analysis reads metrics, event logs, status receipts and listings from disk. It requires all 15 verified runs in final mode.

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
python -B -m tools.analyze_phase2 --final --input-root "$env:LOCALAPPDATA\AIE417-Kaggle\results" --output-dir "$env:TEMP\aie417-p2-005-reproduction"
python -B -m pytest -q
```

The frozen protocol, Phase 1 artifacts, and prior two-seed preliminary directory were preserved. The scientific supervisor and project owner must review this validation analysis and authorize the held-out evaluation rules before that evaluation. The next checkpoint may also require verifying terminal checkpoint bytes when the designated files are retrieved.

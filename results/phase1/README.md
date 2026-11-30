# Controlled Phase 1 results

Both variants started from byte-identical pretrained DistilGPT2 weights and trained on the same seeded WikiText-2 sequence order on the RTX 3050 Laptop GPU. Each completed 19,015 AdamW updates over 2,393,698 nonpadding tokens in BF16. The experiment used seed 417, sequence length 128, micro-batch 1, learning rate 0.0001, weight decay 0.01, and gradient clipping at 1.0. The MTP auxiliary loss weight was 0.5. The training source was commit `987c22756ce3e679c737d9b05d3bf382bb145800`. See the [frozen configuration](config.json) for exact model and data revisions, hashes, and settings.

| Metric | NTP | MTP |
|---|---:|---:|
| Initial validation cross-entropy | 4.5010 | 4.5010 |
| Initial validation perplexity | 90.10 | 90.10 |
| Initial validation top-1 accuracy | 25.84% | 25.84% |
| Final validation cross-entropy | 3.8704 | 3.8781 |
| Final validation perplexity | 47.96 | 48.33 |
| Final validation top-1 accuracy | 34.42% | 34.32% |
| Final correct validation targets (of 245,511) | 84,507 | 84,270 |
| Mean Head 1 training loss across updates | 3.8471 | 3.8607 |
| Mean Head 2 training loss across updates | — | 5.8728 |
| Active optimizer loop (s) | 1,618.44 | 1,623.97 |
| Update logging within optimizer loop (s) | 2.96 | 2.47 |
| Periodic recovery checkpoint I/O (s) | 129.25 | 55.83 |
| Final inference checkpoint I/O (s) | 1.72 | 0.51 |
| Elapsed wall time (s) | 1,787.88 | 1,719.88 |
| Peak CUDA allocated / reserved (MiB) | 1,582.9 / 1,812.0 | 1,606.3 / 1,840.0 |
| Trainable parameters | 81,912,576 | 82,502,400 |

Both runs improved from the pretrained starting point. NTP finished with 0.37 lower perplexity and 237 more correct validation tokens (0.097 percentage points). MTP added 589,824 parameters and about 23.4 MiB of peak allocated memory. Its optimizer loop took 5.53 seconds longer. Its shorter elapsed wall time mainly reflects lower checkpoint I/O. Matched data and update budgets do not imply equal FLOPs.

The event logs and saved histories agree at every update. The per-update token counts also match the seeded order reconstructed from the prepared training file. Both runs completed without failures or resumes, and used the same 245,511 Head 1 targets at each validation pass. Standalone BF16 evaluation reloaded each final checkpoint and reproduced all recorded validation metrics exactly. This is one seed and one training pass. It supports a comparison at this configuration, with no test-set or across-seed conclusion.

- [Machine-readable metrics](metrics.json), including timings, checkpoints, and package versions.
- [Raw Head 1 training traces](head1-training.png). Every recorded update is plotted on shared scales.
- [Validation perplexity and accuracy](validation.png), [training time and CUDA memory](runtime-memory.png), and [parameter counts](parameters.png).

The [NTP trace](ntp-updates.csv.gz) and [MTP trace](mtp-updates.csv.gz) each contain one row per optimizer update. Columns are update, cumulative nonpadding tokens, primary loss, auxiliary loss (blank for NTP), and the actual combined objective. Values use round-trip decimal precision. The [trace manifest](traces.json) records counts, columns, and SHA-256 checksums. Its checked metadata files preserve source commit, package versions, hardware, run metadata, pinned data and model revisions, and hashes.

From the repository root, run `python tools/publish_phase1.py --verify-only` to check the archive with the standard library, or `python tools/publish_phase1.py --output reproduced-figures` with Matplotlib 3.10.9 to regenerate all four figures. Neither command requires raw runs, a dataset download, CUDA, or checkpoint files. The full logs and model weights remain local under the ignored `runs/phase1-controlled/` directory.

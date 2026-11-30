# Phase 1 progress

The controlled experiment is complete. See the [measured comparison](../results/phase1/README.md) for the full validation results, matched data budget, training costs, and figures. The sections below record the earlier preparation and smoke tests.

The feature branch implements pinned WikiText preparation, matched full-parameter training, Head 1 validation, and weights-only checkpoints. All 15 numerical CPU tests passed with pytest 9.0.2.

## Prepared data

DistilGPT2 revision `2290a62682d06624634c1f46a6ad5be0f47f38aa`. WikiText revision `b08601e04326c79dfdd32d625aee71d232d685c3`, configuration `wikitext-2-raw-v1`. Counts reflect article-local packing at sequence length 128. Nonpadding counts include one inserted EOS per article.

| Split | Raw rows | Articles | Sequences | Nonpadding tokens | Pad positions | Head 1 targets | Head 2 targets |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 36,718 | 629 | 19,021 | 2,393,704 | 40,984 | 2,374,683 | 2,355,668 |
| Validation | 3,760 | 60 | 1,966 | 247,477 | 4,171 | 245,511 | 243,546 |
| Test | 4,358 | 62 | 2,247 | 283,489 | 4,127 | 281,242 | 278,996 |

Six training sequences contain a single token and are skipped at batch size one. One complete pass uses 19,015 updates over 2,393,698 nonpadding input tokens. Test preparation recorded only counts.

## Real-data CUDA smoke

Both variants loaded pretrained weights, used BF16 autocast on the RTX 3050 Laptop GPU, and completed 20 updates on the same 2,456 training input tokens. Validation used the first 32 batches and scored 3,964 Head 1 targets. The development environment used Python 3.12.7, PyTorch 2.11.0+cu128, CUDA 12.8, Transformers 5.8.0, Datasets 4.8.4, and pytest 9.0.2.

| Metric | NTP | MTP |
|---|---:|---:|
| Trainable parameters | 81,912,576 | 82,502,400 |
| Training objective, first → last step | 5.0578 → 4.2836 | 29.4262 → 9.1384 |
| Mean training Head 1 loss across updates | 4.4780 | 5.0569 |
| Mean training Head 2 loss across updates | — | 15.8834 |
| Validation Head 1 cross-entropy | 4.2262 | 4.6138 |
| Validation Head 1 perplexity | 68.46 | 100.87 |
| Validation Head 1 top-1 accuracy | 29.82% | 25.98% |
| Training loop time | 2.209 s | 2.294 s |
| Peak CUDA allocated | 1,583.2 MiB | 1,607.0 MiB |
| Peak CUDA reserved | 1,676 MiB | 1,836 MiB |

After clipping, sampled shared attention gradient norms ranged 0.0563–0.0933 in NTP and 0.0214–0.1657 in MTP. Auxiliary projection gradient norms ranged 0.3359–0.9489 in MTP. The sampled weights changed in all 40 updates, and both runs saved local checkpoints. The separate auxiliary-only gradient test confirmed that Head 2 reaches both the projection and the shared trunk.

The earlier FP16 MTP attempt failed on its first backward pass at initial loss scale 4,096. Both variants were rerun in BF16 for the matched comparison. These smoke metrics use a small validation prefix and do not establish which objective performs better. At the measured training-loop rates, one complete pass is approximately 35 minutes for NTP and 36 minutes for MTP, excluding full validation, model loading, and checkpoint writes. Sustained runtime may differ.

# Defense guide

Bring the [slide PDF](slides/defense.pdf) and open the [demo](HANDOFF.md) before beginning. Aim for nine minutes plus Q&A. The allocation balances technical content and speaking time and is provisional. It assigns presentation duties only.

| Speaker | Slides | Time | Technical scope and first Q&A responsibility |
|---|---:|---:|---|
| Zeyad Said | 1–4 | 3:00 | Question, tokenization, horizons, Phase 1 result and V1 gradient equation |
| Khaled Mohamed | 5–8 | 3:00 | Matched design, validation, ablations and the V2 gate |
| Fatema Fathy | 9–12 | 3:00 | Held-out interpretation, numerical parity, cache benchmark and live demonstration |

All three members should answer every group of questions. On a follow-up outside your speaking block, answer first and invite the section lead to add one detail.

## One cue per slide

| Slide | Cue |
|---|---|
| 1 | We asked whether a gradient-dependent weight helps an existing two-head model. Start with why there is a second head. |
| 2 | Point to the shared hidden state. The top branch predicts the next token and the lower branch predicts the following token. Explain the length mask. |
| 3 | Give both Phase 1 perplexities and the large first auxiliary loss. That loss prompted a measurement, not a diagnosis of conflict. |
| 4 | Walk from the two VJPs to cosine and norm cap, then to one detached weighted backward pass. |
| 5 | Show how each seed holds all five arms and the same training exposure. State that epoch 30 was fixed before testing. |
| 6 | Read the registered Standard and V1 validation PPLs and paired difference. State that the two ablations answer different questions. |
| 7 | Use the invariant cap and small positive cosine to explain why the weight was about 0.013. Keep the performance mechanism qualified. |
| 8 | Explain the saturation at 0.05. Read the separate pilot and long-horizon endpoints and the remaining 0.782 PPL gap. |
| 9 | Point to the held-out denominator and each paired test gap. Explain why the development evidence cannot choose test weights. |
| 10 | Explain prefill and one-token decode with stored K/V. Give the historical FP16 near-tie example. |
| 11 | Give the FP32 T4 scope and parity count. Point to latency and memory at 512 prompt tokens. |
| 12 | Run the short demo and finish with the frozen result and the next independent test. |
| 13, backup | Distinguish decreasing training CE from diverging validation. Explain why selecting an earlier checkpoint would change the study. |
| 14, backup | State that the threshold-5 validation change missed both effect gates. Keep the 36.5568% observation in its development arm. |

## Probable individual questions

### Slides 1–4 · Architecture, data and gradient flow

- **What does Head 2 predict?** The token at offset +2 from the same causal prefix. It applies a bias-free linear map followed by the tied vocabulary projection.
- **Can EOS and padding share an ID?** Yes. The length mask decides which positions are real. Every source-through-target position has to be valid.
- **What distinguishes the objectives?** NTP uses $L_1$. Standard adds $0.5L_2$. V1 adds $\lambda L_2$ using a detached coefficient from the two gradients at $h$.
- **Why detach the weight?** It supplies one minibatch scalar. Detaching prevents gradients through the coefficient and gradient probes. The weighted objective still updates the trunk, tied projection and auxiliary transform.

### Slides 5–8 · Fairness, metrics and ablations

- **How was the comparison fair?** A seed block shares the pretrained backbone, data policy, epochs, tokens and optimizer updates. The MTP variants also share parameter count and initialization policy. The official T4 recipe is FP16, batch 32, context 128, AdamW at $10^{-4}$ and clip 1.0.
- **How do you compute CE, PPL and accuracy?** CE is summed next-token negative log likelihood divided by the count of valid targets. PPL is its exponential. Accuracy is the number of correct argmax predictions divided by the same count.
- **Why did V1 give weak auxiliary supervision?** The gate multiplies by the positive cosine, which was usually near 0.025. The cap never activated, and exact zeros were rare. This locates the weight suppression. The experiment cannot isolate how much of the score gap comes from smaller weights or their scheduling.
- **What improved in V2?** Small positive cosines received larger weights. Seed-502 development PPL improved from 79.871 to 62.128 at epoch 30, with Standard at 61.346. The independent study and matched fixed-dose control remain deferred.

### Slides 9–12 · Held-out testing, caching and reproducibility

- **Why use epoch 30?** It was the registered comparison at matched exposure. The best validation epoch describes learning dynamics. All 15 test scores come from the same predetermined endpoint.
- **When is test allowed into the workflow?** After fixing configuration, evaluation and checkpoint choices. Validation informed development. The held-out test compares the frozen original cohort.
- **What does caching save?** It saves recomputing previous positions' keys, values and hidden states. It stores K/V for each layer and each previous position, and the new query still attends over the prefix.
- **Why did the FP16 run diverge?** The historical full-prefix logits tied near the argmax. A small FP16 cached margin changed the chosen second token. The verified FP32 grid matched exactly across 328 pairs. Token parity by itself allows small logit differences.
- **How do you reproduce the result?** Verify source and checkpoint digests. Regenerate validation and benchmark figures from archived metrics, then run the offline CPU inference with the pinned tokenizer. We tested one backbone and corpus and have three official seeds.

## 60–90 second demo

1. Show the dashboard's official three-model table. State that these are epoch-30 archived scores.
2. Open **CPU demonstration**. Enter the rehearsed custom prompt “In the laboratory, the researchers recorded” and request eight new tokens. Run the three seed-417 checkpoints in turn. Point out the identical token sequences and measured milliseconds for each cache pair.
3. Open **KV-cache benchmark** for the archived FP32 T4 results. Give 2.802× overall, 5.530× at 512 prompt tokens and 328/328 exact token pairs.
4. If live inference is unavailable, use the offline server's **Show archived outputs from all three models** panel. Identify its times as rehearsal measurements. Use the slide tables and bundled [CPU receipt](receipts/cpu-demo.json) if the browser is unavailable.

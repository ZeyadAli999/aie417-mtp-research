# Experiment protocol

This document describes the completed local Phase 1 run. All future training is planned on Kaggle under the [Phase 2 protocol](PHASE2_PROTOCOL.md).

1. Prepare the pinned official splits with the same tokenizer and sequence length. Compare models using the same shuffled sequence order, seed, batch size, optimizer settings, precision, and update limit. Input tokens count nonpadding tokens including EOS. Training skips batches with zero next-token targets.
2. Start with seed 417, sequence length 128, micro-batch 1, full-parameter AdamW (learning rate 1e-4, weight decay 0.01), gradient norm clipping at 1.0, BF16 autocast, and auxiliary weight 0.5. The shuffle is seeded by seed plus epoch and the model RNG is reset after loading and head initialization. BF16 is the default because the first FP16 MTP smoke attempt overflowed at a loss scale of 4,096. FP16 remains selectable with a conservative initial scale of 128 and should be smoke-tested before use.
3. Use Head 1 on validation for both models. Sum loss and correct predictions over valid next-token targets. Divide by the valid token count and exponentiate mean cross-entropy for perplexity.
4. Report training loop time, peak PyTorch CUDA allocation and reservation, update count, input tokens, parameters, versions, hardware, and precision. Timing excludes model loading, validation and checkpoint writes. For the bounded smoke use 20 updates and the first 32 validation batches. Use the full validation split for the controlled experiment and reserve test metrics until configurations are frozen.
5. Compare matched budgets over multiple seeds when time permits. Treat the smoke run as an integration check. Pretrained exposure to benchmark text is unknown, so this setup cannot establish from-scratch sample-efficiency claims.

## Frozen controlled run

Use [the frozen configuration](../experiments/phase1.json), which records the existing prepared train and validation file hashes, the shared pretrained backbone hash, and the validation target hash. Both variants train from the same pretrained weights and shuffled sequence order for 19,015 AdamW updates over 2,393,698 input tokens. Evaluate all 245,511 Head 1 targets before and after training. Matching input tokens and optimizer updates matches the data budget. MTP computes another projection and cross-entropy and therefore uses additional FLOPs.

Training time covers the optimizer loop including per-update logging, excludes recovery checkpoint writes and evaluation, and is reported separately from elapsed wall-clock time. Elapsed wall-clock time begins before initial validation and includes downtime, recovery writes and final inference checkpoint I/O. If a run resumes, the active training figure describes the retained update history. The persistent event log records which previously logged updates were replayed.

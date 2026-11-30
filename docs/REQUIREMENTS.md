# Phase 1 requirements

- Prepare the official WikiText-2 raw splits independently and pin the tokenizer and dataset revisions.
- Compare pretrained DistilGPT2 next-token prediction (NTP) and two-horizon prediction (MTP) under matched update and token budgets.
- Validate both models through Head 1. Record token-weighted cross-entropy, perplexity, top-1 accuracy, resource use, and reproducibility metadata.
- Verify numerical correctness using small CPU tests and run two bounded real-data CUDA smoke tests.
- Keep held-out test metrics for the final experiment.

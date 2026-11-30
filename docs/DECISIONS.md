# Decisions

- Use DistilGPT2 for both models and pin the source snapshot. Use a trainable linear auxiliary head with the shared vocabulary projection to fit the local GPU.
- Group article rows before packing, keep each tail, and accept omitted targets at fixed window boundaries. Apply this policy to all variants and splits.
- Use the local `.venv-dev` with system packages temporarily to reuse the verified CUDA wheel. Keep the previous isolated environment separately. Use a fresh isolated venv and official wheels for replication.
- Record weights, model config, seed, hyperparameters, split revisions and metric metadata in checkpoints. Optimizer state and automatic resume are outside Phase 1. Checkpoints stay local.

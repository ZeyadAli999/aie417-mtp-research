# Decisions

- Use DistilGPT2 for both models and pin the source snapshot. Use a trainable linear auxiliary head with the shared vocabulary projection to fit the local GPU.
- Group article rows before packing, keep each tail, and accept omitted targets at fixed window boundaries. Apply this policy to all variants and splits.
- Use the local `.venv-dev` with system packages temporarily to reuse the verified CUDA wheel. Keep the previous isolated environment separately. Use a fresh isolated venv and official wheels for replication.
- Keep the original weights-only inference format. Separate atomic training recovery files store the optimizer, scaler, Python/NumPy/PyTorch RNG, exact data cursor, token counts, history, and experiment identity. Keep the latest two by default. Resume requires the same committed source, packages, hardware, hyperparameters, and prepared data.

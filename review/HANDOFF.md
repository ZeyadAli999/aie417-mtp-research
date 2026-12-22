# Final defense handoff

The [submission list](SUBMISSION.md) identifies university files. The [rubric checklist](RUBRIC.md), [defense notes](DEFENSE.md), [receipt index](receipts/README.md) and [claim map](CLAIMS.md) identify evidence for review.

## Launch on the presentation laptop

Keep the existing local P2-014 worktree, Python environment, pinned tokenizer snapshot and retained seed-417 checkpoints in place. The machine rehearsed these files. The launcher enables Hugging Face offline mode and uses the local tokenization files. Each checkpoint is checked against the frozen digest before loading.

From the repository root, open two PowerShell windows. Keep the servers running while presenting.

```powershell
.\tools\launch-defense.cmd
```

Open the [live comparison](http://127.0.0.1:8184/) and then **CPU demonstration**. The same launcher opens by double-clicking it in File Explorer.

In the other window, run the evidence-only fallback.

```powershell
.\tools\launch-defense.cmd offline
```

Open the [fallback](http://127.0.0.1:8185/#demo). Select **Show archived outputs from all three models**. The fallback needs Python only and loads the archived rehearsal from disk.

### 60–90 second sequence

1. Show the overview's official epoch-30 table. Point out the validation and held-out blocks.
2. Open the live demo, enter **In the laboratory, the researchers recorded** and request eight new tokens. Generate on Base NTP, Standard MTP and GA-MTP V1. Show the actual continuations, measured CPU milliseconds and cache parity for each model. The tested prompt and outputs are in the [laptop receipt](receipts/presentation-laptop.json).
3. Open **KV-cache benchmark** for the archived FP32 T4 results. Quote 2.802× across the primary grid, 5.530× at 512 prompt tokens, and 328/328 exact pairs across 41 workloads. CPU timings are individual local measurements on the project weights.
4. If the live server is unavailable, open the evidence-only tab. Introduce the displayed outputs as archived CPU rehearsal evidence. Keep the slide PDF open as the final fallback.

### If the private model files are moved

The live launcher uses the retained files at `%LOCALAPPDATA%\AIE417-Kaggle\p2-006b-inputs`. It reuses `417-ntp.pt`, `417-mtp.pt` and `417-ga_mtp.pt`. The pinned tokenizer snapshot is `2290a62682d06624634c1f46a6ad5be0f47f38aa`. Keep checkpoints and tokenizer files outside the review ZIP. On a different laptop where the same dependencies and private files are installed, set `HF_HUB_OFFLINE=1` in the environment and run:

```powershell
python -m tools.review_server --live --port 8184 --checkpoints X:/private-checkpoints --tokenizer X:/pinned-tokenizer
```

## Evidence and limits

- The [archived FP32 T4 benchmark](../results/review/cache/benchmark.json), [official scores](../results/review/held-out/held_out_report.json) and 31 training histories remain frozen. The local rehearsal adds CPU inference measurements only.
- V2 development evidence and the historical FP16 parity exception remain labeled. The prospective independent validation remains deferred.
- The technical defense is a team responsibility. The owner confirmed the existing author list and affiliation. Individual contributions and provisional speaking assignments still await team confirmation.
- Before public release, approve the exact revision and raw evidence asset. The [submission instructions](SUBMISSION.md) cover publication, licensing and the university upload.

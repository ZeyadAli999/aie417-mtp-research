# P2-001 Kaggle feasibility

Each team member runs a private Kaggle Notebook from their own account and checks their available GPU allocation. Choose the same accelerator type and notebook image, enable Internet, and use the same full Git commit. For T4 x2 the benchmark uses device 0 and records both visible GPUs. Keep the two JSON reports separate if the accelerator or software differs. See the [Kaggle notebook settings](https://www.kaggle.com/docs/notebooks).

If the branch is available on GitHub, clone it and check out the agreed commit. For a local-only branch, run `git bundle create p2-001.bundle feat/phase2-research` from the Phase 2 checkout and use the bundle as a private Kaggle input on each account. Clone the bundle from its mounted path with `git clone -b feat/phase2-research /kaggle/input/<input>/p2-001.bundle /tmp/mtp-research` and check out the agreed commit in `/tmp/mtp-research`.

Run this in a Kaggle `%%bash` cell from either checkout. Use the full commit hash agreed by both members.

```bash
set -euo pipefail
cd /tmp/mtp-research
SOURCE_COMMIT=<full-commit-hash>
git checkout --detach "$SOURCE_COMMIT"
python -m venv --without-pip /tmp/p2-001-venv
PY=/tmp/p2-001-venv/bin/python
python -m pip --python "$PY" install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip --python "$PY" install --no-cache-dir -r requirements.txt
"$PY" -u -m mtp.benchmark --source-commit "$SOURCE_COMMIT" --output /kaggle/working/p2-001.json
```

Save or download `/kaggle/working/p2-001.json` with the cell log and stop the GPU session. The runner writes its report after each attempted case. If dependency installation fails before the runner starts, retain the installation error from the cell log.

The sweep starts each case from the pinned weights and checks three warm-up and eight timed AdamW updates. A failed batch ends the ladder for that variant and precision. FP16 uses loss scaling at 128 and requires finite unscaled gradients and actual parameter changes without skipped updates. BF16 runs only where PyTorch reports native support. The runner uses the existing WikiText-2 packing and reads training batches only. Training-only epoch estimates divide the packed training token count by measured nonpadding throughput.

The 10-, 20-, and 30-epoch projections use one passing batch size and precision shared by both baselines. The illustrative five-configuration total uses Standard MTP throughput for the three adaptive variants. Their controller costs and actual five-configuration total remain unknown. Compare both reports and the available quota before choosing an epoch horizon. Longer-run stability, validation, and recovery costs still need evidence before any official training.

For P2-002, add `--adaptive --output /kaggle/working/p2-002.json` to the benchmark command in place of the P2-001 output flag. On T4 the runner compares all five variants in FP16 starting at micro-batch 32 and retries all five at a smaller common size if needed. For subsequent training, `python -m mtp.train --help` lists the five variant names and the `--epochs` budget. Epoch mode validates and saves recovery at each epoch boundary. An interrupted run can use `--resume` with the latest recovery file and the same configuration.

## P2-004 KV-cache inference

Try the same prompt with both decode modes using `python -m mtp.inference "The tallest mountain in Africa is" --new-tokens 16 --cache both`. The demo defaults to CPU and also accepts `--device cuda` or `--checkpoint PATH` for a Phase 2 inference checkpoint.

On Kaggle T4, use the pinned checkout and installation commands above, then run `"$PY" -m mtp.inference_benchmark --source-commit "$SOURCE_COMMIT"`. The JSON in `/kaggle/working/p2-004.json` contains paired measurements for three prompts at 16, 64, and 128 new tokens. Both modes use one FP16 DistilGPT2 model in evaluation mode and the same fixed-length greedy decoding. Each case has two warm-ups and five synchronized measurements per mode, with alternating order. Latency includes prompt prefill and decode. Throughput counts generated tokens. Peak memory is measured in a separate pass with the model resident. The report compares exact token IDs across modes and repeated requests.

# AIE417 MTP Research

Phase 1 compares next-token prediction with a two-horizon objective on DistilGPT2 and WikiText-2. The experiment uses the official WikiText splits and evaluates both variants on their next-token predictions.

## Setup

Use Python 3.12. For a fresh Windows CUDA 12.8 environment, the Windows dependency specification pins the PyTorch wheel with its SHA-256 and constrains its supporting packages:

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-win-cu128.txt
```

For CPU tests, create a fresh venv, activate it, then run `python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu` and `python -m pip install -r requirements.txt`. For other GPU platforms, select the matching PyTorch 2.11.0 wheel from [official instructions](https://pytorch.org/get-started/previous-versions/) before installing `requirements.txt`.

The development machine temporarily uses `.venv-dev` from `python -m venv --system-site-packages .venv-dev`. It inherits the existing PyTorch 2.11.0+cu128 and Transformers 5.8.0 and installs missing data and test dependencies locally. Set `$py = ".\.venv-dev\Scripts\python.exe"` for that environment. System packages make it machine-specific.

## Phase 1 smoke run

```powershell
& $py -m pytest -q
& $py -m mtp.data --output data/wikitext2-128 --sequence-length 128
& $py -m mtp.train --variant ntp --updates 20 --eval-batches 32 --output runs/smoke-ntp
& $py -m mtp.train --variant mtp --updates 20 --eval-batches 32 --output runs/smoke-mtp
```

First use downloads the pinned model and dataset from Hugging Face. Use a fresh output directory per run. Prepared splits, per-step metrics and weights stay local. See [architecture](docs/ARCHITECTURE.md), [protocol](docs/EXPERIMENT_PROTOCOL.md), and [progress](docs/PROGRESS.md).

## Controlled Phase 1 run

The [frozen config](experiments/phase1.json) runs NTP and MTP sequentially on the RTX 3050. Use the existing prepared dataset and the same clean commit when resuming.

```powershell
& $py -m mtp.experiment
& $py -m mtp.experiment --resume
& $py -m mtp.evaluate --checkpoint runs/phase1-controlled/ntp/checkpoint.pt --split validation
```

Use the first command for a fresh run, the second only after an interruption, and the third for independent Head 1 evaluation. Validation is the evaluation CLI default. The held-out test split requires explicit `--split test` and is reserved for final evaluation. Each training variant keeps a local `events.jsonl`, console log, full metrics, inference checkpoint and the latest two recovery files, saved at update 0, every 1,000 updates and the run endpoint. The launcher resumes from the newest recovery file and skips a completed variant.

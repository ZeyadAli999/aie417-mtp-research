# AIE417 MTP Research

Phase 1 compares next-token prediction with a two-horizon objective on DistilGPT2 and WikiText-2. The experiment uses the official WikiText splits and evaluates both variants on their next-token predictions.

- [Completed Phase 1 comparison, archive, and figures](results/phase1/README.md)
- [Frozen configuration and exact measured metrics](results/phase1/config.json) ([metrics JSON](results/phase1/metrics.json))
- [IEEE conference paper draft and build instructions](paper/README.md)
- [GA-MTP research proposal](docs/RESEARCH_PROPOSAL.md), [Phase 2 protocol](docs/PHASE2_PROTOCOL.md), and [instructor discussion guide](docs/DISCUSSION_GUIDE.md)

## Setup

Use Python 3.12. For a fresh Windows CUDA 12.8 environment, the Windows dependency specification pins the PyTorch wheel with its SHA-256 and constrains its supporting packages:

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-win-cu128.txt
```

For CPU tests, create a fresh venv, activate it, then run `python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu` and `python -m pip install -r requirements.txt`. For other GPU platforms, select the matching PyTorch 2.11.0 wheel from [official instructions](https://pytorch.org/get-started/previous-versions/) before installing `requirements.txt`.

The development machine temporarily uses `.venv-dev` from `python -m venv --system-site-packages .venv-dev`. It inherits the existing PyTorch 2.11.0+cu128 and Transformers 5.8.0 and installs missing data and test dependencies locally. Set `$py = ".\.venv-dev\Scripts\python.exe"` for that environment. System packages make it machine-specific.

## Verify Phase 1 without training

```powershell
& $py -m pytest -q
& $py tools/publish_phase1.py --verify-only
& $py paper/build_metrics.py --check
```

With Matplotlib 3.10.9, run `python tools/publish_phase1.py --output reproduced-figures` to recreate the published figures directly from the archived traces. See the [architecture](docs/ARCHITECTURE.md), [historical experiment protocol](docs/EXPERIMENT_PROTOCOL.md), and [progress notes](docs/PROGRESS.md).

## Historical training and Phase 2

The [frozen Phase 1 run](experiments/phase1.json) ran NTP and MTP sequentially on the same local RTX 3050. The repository retains the training, recovery, and standalone Head 1 evaluation CLIs for review. The final weights, prepared splits, and full raw logs remain local. The held-out test split remains reserved.

All future training for this project will run on Kaggle. GA-MTP is a proposal at this stage. See the [comparison, ablations, and Kaggle prerequisites](docs/PHASE2_PROTOCOL.md).

"""Run the bounded Phase 2 feasibility sweep on one Kaggle GPU."""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from time import perf_counter

import torch

from .data import PackedSplit, prepare
from .model import ADAPTIVE_VARIANTS, VARIANTS, Predictor
from .recovery import atomic_json, backbone_digest, provenance
from .train import epoch_batches, training_scaler, update_step


BATCH_SIZES = (4, 8, 16, 32)
PRECISIONS = ("fp32", "fp16", "bf16")
WARMUP_UPDATES = 3
MEASURED_UPDATES = 8
SEEDS = (417, 418, 419)
FP16_INITIAL_SCALE = 128
# Hash the frozen train arrays as little-endian int32, independent of ZIP compression.
TRAIN_ARRAY_SHA256 = "fe454b4177b31c85ee2cfe16bacb9393701b42fc1274e9a2ce50883871a84671"
FROZEN_CONFIG = Path(__file__).resolve().parents[1] / "results/phase1/config.json"


def projections(cases, adaptive=False):
    """Estimate full runs from a common passing measurement setting."""
    complete = {
        (row["precision"], row["micro_batch_size"], row["variant"]): row["epoch_seconds_estimate"]
        for row in cases if row["status"] == "ok"
    }
    variants = VARIANTS if adaptive else VARIANTS[:2]
    pairs = [(precision, batch) for precision in PRECISIONS for batch in BATCH_SIZES
             if all((precision, batch, variant) in complete for variant in variants)]
    matched = min(pairs, key=lambda pair: sum(complete[(*pair, v)] for v in variants)) if pairs else None
    horizons = []
    for epochs in (10, 20, 30):
        def gpu_hours(variant):
            seconds = complete.get((*matched, variant)) if matched else None
            return epochs * len(SEEDS) * seconds / 3600 if seconds is not None else None

        by_variant = {variant: gpu_hours(variant) for variant in VARIANTS}
        base, standard = by_variant["ntp"], by_variant["mtp"]
        horizons.append({
            "epochs_per_run": epochs,
            "runs": len(SEEDS) * len(VARIANTS),
            "configuration_seed_epochs": epochs * len(SEEDS) * len(VARIANTS),
            "gpu_hours_estimate_by_configuration": by_variant,
            "baseline_subtotal_gpu_hours_estimate": base + standard if matched else None,
            "all_configurations_gpu_hours_estimate": sum(by_variant.values()) if matched and adaptive else None,
            "all_configurations_gpu_hours_estimate_at_standard_mtp_rate_for_adaptive_variants":
                base + 4 * standard if matched and not adaptive else None,
        })
    return {
        "kind": "estimate",
        "seeds": SEEDS,
        "baseline_setting": dict(zip(("precision", "micro_batch_size"), matched)) if matched else None,
        "baseline_selection": "Lowest summed epoch estimate at a matched passing setting",
        "scope": "Single-GPU training only. Excludes startup, validation, checkpoints and retries.",
        "adaptive_controller_overhead": "measured_short_run" if adaptive and matched else "unknown",
        "adaptive_proxy_assumption": None if adaptive else
            "Illustrative scenario with all adaptive variants at Standard MTP throughput",
        "horizons": horizons,
    }


def peak_memory(device):
    return {"peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}


def benchmark_case(reference, dataset, device, precision, batch_size, training, row, *, adaptive_sweep=False):
    """Record timing only for a complete window of verified optimizer updates."""
    torch.cuda.reset_peak_memory_stats(device)
    phase = "setup"
    try:
        model = deepcopy(reference).to(device).train()
        model.variant = row["variant"]
        shared_weight = model.lm.transformer.h[0].attn.c_attn.weight
        seed = training["seed"]
        torch.manual_seed(seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=training["lr"],
                                      weight_decay=training["weight_decay"], foreach=False)
        scaler = training_scaler(precision, fixed_scale=adaptive_sweep)
        batches = iter(epoch_batches(dataset, batch_size, seed, epoch=0, next_batch=0))
        row["fp16_loss_scale_start"] = scaler.get_scale() if scaler.is_enabled() else None
        steps = []
        for phase, count in (("warmup", WARMUP_UPDATES), ("measured", MEASURED_UPDATES)):
            torch.cuda.synchronize(device)
            start = perf_counter()
            tokens = 0
            for _ in range(count):
                _, (ids, mask) = next(batches)
                if not mask[:, 1:].any():
                    raise ValueError("Benchmark batch has no next-token targets")
                entry = update_step(model, optimizer, scaler, ids, mask, device, precision, training["lambda_aux"])
                state = optimizer.state.get(shared_weight)
                if (not all(math.isfinite(value) for value in entry.values() if isinstance(value, (int, float)))
                        or entry["sampled_weight_max_change"] <= 0
                        or state is None or state["step"].item() != len(steps) + 1
                        or (scaler.is_enabled() and scaler.get_scale() < row["fp16_loss_scale_start"])):
                    raise FloatingPointError("Nonfinite diagnostics, unchanged weights or skipped optimizer step")
                steps.append(entry)
                row[f"{phase}_verified_updates"] += 1
                tokens += int(mask.sum())
            torch.cuda.synchronize(device)
            if phase == "measured":
                seconds = perf_counter() - start
                row.update(measured_seconds=seconds, measured_nonpadding_tokens=tokens,
                           nonpadding_tokens_per_second=tokens / seconds,
                           epoch_seconds_estimate=int(dataset.lengths.sum()) * seconds / tokens)

        row.update(status="ok", numerical_stability="passed_short_run",
                   fp16_loss_scale_end=scaler.get_scale() if scaler.is_enabled() else None,
                   loss_range=[min(step["loss"] for step in steps), max(step["loss"] for step in steps)],
                   max_unscaled_gradient_norm_before_clip=max(step["grad_norm_before_clip"] for step in steps),
                   min_sampled_weight_change=min(step["sampled_weight_max_change"] for step in steps))
        if model.variant in ADAPTIVE_VARIANTS:
            measured = steps[WARMUP_UPDATES:]
            reasons = Counter(step["zero_weight_reason"] for step in measured if step["zero_weight_reason"])
            ranges = {}
            for name in ("gradient_cosine", "hidden_primary_grad_norm", "hidden_aux_grad_norm", "dynamic_lambda"):
                values = [step[name] for step in measured if step[name] is not None]
                ranges[name] = [min(values), max(values)] if values else None
            row["controller"] = {"measured_ranges": ranges, "zero_weight_reasons": dict(reasons),
                                 "undefined_cosines": sum(step["gradient_cosine"] is None for step in measured)}
    except torch.cuda.OutOfMemoryError as error:
        row.update(status="out_of_memory", failure_phase=phase, detail=str(error))
    except (FloatingPointError, RuntimeError) as error:
        # The shared training step rejects nonfinite objectives and unscaled gradients before AdamW.
        message = str(error)
        if (isinstance(error, FloatingPointError) or message.startswith("Nonfinite training objective")
                or ("total norm" in message and "non-finite" in message)):
            row.update(status="numerical_failure", numerical_stability="failed", failure_phase=phase, detail=message)
        else:
            raise
    finally:
        row.update(peak_memory(device))


def run(report, data_path, expected_commit, save, *, adaptive_sweep=False):
    if not Path("/kaggle/working").is_dir() or not os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        raise RuntimeError("Benchmark requires a Kaggle Notebook session. No training was started.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Kaggle session. Check the accelerator and driver.")

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    report["software"] = provenance(device)
    if report["software"]["source_commit"] != expected_commit or report["software"]["tracked_tree_dirty"]:
        raise ValueError("Expected a clean tracked checkout at the supplied full source commit")
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).splitlines()[0].strip()
    report["software"].update(nvidia_driver=driver, cudnn=torch.backends.cudnn.version(),
                              torch_build=torch.__version__)
    report["gpu"] = {
        "count_visible": torch.cuda.device_count(),
        "used_indices": [0],
        "devices": [
            {"index": index, "model": properties.name,
             "compute_capability": [properties.major, properties.minor], "total_bytes": properties.total_memory}
            for index in range(torch.cuda.device_count())
            for properties in [torch.cuda.get_device_properties(index)]
        ],
    }
    native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    report["gpu"]["native_bf16_on_used_device"] = native_bf16
    # Keep FP32 trials strict even on accelerators that implement TF32.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    save()

    frozen = json.loads(FROZEN_CONFIG.read_text(encoding="utf-8"))
    data = frozen["data"]
    if not (data_path / "stats.json").is_file():
        prepare(data_path, data["sequence_length"], data["model_revision"], data["dataset_revision"])
    prepared = json.loads((data_path / "stats.json").read_text(encoding="utf-8"))
    dataset = PackedSplit(data_path, "train")
    digest = hashlib.sha256(dataset.ids.astype("<i4", copy=False).tobytes())
    digest.update(dataset.lengths.astype("<i4", copy=False).tobytes())
    if (any(prepared.get(key) != value for key, value in data.items())
            or digest.hexdigest() != TRAIN_ARRAY_SHA256):
        raise ValueError("Prepared training arrays differ from the pinned Phase 1 packing")
    training = frozen["training"]
    report["configuration"].update(data=data, train_array_sha256=digest.hexdigest(),
                                   train_sequences=len(dataset), epoch_nonpadding_tokens=int(dataset.lengths.sum()),
                                   seed=training["seed"], lr=training["lr"], weight_decay=training["weight_decay"],
                                   lambda_aux=training["lambda_aux"], gradient_clip_norm=frozen["gradient_clip_norm"],
                                   tf32=False)

    def load_reference(variant):
        torch.manual_seed(training["seed"])
        reference = Predictor.from_pretrained(data["model"], data["model_revision"], variant)
        if backbone_digest(reference) != frozen["initial_backbone_sha256"]:
            raise ValueError("Loaded backbone differs from the frozen Phase 1 initialization")
        return reference

    def attempt(reference, variant, precision, batch_size, skip=None):
        row = {"variant": variant, "precision": precision, "micro_batch_size": batch_size}
        report["measurements"].append(row)
        if skip:
            row.update(status="skipped", detail=skip)
        else:
            row.update(status="running", numerical_stability="unverified",
                       warmup_verified_updates=0, measured_verified_updates=0)
            try:
                benchmark_case(reference, dataset, device, precision, batch_size, training, row,
                               adaptive_sweep=adaptive_sweep)
            except Exception as error:
                row.update(status="error", detail=str(error))
                raise
            finally:
                save()
            torch.cuda.empty_cache()
        print(f"{variant} {precision} batch={batch_size}: {row['status']}", flush=True)
        return row["status"]

    if adaptive_sweep:
        reference_ntp, reference_mtp = (load_reference(variant) for variant in VARIANTS[:2])
        for batch_size in reversed(BATCH_SIZES):
            for variant in VARIANTS:
                reference = reference_ntp if variant == "ntp" else reference_mtp
                if attempt(reference, variant, "fp16", batch_size) != "ok":
                    break
            else:
                return
        return

    for variant in VARIANTS[:2]:
        reference = load_reference(variant)
        for precision in PRECISIONS:
            skip = "native BF16 unavailable" if precision == "bf16" and not native_bf16 else None
            for batch_size in BATCH_SIZES:
                status = attempt(reference, variant, precision, batch_size, skip)
                if status not in {"ok", "skipped"}:
                    skip = f"smaller micro-batch {batch_size} ended with {status}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True, help="Full Git commit used by both accounts")
    parser.add_argument("--data", type=Path, default=Path("data/wikitext2-128"))
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/p2-001.json"))
    parser.add_argument("--adaptive", action="store_true", help="FP16 comparison of all five variants from batch 32 down")
    args = parser.parse_args()
    report = {
        "schema_version": 1,
        "task": "P2-002" if args.adaptive else "P2-001",
        "status": "running",
        "expected_source_commit": args.source_commit,
        "gpu": None,
        "software": None,
        "configuration": {
            "batch_sizes": tuple(reversed(BATCH_SIZES)) if args.adaptive else BATCH_SIZES,
            "precisions": ("fp16",) if args.adaptive else PRECISIONS, "warmup_updates": WARMUP_UPDATES,
            "measured_updates": MEASURED_UPDATES, "fp16_initial_scale": FP16_INITIAL_SCALE,
            "timing_scope": "CUDA-synchronized wall time including batch loading, transfers, and checked updates",
        },
        "measurements": [],
    }

    def save():
        report["projections"] = projections(report["measurements"], args.adaptive)
        atomic_json(args.output, report)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        run(report, args.data, args.source_commit, save, adaptive_sweep=args.adaptive)
        report["status"] = ("complete" if projections(report["measurements"], args.adaptive)["baseline_setting"]
                            else "no_matched_pass")
    except Exception as error:
        report.update(status="blocked", blocker=f"{type(error).__name__}: {error}")
        raise
    finally:
        save()


if __name__ == "__main__":
    main()

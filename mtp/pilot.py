"""Run only the preregistered P2-007A seed-501 pilot on Kaggle."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from .calibrated import TAU, calibrated_update
from .data import DATASET_CONFIG, DATASET_ID, DATASET_REVISION, MODEL_ID, MODEL_REVISION, PackedSplit
from .model import Predictor
from .recovery import atomic_json, backbone_digest, capture_rng, save_recovery, sha256_file
from .train import epoch_batches, evaluate, initial_state, training_scaler, update_step


ARMS = {"standard_mtp": "mtp", "ga_mtp_v1": "ga_mtp", "calibrated_ga_mtp_v2": "ga_mtp"}
V2 = "calibrated_ga_mtp_v2"
BACKBONE_SHA = "4cb0e54ca169ab9c96fb12d7604ddf10131eb899f7730ed04d8dfc4f69b765b9"
REGISTRATION_SHA = "faba8b796388dcef2aeccb7352227819f5bb72990997da822183e5fcff652a30"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def record(stream, event, **payload):
    print(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), "event": event, **payload},
                     allow_nan=False), file=stream, flush=True)


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


class IndexedSplit:
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return index, *self.data[index]


def adamw(model, config):
    options = config["optimizer"]
    require(options["schedule"] == "constant", "Only the registered constant learning rate is supported")
    return torch.optim.AdamW(model.parameters(), lr=options["learning_rate"], weight_decay=options["weight_decay"],
                             foreach=options["foreach"])


def training_config(path):
    require(sha256_file(path) == REGISTRATION_SHA, "Pilot preregistration digest differs")
    protocol = read_json(path)
    config = protocol["pilot"]
    require(tuple(config["arms_in_order"]) == tuple(ARMS) and config["seed"] == 501
            and config["reference_schedule_horizon_epochs"] == 30 and config["execution_epochs"] == 3
            and config["optimizer_updates_per_arm"] == 1785 and protocol["controller"]["tau"] == TAU,
            "Pilot arm, seed, horizon or calibration differs")
    return config, protocol["gates"]


def file_identity(data, manifest_path, manifest_sha, config):
    require(sha256_file(manifest_path) == manifest_sha, "Pilot input manifest digest differs")
    manifest = read_json(manifest_path)
    names = {"train.npz", "validation.npz", "stats.json", "config.json", "model.safetensors"}
    paths = [path for path in data.rglob("*") if path.is_file()]
    require(set(manifest["files"]) == names and len(paths) == len(names) + 1
            and {p.name for p in paths} == names | {"input_manifest.json"}
            and all(p.parent == data for p in paths) and manifest_path == data / "input_manifest.json",
            "Pilot evaluation storage differs from the exact train/validation input allowlist")
    for name, pins in manifest["files"].items():
        path = data / name
        require(path.stat().st_size == pins["bytes"] and sha256_file(path) == pins["sha256"],
                f"Pilot input size or digest differs: {name}")
    require(manifest["allowed_splits"] == ["train", "validation"]
            and {k: manifest["files"][f"{k}.npz"]["sha256"] for k in ("train", "validation")} == config["prepared_sha256"]
            and manifest["source_model_revision"] == MODEL_REVISION and manifest["source_dataset_revision"] == DATASET_REVISION,
            "Registered pilot input or provenance differs")
    stats = read_json(data / "stats.json")
    pins = {"model": MODEL_ID, "model_revision": MODEL_REVISION, "dataset": DATASET_ID, "dataset_config": DATASET_CONFIG,
            "dataset_revision": DATASET_REVISION, "sequence_length": config["sequence_length"], "packing_version": 1}
    require(set(stats["splits"]) == {"train", "validation"} and all(stats.get(k) == v for k, v in pins.items()),
            "Pilot split statistics differ from the registered packing")
    return stats


def rng_digest(device):
    rng = capture_rng(device)
    h = hashlib.sha256()
    for key, value in rng.items():
        h.update(value.numpy().tobytes() if isinstance(value, torch.Tensor) else json.dumps(value).encode())
    return h.hexdigest()


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def peaks(device):
    if device.type == "cuda":
        return {"peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device)}
    return {}


def validation_metrics(model, validation, *, device, config):
    start = time.perf_counter()
    batches = torch.utils.data.DataLoader(validation, batch_size=config["batch_size"],
                                          generator=torch.Generator().manual_seed(0))
    metrics = evaluate(model, batches, device, config["precision"])
    sync(device)
    require(metrics["valid_targets"] == config["validation_head1_targets"]
            and all(math.isfinite(metrics[k]) for k in ("cross_entropy", "perplexity", "top1_accuracy"))
            and 0 <= metrics["correct"] <= metrics["valid_targets"],
            "Validation metrics or Head 1 denominator do not match the pilot")
    return metrics, time.perf_counter() - start


def match_initial(path, arm, identity, validation):
    opening = {k: identity[k] for k in ("initial_backbone_sha256", "initial_aux_sha256", "initial_rng_sha256",
                                        "fresh_optimizer_state", "prepared_sha256", "input_manifest_sha256")}
    opening["initial_validation"] = validation
    if arm == next(iter(ARMS)):
        require(not path.exists(), "Existing pilot initialization receipt")
        atomic_json(path, opening)
    else:
        require(read_json(path) == opening, "Pilot arms do not share the registered starting state")


def continue_training(model, optimizer, scaler, device, train, validation, state, config, arm, deadline,
                      report, checkpoint):
    """Run complete epochs from the recorded cursor, retaining periodic and epoch recovery."""
    steps = len(state["history"])
    successful = steps

    def count_step(*_):
        nonlocal successful
        successful += 1

    hook = optimizer.register_step_post_hook(count_step)
    try:
        while state["epoch"] < config["execution_epochs"]:
            model.train()
            sync(device)
            tick = time.perf_counter()
            order = state.get("order_chain", "00" * 32)
            for batch, (indices, ids, mask) in epoch_batches(IndexedSplit(train), config["batch_size"],
                                                           config["seed"], state["epoch"], state["next_batch"]):
                require(time.monotonic() < deadline, "Pilot update scheduling reached the aggregate closure boundary")
                primary = int((mask[:, :-1] & mask[:, 1:]).sum())
                auxiliary = int(mask.unfold(1, 3, 1).all(dim=-1).sum()) if mask.size(1) >= 3 else 0
                if primary == 0:
                    report("skipped_batch", reason="no_primary_targets", epoch=state["epoch"] + 1, batch=batch)
                    raise RuntimeError("Registered pilot expected 595 eligible optimizer updates per epoch")
                rates = [group["lr"] for group in optimizer.param_groups]
                scale = scaler.get_scale() if scaler.is_enabled() else None
                require(all(lr == config["optimizer"]["learning_rate"] for lr in rates)
                        and scale == (config["initial_and_expected_loss_scale"] if scaler.is_enabled() else None),
                        "Training prefix learning rate or FP16 loss scale differs")
                args = (model, optimizer, scaler, ids, mask, device, config["precision"])
                values = calibrated_update(*args, auxiliary > 0) if arm == V2 else update_step(*args, 0.5)
                require(successful == steps + 1 and (scale is None or scaler.get_scale() == scale),
                        "Skipped optimizer step or changed FP16 loss scale")
                require(all(v is None or isinstance(v, str) or math.isfinite(v) for v in values.values()),
                        "Nonfinite update diagnostic")
                steps = successful
                order = digest_bytes(bytes.fromhex(order) + indices.numpy().astype("<i8", copy=False).tobytes()
                                     + mask.numpy().tobytes())
                state.update(next_batch=batch + 1, order_chain=order, tokens_processed=state["tokens_processed"] + int(mask.sum()))
                values.update(epoch=state["epoch"] + 1, batch=batch, update=steps, optimizer_step_verified=True,
                              head1_targets=primary, head2_targets=auxiliary,
                              tokens_processed=state["tokens_processed"], batch_mask_order_sha256=order,
                              group_learning_rates=rates, fp16_loss_scale=scale)
                state["history"].append(values)
                logging_start = time.perf_counter()
                report("update", **values)
                state["logging_seconds"] += time.perf_counter() - logging_start
                state["training_seconds"] += time.perf_counter() - tick
                if steps % config["checkpoint_every_updates"] == 0:
                    checkpoint()
                tick = time.perf_counter()

            next_epoch = state["epoch"] + 1
            require(steps == next_epoch * config["updates_per_epoch"]
                    and state["tokens_processed"] == next_epoch * config["nonpadding_input_tokens_per_epoch"],
                    "Completed epoch differs from the registered successful-update or token budget")
            sync(device)
            state["training_seconds"] += time.perf_counter() - tick
            optimizer.zero_grad(set_to_none=True)
            metrics, seconds = validation_metrics(model, validation, device=device, config=config)
            info = {"epoch": next_epoch, "optimizer_updates": steps, "nonpadding_tokens": state["tokens_processed"],
                    "validation": metrics, "validation_seconds": seconds, "training_seconds": state["training_seconds"],
                    "order_chain_sha256": order, **peaks(device)}
            state.update(epoch=next_epoch, next_batch=0)
            state["epoch_history"].append(info)
            checkpoint()
            report("epoch_validated", **info)
    finally:
        hook.remove()


def run_arm(arm, data, out, config, stats, provenance, manifest_sha, deadline):
    require(out.is_dir() and not any(out.iterdir()), "Pilot output directory must be empty")
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    arm_started = time.perf_counter()
    with (out / "events.jsonl").open("x", encoding="utf-8") as stream:
        def report(event, **details):
            record(stream, event, **details)

        try:
            device = torch.device("cuda:0")
            torch.cuda.init()
            require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name(device) == config["hardware"],
                    "Pilot arm must see the registered single T4")
            torch.cuda.reset_peak_memory_stats(device)
            for seed in (random.seed, np.random.seed, torch.manual_seed):
                seed(config["seed"])
            train, validation = (PackedSplit(data, split) for split in ("train", "validation"))
            require(train.ids.shape[1] == validation.ids.shape[1] == config["sequence_length"],
                    "Pilot sequences do not have the registered length")
            model = Predictor.from_pretrained(str(data), MODEL_REVISION, ARMS[arm])
            backbone = backbone_digest(model)
            require(backbone == BACKBONE_SHA, "Pretrained pilot backbone differs")
            aux_sha = digest_bytes(model.aux.weight.detach().contiguous().numpy().tobytes())
            model.to(device)
            torch.manual_seed(config["seed"])
            optimizer = adamw(model, config)
            scaler = training_scaler(config["precision"], fixed_scale=True)
            identity = {
                "data": stats, "prepared_sha256": config["prepared_sha256"], "input_manifest_sha256": manifest_sha,
                "config": {**config, "variant": ARMS[arm], "pilot_arm": arm, "tau": TAU if arm == V2 else None},
                "provenance": provenance, "initial_backbone_sha256": backbone, "initial_aux_sha256": aux_sha,
                "initial_rng_sha256": rng_digest(device), "fresh_optimizer_state": not optimizer.state,
                "checkpoint_role": "exploratory_pilot",
            }
            sync(device)
            initialization_seconds = time.perf_counter() - arm_started
            report("initial_checkpoint_identity", **identity)
            state = initial_state()
            state["epoch_history"] = []
            metrics, validation_seconds = validation_metrics(model, validation, device=device, config=config)
            state.update(initial_validation=metrics, initial_validation_seconds=validation_seconds)
            match_initial(out.parent / "matched_initial.json", arm, identity, metrics)
            report("initial_validation", validation=metrics, validation_seconds=validation_seconds)
            check_seconds = 0.0

            def checkpoint():
                nonlocal check_seconds
                start = time.perf_counter()
                p = save_recovery(out / "recovery", model, optimizer, scaler, state, identity, device,
                                  config["recovery_states_to_keep"])
                took = time.perf_counter() - start
                check_seconds += took
                report("checkpoint", path=p.name, epoch=state["epoch"], update=len(state["history"]), seconds=took)

            checkpoint()
            continue_training(model, optimizer, scaler, device, train, validation, state, config, arm, deadline,
                              report, checkpoint)
            final = state["epoch_history"][-1]["validation"]
            result = {
                **identity, "status": "complete", "initial_validation": metrics,
                "initial_validation_seconds": validation_seconds, "initialization_seconds": initialization_seconds,
                "epochs": state["epoch_history"], "optimizer_updates": len(state["history"]),
                "tokens_processed": state["tokens_processed"], "validation": final,
                "training_seconds": state["training_seconds"], "logging_seconds_within_training": state["logging_seconds"],
                "recovery_checkpoint_seconds": check_seconds, "trainable_parameters": sum(p.numel() for p in model.parameters()),
                "additional_parameters": model.aux.weight.numel(), **peaks(device),
            }
            start = time.perf_counter()
            model.save_checkpoint(out / "checkpoint.pt", {
                **identity, "optimizer_updates": result["optimizer_updates"],
                "tokens_processed": result["tokens_processed"], "validation": final,
            })
            result.update(final_checkpoint_seconds=time.perf_counter() - start,
                          elapsed_seconds=time.perf_counter() - arm_started,
                          terminal_sha256=sha256_file(out / "checkpoint.pt"))
            atomic_json(out / "metrics.json", result)
            report("completed", optimizer_updates=result["optimizer_updates"], terminal_sha256=result["terminal_sha256"])
        except Exception as exc:
            report("failure", type=type(exc).__name__, message=str(exc))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--runtime-receipt", type=Path, required=True)
    parser.add_argument("--input-manifest-sha", required=True)
    parser.add_argument("--stop-monotonic", type=float, required=True)
    args = parser.parse_args()
    require(bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")), "Pilot execution is restricted to Kaggle")
    config, _ = training_config(args.registration)
    stats = file_identity(args.data, args.data / "input_manifest.json", args.input_manifest_sha, config)
    args.output.mkdir(exist_ok=False)
    run_arm(args.arm, args.data, args.output, config, stats, read_json(args.runtime_receipt),
            args.input_manifest_sha, args.stop_monotonic)


if __name__ == "__main__":
    main()

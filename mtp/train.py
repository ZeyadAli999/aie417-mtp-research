"""Train a fixed update budget and evaluate Head 1 on validation."""
import argparse
from contextlib import nullcontext
from datetime import UTC, datetime
from itertools import islice
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import PackedSplit
from .model import Predictor, head_statistics, objective
from .recovery import atomic_json, backbone_digest, provenance, restore_recovery, save_recovery, sha256_file


@torch.inference_mode()
def evaluate(model, batches, device, precision):
    model.eval()
    loss_sum, correct, tokens = 0.0, 0, 0
    for ids, mask in batches:
        ids, mask = ids.to(device), mask.to(device)
        with autocast(device, precision):
            primary, _ = model(ids, mask, include_aux=False)
        loss, count, hits = head_statistics(primary, ids, mask, 1)
        loss_sum += loss.item()
        correct += hits.item()
        tokens += count.item()
    if tokens == 0:
        raise ValueError("Evaluation has no valid next-token targets")
    ce = loss_sum / tokens
    return {"cross_entropy": ce, "perplexity": math.exp(ce), "top1_accuracy": correct / tokens,
            "valid_targets": tokens, "correct": correct}


def autocast(device, precision):
    if precision == "fp32":
        return nullcontext()
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    return torch.autocast(device.type, dtype=dtype)


def select_device(name, precision):
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device.type == "cpu" and precision != "fp32":
        raise ValueError("Use fp32 on CPU")
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is unavailable")
    return device


def epoch_batches(dataset, batch_size, seed, epoch, next_batch):
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed + epoch)).tolist()
    # The DataLoader iterator normally consumes the global RNG for its base seed.
    # Use a private generator so reconstructing the iterator preserves dropout.
    loader = DataLoader(dataset, batch_size=batch_size, sampler=order[next_batch * batch_size:],
                        generator=torch.Generator().manual_seed(0))
    yield from enumerate(loader, start=next_batch)


def initial_state(initial_validation=None, validation_seconds=0.0):
    return {"epoch": 0, "next_batch": 0, "tokens_processed": 0, "history": [],
            "training_seconds": 0.0, "logging_seconds": 0.0, "peak_allocated": 0, "peak_reserved": 0,
            "started_at": time.time(), "initial_validation": initial_validation,
            "initial_validation_seconds": validation_seconds}


def update_step(model, optimizer, scaler, ids, mask, device, precision, lambda_aux):
    ids, mask = ids.to(device), mask.to(device)
    optimizer.zero_grad(set_to_none=True)
    with autocast(device, precision):
        primary, auxiliary = model(ids, mask)
    loss, primary_loss, aux_loss = objective(primary, auxiliary, ids, mask, lambda_aux)
    if not torch.isfinite(loss).item():
        raise RuntimeError("Nonfinite training objective before optimizer step")
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    # Fail above the optimizer boundary on overflow. No skipped step is counted.
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    shared_weight = model.lm.transformer.h[0].attn.c_attn.weight
    shared_grad = shared_weight.grad.norm().item()
    aux_grad = model.aux.weight.grad.norm().item() if model.aux is not None else None
    sample = shared_weight.detach().flatten()[:32]
    before = sample.clone()
    scaler.step(optimizer)
    scaler.update()
    return {"loss": loss.item(), "head1_loss": primary_loss.item(),
            "head2_loss": aux_loss.item() if aux_loss is not None else None,
            "grad_norm_before_clip": grad_norm.item(), "shared_attention_grad_norm": shared_grad,
            "aux_projection_grad_norm": aux_grad,
            "sampled_weight_max_change": (sample - before).abs().max().item()}


def train_updates(model, optimizer, scaler, dataset, state, config, device, stop_at, report, checkpoint):
    model.train()
    while len(state["history"]) < stop_at:
        tick = time.perf_counter()
        for index, (ids, mask) in epoch_batches(
            dataset, config["batch_size"], config["seed"], state["epoch"], state["next_batch"]
        ):
            state["next_batch"] = index + 1
            if not (mask[:, :-1] & mask[:, 1:]).any():
                state["training_seconds"] += time.perf_counter() - tick
                tick = time.perf_counter()
                continue
            entry = update_step(model, optimizer, scaler, ids, mask, device, config["precision"], config["lambda_aux"])
            state["tokens_processed"] += int(mask.sum())
            update = len(state["history"]) + 1
            entry.update(update=update, tokens_processed=state["tokens_processed"])
            state["history"].append(entry)
            log_started = time.perf_counter()
            report("update", **entry)
            state["logging_seconds"] += time.perf_counter() - log_started
            if device.type == "cuda":
                state["peak_allocated"] = max(state["peak_allocated"], torch.cuda.max_memory_allocated(device))
                state["peak_reserved"] = max(state["peak_reserved"], torch.cuda.max_memory_reserved(device))
            state["training_seconds"] += time.perf_counter() - tick
            if update % config["checkpoint_every"] == 0 or update == stop_at:
                checkpoint()
            if update == stop_at:
                return
            tick = time.perf_counter()
        state["epoch"] += 1
        state["next_batch"] = 0


def run(args, config, report, previous_events):
    device = select_device(args.device, args.precision)
    for seed_rng in (random.seed, np.random.seed, torch.manual_seed):
        seed_rng(args.seed)
    data_metadata = json.loads((args.data / "stats.json").read_text(encoding="utf-8"))
    train = PackedSplit(args.data, "train")
    validation = PackedSplit(args.data, "validation")
    if not (train.lengths > 1).any():
        raise ValueError("Training split has no valid next-token targets")

    model = Predictor.from_pretrained(data_metadata["model"], data_metadata["model_revision"], args.variant)
    initial_digest = backbone_digest(model)
    model.to(device)
    torch.manual_seed(args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, foreach=False)
    scaler = torch.amp.GradScaler("cuda", enabled=args.precision == "fp16", init_scale=128)
    prepared = {name: sha256_file(args.data / f"{name}.npz") for name in ("train", "validation")}
    identity = {"config": config, "data": data_metadata, "prepared_sha256": prepared,
                "provenance": provenance(device), "initial_backbone_sha256": initial_digest,
                "frozen_experiment": args.frozen_experiment}
    if args.frozen_experiment:
        from .experiment import validate_frozen
        validate_frozen(args.frozen_experiment, identity)

    def validation_pass():
        batches = DataLoader(validation, batch_size=args.batch_size, generator=torch.Generator().manual_seed(0))
        if args.eval_batches is not None:
            batches = islice(batches, args.eval_batches)
        result = evaluate(model, batches, device, args.precision)
        if args.eval_batches is None and result["valid_targets"] != data_metadata["splits"]["validation"]["head1_targets"]:
            raise ValueError("Full validation target count disagrees with prepared statistics")
        return result

    if args.resume:
        state = restore_recovery(args.resume, model, optimizer, scaler, identity, device)
        prior_updates = [event["update"] for event in previous_events if event["event"] == "update"]
        discarded = max(0, max(prior_updates, default=0) - len(state["history"]))
        report("resumed", update=len(state["history"]), previously_logged_updates_to_replay=discarded,
               checkpoint=args.resume.name, epoch=state["epoch"], next_batch=state["next_batch"])
    else:
        state = initial_state()
        report("initial_checkpoint_identity", initial_backbone_sha256=initial_digest,
               source_commit=identity["provenance"]["source_commit"])
        if args.initial_validation:
            start = time.perf_counter()
            state["initial_validation"] = validation_pass()
            state["initial_validation_seconds"] = time.perf_counter() - start
            report("initial_validation", **state["initial_validation"])

    checkpoint_seconds = sum(event["seconds"] for event in previous_events if event["event"] == "checkpoint")

    def checkpoint():
        nonlocal checkpoint_seconds
        start = time.perf_counter()
        path = save_recovery(args.output / "recovery", model, optimizer, scaler, state, identity, device, args.keep)
        seconds = time.perf_counter() - start
        checkpoint_seconds += seconds
        report("checkpoint", update=len(state["history"]), checkpoint=path.name, seconds=seconds)

    if not args.resume:
        checkpoint()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    stop_at = args.stop_after if args.stop_after is not None else args.updates
    if len(state["history"]) > stop_at or (args.stop_after is not None and len(state["history"]) == stop_at):
        raise ValueError("Stop point must be later than the recovered update")
    train_updates(model, optimizer, scaler, train, state, config, device, stop_at, report, checkpoint)
    if stop_at < args.updates:
        report("paused", update=stop_at, tokens_processed=state["tokens_processed"])
        return

    optimizer.zero_grad(set_to_none=True)
    start = time.perf_counter()
    validation_metrics = validation_pass()
    validation_seconds = time.perf_counter() - start
    if args.frozen_experiment:
        budget = args.frozen_experiment["expected"]
        if (state["tokens_processed"] != budget["train_tokens"] or
                validation_metrics["valid_targets"] != budget["validation_targets"]):
            raise ValueError("Completed run does not match the frozen training or validation budget")
    metrics = {
        **identity,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "additional_parameters": model.aux.weight.numel() if model.aux is not None else 0,
        "optimizer_updates": len(state["history"]), "tokens_processed": state["tokens_processed"],
        "training_seconds": state["training_seconds"], "logging_seconds_within_training": state["logging_seconds"],
        "recovery_checkpoint_seconds": checkpoint_seconds,
        "peak_cuda_allocated_bytes": state["peak_allocated"] if device.type == "cuda" else None,
        "peak_cuda_reserved_bytes": state["peak_reserved"] if device.type == "cuda" else None,
        "initial_validation": state["initial_validation"], "validation": validation_metrics,
        "initial_validation_seconds": state["initial_validation_seconds"], "final_validation_seconds": validation_seconds,
        "history": state["history"],
    }
    start = time.perf_counter()
    if not args.no_checkpoint:
        metadata = {key: metrics[key] for key in ("data", "prepared_sha256", "config", "optimizer_updates",
                                                  "tokens_processed", "validation", "provenance")}
        model.save_checkpoint(args.output / "checkpoint.pt", metadata)
    metrics["final_checkpoint_seconds"] = time.perf_counter() - start if not args.no_checkpoint else 0.0
    metrics["elapsed_wall_seconds"] = time.time() - state["started_at"]
    metrics["resume_segments"] = [{key: event[key] for key in (
        "utc", "update", "previously_logged_updates_to_replay", "checkpoint"
    )} for event in previous_events if event["event"] == "resumed"]
    if args.resume:
        # Include the current segment's entry as well.
        current = [event for event in read_events(args.output / "events.jsonl")
                   if event["event"] == "resumed"][-1]
        metrics["resume_segments"].append({key: current[key] for key in (
            "utc", "update", "previously_logged_updates_to_replay", "checkpoint"
        )})
    atomic_json(args.output / "metrics.json", metrics)
    report("completed", update=metrics["optimizer_updates"], tokens_processed=metrics["tokens_processed"],
           validation=validation_metrics)


def read_events(path):
    if not path.exists():
        return []
    rows = path.read_bytes().splitlines(keepends=True)
    # An abrupt shutdown can leave only the last record incomplete.
    return [json.loads(row) for row in rows if row.endswith(b"\n")]


def execute(args, config):
    from .experiment import run_lock

    args.output.mkdir(parents=True, exist_ok=True)
    with run_lock(args.output / "run.lock"):
        if args.resume is None and any(path.name != "run.lock" for path in args.output.iterdir()):
            raise FileExistsError("Use an empty output directory or explicitly resume")
        if args.resume and not args.resume.resolve().is_relative_to((args.output / "recovery").resolve()):
            raise ValueError("Resume from a recovery checkpoint inside this run directory")
        path = args.output / "events.jsonl"
        previous = read_events(path)
        if path.exists():
            with path.open("r+b") as handle:
                data = handle.read()
                if data and not data.endswith(b"\n"):
                    handle.truncate(data.rfind(b"\n") + 1)
        with path.open("a", encoding="utf-8", buffering=1) as journal:
            def report(event, **values):
                record = json.dumps({"event": event, "utc": datetime.now(UTC).isoformat(), **values}, allow_nan=False)
                print(record, file=journal, flush=True)
                if event != "update" or values["update"] % 100 == 0 or values["update"] == 1:
                    print(record, flush=True)

            report("segment_started", resume=bool(args.resume))
            try:
                run(args, config, report, previous)
            except (Exception, KeyboardInterrupt) as error:
                report("failed", error_type=type(error).__name__, message=str(error))
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["ntp", "mtp"], required=True)
    parser.add_argument("--data", type=Path, default=Path("data/wikitext2-128"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batches", type=int)
    parser.add_argument("--seed", type=int, default=417)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lambda-aux", type=float, default=0.5)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="bf16")
    parser.add_argument("--no-checkpoint", action="store_true", help="Omit only the final inference checkpoint")
    parser.add_argument("--initial-validation", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--keep", type=int, default=2)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after", type=int, help="Pause after this absolute update count")
    parser.add_argument("--experiment-config", type=Path)
    args = parser.parse_args()
    if min(args.updates, args.batch_size, args.checkpoint_every, args.keep, args.eval_batches or 1) < 1:
        parser.error("Update, batch, retention, and evaluation limits must be positive")
    if args.eval_batches == 0 or (args.stop_after is not None and not 0 < args.stop_after < args.updates):
        parser.error("Use a positive evaluation limit and a stop point strictly within the update budget")
    if args.lambda_aux < 0 or args.lr <= 0 or args.weight_decay < 0 or not all(
        math.isfinite(value) for value in (args.lambda_aux, args.lr, args.weight_decay)
    ):
        parser.error("Use finite hyperparameters and a positive learning rate")
    args.frozen_experiment = json.loads(args.experiment_config.read_text(encoding="utf-8")) if args.experiment_config else None
    operational = {"data", "output", "resume", "stop_after", "experiment_config", "frozen_experiment"}
    config = {key: value for key, value in vars(args).items() if key not in operational}
    execute(args, config)


if __name__ == "__main__":
    main()

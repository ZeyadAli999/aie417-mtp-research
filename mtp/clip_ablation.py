"""P2-011B training arm using P2-010 training semantics and a registered clip threshold."""
import argparse
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from .calibrated import calibrated_update
from .data import MODEL_REVISION, PackedSplit
from .model import Predictor
from .pilot import BACKBONE_SHA, IndexedSplit, V2, adamw, digest_bytes, peaks, read_json, record, require
from .pilot import rng_digest, sync, training_config, validation_metrics
from .recovery import atomic_json, backbone_digest, save_recovery, sha256_file
from .train import epoch_batches, initial_state, training_scaler, update_step


def learning_rate(initial, completed, total):
    # Start at the full LR and reach zero after the final planned optimizer update.
    return initial * (total - completed) / total


def run(source, data, out, run_id, runtime, deadline):
    plan = read_json(source / "registration.json")
    reference, _ = training_config(source / "pilot_preregistration.json")
    recipe = plan["training"]
    arm = plan["runs"][run_id]
    name, seed, threshold = (arm[key] for key in ("arm", "seed", "max_grad_norm"))
    variant = recipe["arms"][name]
    config = {
        **reference, "seed": seed, "execution_epochs": recipe["epochs"],
        "evaluation_epochs": list(range(recipe["epochs"] + 1)), "comparison_epoch": recipe["epochs"],
        "optimizer_updates_per_arm": recipe["updates_per_arm"], "recovery_states_to_keep": 1,
        "reference_schedule_horizon_epochs": recipe["epochs"], "batch_size": recipe["batch_size"],
        "sequence_length": recipe["sequence_length"], "precision": recipe["precision"],
        "optimizer": {**reference["optimizer"], "learning_rate": recipe["initial_lr"],
                      "schedule": "linear_to_zero_after_last_update", "gradient_clip_norm": threshold},
        "experiment": "P2-011B", "checkpoint_selection": "terminal_epoch_8",
    }
    out.mkdir(exist_ok=False)
    events = out / "events.jsonl"
    device = torch.device("cuda:0")
    started = time.monotonic()
    for seed_rng in (random.seed, np.random.seed, torch.manual_seed):
        seed_rng(seed)
    train, validation = (PackedSplit(data, split) for split in ("train", "validation"))
    require(train.ids.shape[1] == validation.ids.shape[1] == recipe["sequence_length"], "Sequence length mismatch")
    model = Predictor.from_pretrained(str(data), MODEL_REVISION, variant)
    backbone = backbone_digest(model)
    require(backbone == BACKBONE_SHA, "Starting backbone mismatch")
    aux = digest_bytes(model.aux.weight.detach().contiguous().numpy().tobytes()) if model.aux is not None else None
    model.to(device)
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats(device)
    # adamw validates the older schedule flag. The optimizer options are unchanged.
    optimizer = adamw(model, {**config, "optimizer": {**config["optimizer"], "schedule": "constant"}})
    scaler = training_scaler(recipe["precision"], fixed_scale=True)
    opening = {
        "initial_backbone_sha256": backbone, "initial_aux_sha256": aux,
        "initial_rng_sha256": rng_digest(device), "fresh_optimizer_state": not optimizer.state,
        "prepared_sha256": reference["prepared_sha256"], "input_manifest_sha256": plan["input_manifest_sha256"],
    }
    initial, validation_seconds = validation_metrics(model, validation, device=device, config=config)
    opening["initial_validation"] = initial
    if seed == 502:
        expected = plan["baseline_502"][name]["opening"]
        require(all(opening[key] == value for key, value in expected.items() if key != "initial_validation"),
                "Archived seed-502 starting-state fields differ")
        previous = expected["initial_validation"]
        require(initial["valid_targets"] == previous["valid_targets"] and initial["correct"] == previous["correct"]
                and math.isclose(initial["cross_entropy"], previous["cross_entropy"], abs_tol=1e-6),
                "Archived seed-502 opening Head 1 validation differs")
    else:
        require(aux is None, "Seed 503 is restricted to Base NTP")
        if threshold == 5.0:
            anchor = out.parent / "seed503-base-ntp-clip1" / "opening.json"
            require(read_json(anchor) == opening, "Seed-503 paired opening differs")
    identity = {
        **opening, "config": {**config, "variant": variant, "p2_011b_arm": name, "run_id": run_id}, "runtime": runtime,
        "checkpoint_role": "p2_011b_ablation", "registration_sha256": sha256_file(source / "registration.json"),
    }
    atomic_json(out / "opening.json", opening)
    state = initial_state(initial, validation_seconds)
    state["epoch_history"] = []
    state["order_chain"] = "00" * 32
    completed = 0
    best = {"epoch": 0, "updates": 0, "validation": initial}
    peak_accuracy = best

    def save_best(point):
        model.save_checkpoint(out / "best_validation.pt", {**identity, "selection": "minimum_validation_cross_entropy",
                                                           "selected": point})

    save_best(best)

    def on_step(*_):
        nonlocal completed
        completed += 1

    def save_checkpoint():
        return save_recovery(out / "recovery", model, optimizer, scaler, state, identity, device, config["recovery_states_to_keep"])

    with events.open("x", encoding="utf-8") as stream:
        hook = optimizer.register_step_post_hook(on_step)
        try:
            for epoch in range(recipe["epochs"]):
                model.train()
                tick = time.monotonic()
                start_update = len(state["history"])
                for batch, (indices, ids, mask) in epoch_batches(IndexedSplit(train), recipe["batch_size"], seed, epoch, 0):
                    require(time.monotonic() < deadline, "Arm reached its graceful deadline")
                    update = len(state["history"])
                    rate = learning_rate(recipe["initial_lr"], update, recipe["updates_per_arm"])
                    require(all(group["lr"] == rate for group in optimizer.param_groups), "Learning rate mismatch")
                    primary = int((mask[:, :-1] & mask[:, 1:]).sum())
                    auxiliary = int(mask.unfold(1, 3, 1).all(dim=-1).sum())
                    require(primary > 0 and scaler.get_scale() == 128, "Invalid targets or FP16 scale")
                    args = (model, optimizer, scaler, ids, mask, device, recipe["precision"])
                    if name == V2:
                        values = calibrated_update(*args, auxiliary > 0, max_grad_norm=threshold)
                    else:
                        values = update_step(*args, 0.5, max_grad_norm=threshold)
                    require(completed == update + 1 and scaler.get_scale() == 128, "Optimizer step skipped or FP16 overflow")
                    require(all(v is None or isinstance(v, str) or math.isfinite(v) for v in values.values()),
                            "Nonfinite controller or loss diagnostic")
                    if "dynamic_lambda" in values:
                        require(0 <= values["dynamic_lambda"] <= 0.5, "Auxiliary weight out of bounds")
                    if name == V2:
                        cosine, weight = values["gradient_cosine"], values["dynamic_lambda"]
                        require(not weight or (cosine is not None and cosine > 0 and
                                weight * values["hidden_aux_grad_norm"] <= values["hidden_primary_grad_norm"] * 1.000001 + 1e-12),
                                "V2 alignment or magnitude gate failed")
                    for group in optimizer.param_groups:
                        group["lr"] = learning_rate(recipe["initial_lr"], completed, recipe["updates_per_arm"])
                    order = digest_bytes(bytes.fromhex(state["order_chain"]) +
                                         indices.numpy().astype("<i8", copy=False).tobytes() + mask.numpy().tobytes())
                    state.update(next_batch=batch + 1, order_chain=order, tokens_processed=state["tokens_processed"] + int(mask.sum()))
                    norm = values["grad_norm_before_clip"]
                    row = {**values, "epoch": epoch + 1, "batch": batch, "update": completed, "learning_rate": rate,
                           "max_grad_norm": threshold, "global_clip_applied": norm > threshold,
                           "implied_clip_multiplier": min(1.0, threshold / (norm + 1e-6)),
                           "fp16_loss_scale": scaler.get_scale(), "head1_targets": primary, "head2_targets": auxiliary,
                           "nonpadding_tokens": state["tokens_processed"], "order_chain_sha256": order}
                    state["history"].append(row)
                    record(stream, "update", **row)
                sync(device)
                train_seconds = time.monotonic() - tick
                state["training_seconds"] += train_seconds
                pins = plan["epoch_order"][str(seed)][epoch]
                require((completed, state["tokens_processed"], state["order_chain"]) ==
                        (pins["updates"], pins["cumulative_tokens"], pins["order_chain_sha256"]), "Epoch batch order or counts differ")
                optimizer.zero_grad(set_to_none=True)
                validation_row, eval_seconds = validation_metrics(model, validation, device=device, config=config)
                updates = state["history"][start_update:]
                losses = {}
                for key, denominator in (("loss", "head1_targets"), ("head1_loss", "head1_targets"), ("head2_loss", "head2_targets")):
                    eligible = [row for row in updates if row[key] is not None and row[denominator]]
                    losses[key] = (sum(row[key] * row[denominator] for row in eligible) /
                                   sum(row[denominator] for row in eligible)) if eligible else None
                norm = np.array([row["grad_norm_before_clip"] for row in updates])
                deltas = np.array([row["sampled_weight_max_change"] for row in updates])
                adaptive = [row["dynamic_lambda"] for row in updates if "dynamic_lambda" in row]
                diagnostics = {
                    "clip_fraction": float(np.mean(norm > threshold)),
                    "preclip_norm_quantiles_min_p50_p95_max": np.quantile(norm, [0, .5, .95, 1]).tolist(),
                    "sampled_weight_delta_quantiles_min_p50_p95_max": np.quantile(deltas, [0, .5, .95, 1]).tolist(),
                    "mean_dynamic_lambda": float(np.mean(adaptive)) if adaptive else None,
                    "nonfinite_updates": 0,
                }
                info = {"epoch": epoch + 1, "validation": validation_row, "validation_seconds": eval_seconds,
                        "training_seconds": train_seconds, "training_mean_losses": losses, "updates": completed,
                        "order_chain_sha256": state["order_chain"], "fp16_loss_scale": scaler.get_scale(),
                        "optimizer_skips": 0, "end_learning_rate": optimizer.param_groups[0]["lr"], "diagnostics": diagnostics, **peaks(device)}
                state.update(epoch=epoch + 1, next_batch=0)
                state["epoch_history"].append(info)
                if validation_row["cross_entropy"] < best["validation"]["cross_entropy"]:
                    best = {"epoch": epoch + 1, "updates": completed, "validation": validation_row}
                    save_best(best)
                if validation_row["top1_accuracy"] > peak_accuracy["validation"]["top1_accuracy"]:
                    peak_accuracy = {"epoch": epoch + 1, "updates": completed, "validation": validation_row}
                checkpoint = save_checkpoint()
                info["checkpoint"] = {"path": f"recovery/{checkpoint.name}", "sha256": sha256_file(checkpoint)}
                record(stream, "epoch_validated", **info)
                atomic_json(out / "epochs.json", state["epoch_history"])
                print(f"{name} epoch {epoch + 1} complete", flush=True)
        except Exception as exc:
            record(stream, "failure", type=type(exc).__name__, message=str(exc))
            if state["next_batch"]:
                save_checkpoint()
            raise
        finally:
            hook.remove()
        terminal = state["epoch_history"][-1]
        require(completed == recipe["updates_per_arm"] and terminal["end_learning_rate"] == 0, "Terminal count or LR differs")
        model.save_checkpoint(out / "checkpoint.pt", {**identity, "terminal": terminal})
        receipt = {"status": "complete", "run_id": run_id, "arm": name, "seed": seed,
                   "max_grad_norm": threshold, "terminal": terminal, "best_validation": best,
                   "peak_accuracy": peak_accuracy, "best_validation_sha256": sha256_file(out / "best_validation.pt"),
                   "numerics": {"optimizer_skips": 0, "nonfinite_updates": 0},
                   "terminal_sha256": sha256_file(out / "checkpoint.pt"), "elapsed_seconds": time.monotonic() - started}
        atomic_json(out / "receipt.json", receipt)
        record(stream, "completed", **receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "data", "out", "runtime"):
        parser.add_argument(name, type=Path)
    parser.add_argument("run_id")
    parser.add_argument("deadline", type=float)
    args = parser.parse_args()
    require(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"), "Training requires a Kaggle batch job")
    run(args.source, args.data, args.out, args.run_id, read_json(args.runtime), args.deadline)

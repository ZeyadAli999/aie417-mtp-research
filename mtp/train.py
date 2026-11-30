"""Run a fixed update budget and evaluate Head 1 on the validation split."""
import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from .data import PackedSplit
from .model import Predictor, head_statistics, objective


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


def epoch_batches(dataset, batch_size, seed, epoch):
    generator = torch.Generator().manual_seed(seed + epoch)
    order = torch.randperm(len(dataset), generator=generator).tolist()
    for ids, mask in DataLoader(dataset, batch_size=batch_size, sampler=order):
        if ((mask[:, :-1]) & (mask[:, 1:])).any():
            yield ids, mask


def run(args, config):
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise FileExistsError(f"Use an empty run directory: {args.output}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device.type == "cpu" and args.precision != "fp32":
        raise ValueError("Use fp32 for CPU training")
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is unavailable")

    torch.manual_seed(args.seed)
    data_metadata = json.loads((args.data / "stats.json").read_text(encoding="utf-8"))
    train = PackedSplit(args.data, "train")
    validation = PackedSplit(args.data, "validation")
    model = Predictor.from_pretrained(data_metadata["model"], data_metadata["model_revision"], args.variant).to(device)
    # Match dropout randomness after the MTP-only initialization.
    torch.manual_seed(args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, foreach=False)
    scaler = torch.amp.GradScaler("cuda", enabled=args.precision == "fp16", init_scale=128)
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    aux_parameters = sum(p.numel() for p in model.aux.parameters()) if model.aux is not None else 0
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    model.train()
    start = time.perf_counter()
    history = []
    input_tokens = 0
    epoch = 0
    shared_weight = model.lm.transformer.h[0].attn.c_attn.weight
    while len(history) < args.updates:
        previous = len(history)
        for ids, mask in epoch_batches(train, args.batch_size, args.seed, epoch):
            input_tokens += int(mask.sum())
            ids, mask = ids.to(device), mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device, args.precision):
                primary, auxiliary = model(ids, mask)
            loss, primary_loss, aux_loss = objective(primary, auxiliary, ids, mask, args.lambda_aux)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            shared_grad = shared_weight.grad.norm().item()
            aux_grad = model.aux.weight.grad.norm().item() if model.aux is not None else None
            sample = shared_weight.detach().flatten()[:32]
            before = sample.clone()
            scaler.step(optimizer)
            scaler.update()
            entry = {"update": len(history) + 1, "tokens_processed": input_tokens, "loss": loss.item(),
                     "head1_loss": primary_loss.item(), "head2_loss": aux_loss.item() if aux_loss is not None else None,
                     "grad_norm_before_clip": grad_norm.item(), "shared_attention_grad_norm": shared_grad,
                     "aux_projection_grad_norm": aux_grad,
                     "sampled_weight_max_change": (sample - before).abs().max().item()}
            history.append(entry)
            print(json.dumps(entry), flush=True)
            del primary, auxiliary, loss, primary_loss, aux_loss
            if len(history) == args.updates:
                break
        if len(history) == previous:
            raise ValueError("Training split has no valid next-token targets")
        epoch += 1
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    optimizer.zero_grad(set_to_none=True)
    metrics = {
        "config": config,
        "data": {key: value for key, value in data_metadata.items() if key != "splits"},
        "hardware": {"device": device.type, "name": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
                     "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda},
        "initial_loss_scale": 128 if args.precision == "fp16" else None,
        "trainable_parameters": parameter_count, "additional_parameters": aux_parameters,
        "optimizer_updates": len(history), "tokens_processed": input_tokens, "training_seconds": elapsed,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved() if device.type == "cuda" else None,
        "history": history,
    }
    if args.eval_batches is not None:
        from itertools import islice
        batches = islice(DataLoader(validation, batch_size=args.batch_size), args.eval_batches)
    else:
        batches = DataLoader(validation, batch_size=args.batch_size)
    metrics["validation"] = evaluate(model, batches, device, args.precision)
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    if not args.no_checkpoint:
        metadata = {key: metrics[key] for key in ("data", "config", "optimizer_updates", "tokens_processed", "validation")}
        model.save_checkpoint(args.output / "checkpoint.pt", metadata)
    print(json.dumps({key: value for key, value in metrics.items() if key != "history"}), flush=True)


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
    parser.add_argument("--no-checkpoint", action="store_true")
    args = parser.parse_args()
    if min(args.updates, args.batch_size, args.eval_batches if args.eval_batches is not None else 1) < 1:
        parser.error("Update, batch, and evaluation limits must be positive")
    if args.lambda_aux < 0 or args.lr <= 0 or args.weight_decay < 0 or not all(
        math.isfinite(value) for value in (args.lambda_aux, args.lr, args.weight_decay)
    ):
        parser.error("Use finite hyperparameters and a positive learning rate")
    # Machine-specific input and output paths are kept out of run metadata.
    config = {key: value for key, value in vars(args).items() if key not in ("data", "output")}
    run(args, config)


if __name__ == "__main__":
    main()

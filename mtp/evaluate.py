"""Evaluate Head 1 from a weights-only inference checkpoint."""
import argparse
import json
from pathlib import Path

from torch.utils.data import DataLoader

from .data import SPLITS, PackedSplit
from .model import Predictor
from .recovery import atomic_json, sha256_file
from .train import evaluate, select_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/wikitext2-128"))
    parser.add_argument("--split", choices=SPLITS, default="validation",
                        help="Test is reserved for final evaluation and requires explicit selection")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="bf16")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    device = select_device(args.device, args.precision)
    model, metadata = Predictor.load_checkpoint(args.checkpoint)
    prepared = json.loads((args.data / "stats.json").read_text(encoding="utf-8"))
    for key in ("dataset", "dataset_revision", "dataset_config", "model", "model_revision",
                "sequence_length", "packing_version", "eos_id", "pad_id"):
        if prepared[key] != metadata["data"][key]:
            raise ValueError(f"Checkpoint/data mismatch: {key}")
    fingerprint = sha256_file(args.data / f"{args.split}.npz")
    expected = metadata.get("prepared_sha256", {}).get(args.split)
    if expected is not None and expected != fingerprint:
        raise ValueError("Prepared split differs from the checkpoint")
    result = evaluate(model.to(device), DataLoader(PackedSplit(args.data, args.split), batch_size=args.batch_size),
                      device, args.precision)
    if result["valid_targets"] != prepared["splits"][args.split]["head1_targets"]:
        raise ValueError("Full split target count differs from the prepared statistics")
    result.update(variant=model.variant, split=args.split, prepared_sha256=fingerprint, precision=args.precision)
    if args.output:
        atomic_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

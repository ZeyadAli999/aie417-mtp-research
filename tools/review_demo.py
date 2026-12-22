"""Run both decoding modes on locally retained, SHA-256 verified project weights."""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("ntp", "mtp", "ga_mtp")


class Demo:
    def __init__(self, checkpoint_dir, tokenizer_dir=None, threads=4):
        self.checkpoint_dir = checkpoint_dir
        self.tokenizer_dir = tokenizer_dir
        self.threads = threads
        self.loaded = None
        archive = ROOT / "results/review/held-out/held_out_report.json"
        self.catalog = {
            row["variant"]: row for row in json.loads(archive.read_text(encoding="utf-8"))["rows"]
            if row["seed"] == 417 and row["variant"] in MODELS
        }

    def run(self, variant, text, new_tokens):
        if variant not in MODELS or not isinstance(text, str) or not text.strip() or len(text) > 4000:
            raise ValueError("Select a model and enter a prompt with 1 to 4,000 characters.")
        if type(new_tokens) is not int or not 1 <= new_tokens <= 64:
            raise ValueError("Request 1 to 64 generated tokens.")
        entry = self.catalog[variant]
        if self.loaded is None or self.loaded[0] != variant:
            checkpoint = self.checkpoint_dir / f"417-{variant}.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Missing verified checkpoint {checkpoint.name}.")
            with checkpoint.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != entry["sha256"] or checkpoint.stat().st_size != entry["bytes"]:
                raise ValueError("Checkpoint integrity check failed.")
            self.loaded = (variant, *self.load(checkpoint))
        _, model, tokenizer = self.loaded
        import torch
        from mtp.inference import greedy_tokens

        input_ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids
        if input_ids.shape[1] + new_tokens > model.config.max_position_embeddings:
            raise ValueError("Prompt and generation exceed 1,024 tokens.")
        # Warm both paths before measuring Python wall-clock generation time.
        for use_cache in (False, True):
            greedy_tokens(model, input_ids, 1, use_cache=use_cache)
        results = {}
        for mode, use_cache in (("uncached", False), ("cached", True)):
            start = perf_counter()
            ids = greedy_tokens(model, input_ids, new_tokens, use_cache=use_cache)[0].tolist()
            ms = (perf_counter() - start) * 1000
            results[mode] = {"token_ids": ids, "text": tokenizer.decode(ids),
                             "milliseconds": ms, "tokens_per_second": new_tokens * 1000 / ms}
        return {"mode": "live CPU inference", "runtime": platform.platform(),
                "torch": torch.__version__, "threads": self.threads,
                "backend": model.config._attn_implementation, "precision": "FP32",
                "variant": variant, "official_run_id": entry["official_run_id"],
                "checkpoint_sha256": entry["sha256"], "prompt": text,
                "prompt_tokens": input_ids.shape[1], "generated_tokens": new_tokens,
                "exact": results["cached"]["token_ids"] == results["uncached"]["token_ids"],
                **results}

    def load(self, checkpoint):
        import torch
        from transformers import AutoTokenizer

        from mtp.data import MODEL_ID, MODEL_REVISION
        from mtp.model import Predictor

        torch.set_num_threads(self.threads)
        reference = self.tokenizer_dir or MODEL_ID
        options = {} if self.tokenizer_dir else {"revision": MODEL_REVISION}
        tokenizer = AutoTokenizer.from_pretrained(reference, local_files_only=True, **options)
        predictor, _ = Predictor.load_checkpoint(checkpoint)
        model = predictor.lm.float().eval()
        model.set_attn_implementation("sdpa")
        return model, tokenizer


def add_options(parser):
    local_archive = Path(os.environ.get("LOCALAPPDATA", ".")) / "AIE417-Kaggle/p2-006b-inputs"
    parser.add_argument("--checkpoints", type=Path, default=local_archive)
    parser.add_argument("--tokenizer", type=Path, help="Local pinned tokenizer directory")
    parser.add_argument("--threads", type=int, choices=range(1, 17), default=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--variant", choices=(*MODELS, "all"), default="all")
    parser.add_argument("--prompt", default="The results of the experiment showed that")
    parser.add_argument("--tokens", type=int, default=16)
    args = parser.parse_args()
    variants = MODELS if args.variant == "all" else (args.variant,)
    demo = Demo(args.checkpoints, args.tokenizer, args.threads)
    records = [demo.run(variant, args.prompt, args.tokens) for variant in variants]
    print(json.dumps(records, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()

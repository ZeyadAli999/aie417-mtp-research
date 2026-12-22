"""Generate with DistilGPT2's next-token head, optionally reusing the KV cache."""
import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

from .data import MODEL_ID, MODEL_REVISION
from .model import Predictor


@torch.inference_mode()
def greedy_tokens(model, prompt_ids, new_tokens, *, use_cache, mark=None):
    """Generate a fixed number of tokens for one unpadded prompt."""
    if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1 or prompt_ids.shape[1] == 0:
        raise ValueError("Expected one nonempty, unpadded prompt")
    prompt_length = prompt_ids.shape[1]
    if new_tokens < 1 or prompt_length + new_tokens > model.config.max_position_embeddings:
        raise ValueError("Prompt and requested generation must fit the model context")
    if model.training:
        raise ValueError("Switch the model to evaluation mode before generation")

    if mark is not None:
        mark("start")
    tokens = prompt_ids.new_empty((1, prompt_length + new_tokens))
    tokens[:, :prompt_length] = prompt_ids
    cache = None
    for end in range(prompt_length, tokens.shape[1]):
        inputs = tokens[:, :end] if cache is None else tokens[:, end - 1:end]
        if mark is not None and end == prompt_length:
            mark("prefill_start")
        output = model(input_ids=inputs, past_key_values=cache, use_cache=use_cache, logits_to_keep=1)
        if mark is not None and end == prompt_length:
            mark("prefill")
        cache = output.past_key_values
        tokens[:, end:end + 1] = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        if mark is not None and end == prompt_length:
            mark("first")
    if mark is not None:
        mark("end")
    return tokens[:, prompt_length:]


def load_inference_model(device, checkpoint=None, *, precision=None):
    if checkpoint is None:
        predictor = Predictor.from_pretrained(MODEL_ID, MODEL_REVISION, "ntp")
    else:
        predictor, _ = Predictor.load_checkpoint(checkpoint)
    dtype = {"fp16": torch.float16, "fp32": torch.float32}[precision] if precision else (
        torch.float16 if device.type == "cuda" else torch.float32
    )
    model = predictor.lm.to(device=device, dtype=dtype).eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--cache", choices=("on", "off", "both"), default="both")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--precision", choices=("fp16", "fp32"), help="Weight and forward precision for both modes")
    parser.add_argument("--checkpoint", type=Path, help="Optional Phase 2 terminal inference checkpoint")
    args = parser.parse_args()
    device = torch.device(args.device)
    model, tokenizer = load_inference_model(device, args.checkpoint, precision=args.precision)
    prompt = tokenizer(args.prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    modes = ("off", "on") if args.cache == "both" else (args.cache,)
    results = {}
    for mode in modes:
        result = greedy_tokens(model, prompt, args.new_tokens, use_cache=mode == "on")[0].tolist()
        results[mode] = result
        continuation = tokenizer.decode(result, skip_special_tokens=True)
        print(f"Cache {mode}: {args.prompt}{continuation}")
    if len(results) == 2:
        print(f"Identical generated token IDs: {results['off'] == results['on']}")


if __name__ == "__main__":
    main()

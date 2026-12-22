"""Measure matched cached and uncached greedy generation on a Kaggle GPU."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter

import torch

from .data import MODEL_ID, MODEL_REVISION
from .inference import greedy_tokens, load_inference_model
from .recovery import atomic_json, provenance


PROMPTS = {
    "fact": "The tallest mountain in Africa is",
    "news": "City officials announced a new plan to improve public transportation. The plan includes",
    "technical": (
        "A language model generates text one token at a time. At each step it uses the previous tokens "
        "as context. In a Transformer, attention combines information from different positions in the "
        "sequence. This process can reuse intermediate results, which is especially useful when"
    ),
}
LENGTHS = (16, 64, 128)
WARMUPS = 2
REPEATS = 5
MODES = {"uncached": False, "cached": True}


def measure_memory(model, prompt, length, use_cache):
    device = prompt.device
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    resident = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    result = greedy_tokens(model, prompt, length, use_cache=use_cache)
    torch.cuda.synchronize(device)
    allocated = torch.cuda.max_memory_allocated(device)
    memory = {
        "peak_allocated_bytes": allocated,
        "peak_above_resident_bytes": allocated - resident,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }
    del result
    return memory


def measure_case(model, prompt, length):
    device = prompt.device
    durations = {mode: [] for mode in MODES}
    generations = {mode: [] for mode in MODES}
    for trial in range(WARMUPS + REPEATS):
        order = tuple(MODES) if trial % 2 == 0 else tuple(reversed(MODES))
        for mode in order:
            torch.cuda.synchronize(device)
            start = perf_counter()
            result = greedy_tokens(model, prompt, length, use_cache=MODES[mode])
            torch.cuda.synchronize(device)
            seconds = perf_counter() - start
            if trial >= WARMUPS:
                durations[mode].append(seconds)
                generations[mode].append(result[0].tolist())
            del result

    measurements = {}
    for mode, use_cache in MODES.items():
        latency = median(durations[mode])
        measurements[mode] = {
            "latency_seconds": latency,
            "latency_trials_seconds": durations[mode],
            "generated_tokens_per_second": length / latency,
            **measure_memory(model, prompt, length, use_cache),
            "all_repeats_match": all(tokens == generations[mode][0] for tokens in generations[mode]),
            "generated_token_ids": generations[mode][0],
        }
    uncached, cached = (measurements[mode]["generated_token_ids"] for mode in MODES)
    difference = next((i + 1 for i, (a, b) in enumerate(zip(uncached, cached)) if a != b), None)
    return {
        "measurements": measurements,
        "speedup": measurements["uncached"]["latency_seconds"] / measurements["cached"]["latency_seconds"],
        "cached_tokens_match_uncached": difference is None,
        "first_differing_generated_token": difference,
    }


def summarize(rows):
    summary = []
    for length in LENGTHS:
        cases = [row for row in rows if row["new_tokens"] == length]
        latency = {mode: sum(row["measurements"][mode]["latency_seconds"] for row in cases) for mode in MODES}
        summary.append({
            "new_tokens": length,
            "prompt_count": len(cases),
            "speedup": latency["uncached"] / latency["cached"],
            "exact_token_matches": sum(row["cached_tokens_match_uncached"] for row in cases),
            "modes": {
                mode: {
                    "mean_of_prompt_median_latency_seconds": latency[mode] / len(cases),
                    "generated_tokens_per_second": length * len(cases) / latency[mode],
                    "peak_allocated_bytes": max(row["measurements"][mode]["peak_allocated_bytes"] for row in cases),
                    "peak_above_resident_bytes": max(row["measurements"][mode]["peak_above_resident_bytes"] for row in cases),
                    "peak_reserved_bytes": max(row["measurements"][mode]["peak_reserved_bytes"] for row in cases),
                } for mode in MODES
            },
        })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/p2-004.json"))
    args = parser.parse_args()
    if not os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or not Path("/kaggle/working").is_dir():
        parser.error("Performance benchmarking requires a Kaggle GPU session")
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Kaggle session")

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    software = provenance(device)
    if software["source_commit"] != args.source_commit or software["tracked_tree_dirty"]:
        parser.error("Use the supplied clean source commit")
    software["nvidia_driver"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).splitlines()[0].strip()
    model, tokenizer = load_inference_model(device)
    report = {
        "task": "P2-004", "schema_version": 1, "status": "running", "software": software,
        "gpu": {"index": 0, "model": torch.cuda.get_device_name(device), "visible_count": torch.cuda.device_count(),
                "compute_capability": torch.cuda.get_device_capability(device)},
        "model": {"id": MODEL_ID, "revision": MODEL_REVISION, "dtype": "fp16",
                  "attention_implementation": model.config._attn_implementation},
        "configuration": {
            "batch_size": 1, "decode": "greedy, fixed length, EOS does not stop generation",
            "new_token_counts": LENGTHS, "warmups_per_mode": WARMUPS, "timed_repeats_per_mode": REPEATS,
            "latency_scope": "CUDA-synchronized wall time for prompt prefill plus decoding, excluding tokenization",
            "memory_scope": "Separate pass after clearing unused allocator blocks, with model and prompt resident",
            "prompt_texts": PROMPTS,
        },
        "cases": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name, text in PROMPTS.items():
        prompt = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
        for length in LENGTHS:
            result = measure_case(model, prompt, length)
            report["cases"].append({"prompt": name, "prompt_tokens": prompt.shape[1], "new_tokens": length, **result})
            atomic_json(args.output, report)
            print(f"{name} {length}: {result['speedup']:.2f}x, exact={result['cached_tokens_match_uncached']}", flush=True)
    report["summary"] = summarize(report["cases"])
    report["status"] = "complete"
    atomic_json(args.output, report)
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()

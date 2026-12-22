"""Paired, fixed-length KV-cache timing on a single GPU."""
from statistics import median, quantiles, stdev
import time

import torch

from .inference import greedy_tokens
from .recovery import atomic_json


def measure(model, prompt, length, cached):
    device = prompt.device
    marks = {name: torch.cuda.Event(enable_timing=True) for name in ("start", "prefill_start", "prefill", "first", "end")}
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    resident = torch.cuda.memory_allocated(device)
    started = time.perf_counter()
    tokens = greedy_tokens(model, prompt, length, use_cache=cached, mark=lambda name: marks[name].record())
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    return {
        "prefill_cuda_ms": marks["prefill_start"].elapsed_time(marks["prefill"]),
        "ttft_cuda_ms": marks["start"].elapsed_time(marks["first"]),
        "decode_cuda_ms": marks["first"].elapsed_time(marks["end"]),
        "end_to_end_wall_ms": elapsed * 1000,
        "tokens_per_second": length / elapsed,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_above_resident_bytes": torch.cuda.max_memory_allocated(device) - resident,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "token_ids": tokens[0].tolist(),
    }


def distribution(values):
    return {"median": median(values), "p95": quantiles(values, n=100, method="inclusive")[94],
            "min": min(values), "max": max(values), "sd": stdev(values), "n": len(values)}


def first_difference(left, right):
    return next((i for i, (a, b) in enumerate(zip(left, right, strict=True), 1) if a != b), None)


def check_cases(model, cases, prompt_sets, out, deadline):
    path = out / "token_equivalence.json"
    result = {"status": "running", "cases": []}
    atomic_json(path, result)
    for case in cases:
        if time.monotonic() >= deadline:
            result["status"] = "deadline"
            atomic_json(path, result)
            return None
        prompt = torch.tensor([prompt_sets[case["prompt"]][:case["prompt_tokens"]]], device="cuda:0")
        if prompt.shape[1] != case["prompt_tokens"]:
            raise ValueError("Frozen case prompt length differs")
        length = case["new_tokens"]
        left, right = [greedy_tokens(model, prompt, length, use_cache=mode)[0].tolist()
                       for mode in (False, True)]
        difference = first_difference(left, right)
        result["cases"].append({**case, "uncached": left, "cached": right, "exact": difference is None,
                                "first_difference_1based": difference})
        atomic_json(path, result)
    accepted = all(case["exact"] for case in result["cases"])
    result["status"] = "passed" if accepted else "equivalence_failed"
    atomic_json(path, result)
    return [case["uncached"] for case in result["cases"]] if accepted else None


def run(model, registration, prompt_sets, out, deadline):
    plan = registration["benchmark"]
    report = {"status": "running", "design": plan, "prompts": prompt_sets, "cases": []}
    path = out / "benchmark.json"
    atomic_json(path, report)
    accepted_tokens = check_cases(model, plan["cases"], prompt_sets, out, deadline)
    if accepted_tokens is None:
        report["status"] = "blocked_by_correctness_preflight"
        atomic_json(path, report)
        return False
    for case_index, case in enumerate(plan["cases"]):
        prompt_ids = prompt_sets[case["prompt"]][:case["prompt_tokens"]]
        assert len(prompt_ids) == case["prompt_tokens"]
        prompt = torch.tensor([prompt_ids], device="cuda:0")
        result = {**case, "pairs": [], "status": "running"}
        report["cases"].append(result)
        atomic_json(path, report)
        length = case["new_tokens"]
        for index in range(plan["warmup_pairs"] + plan["timed_pairs"]):
            if time.monotonic() >= deadline:
                report["status"] = result["status"] = "deadline"
                atomic_json(path, report)
                return False
            order = ("uncached", "cached") if (case_index + index) % 2 == 0 else ("cached", "uncached")
            readings = {mode: measure(model, prompt, length, mode == "cached") for mode in order}
            left, right = (readings[mode]["token_ids"] for mode in ("uncached", "cached"))
            exact = len(left) == len(right) == length and left == right == accepted_tokens[case_index]
            result["pairs"].append({
                "order": order, "warmup": index < plan["warmup_pairs"],
                "modes": readings, "exact": exact,
                "first_difference_1based": first_difference(left, right),
            })
            if not exact:
                report["status"] = result["status"] = "equivalence_failed"
                atomic_json(path, report)
                return False
            atomic_json(path, report)
        timed = [pair["modes"] for pair in result["pairs"] if not pair["warmup"]]
        result["summary"] = {
            mode: {key: distribution([p[mode][key] for p in timed]) for key in timed[0][mode] if key != "token_ids"}
            for mode in ("uncached", "cached")
        }
        result["paired_end_to_end_speedup"] = distribution([
            p["uncached"]["end_to_end_wall_ms"] / p["cached"]["end_to_end_wall_ms"] for p in timed
        ])
        result["exact_all_pairs"] = all(p["exact"] for p in result["pairs"])
        result["deterministic_repeats"] = True
        result["status"] = "complete"
        atomic_json(path, report)
    exact = all(case["exact_all_pairs"] and case["deterministic_repeats"] for case in report["cases"])
    report["status"] = "complete" if exact else "equivalence_failed"
    primary = [c["paired_end_to_end_speedup"]["median"] for c in report["cases"] if c["family"] == "primary"]
    report["historical_workload_aggregate"] = []
    for reference in plan["p2_004_summary"]:
        cases = [c for c in report["cases"] if c["family"] == "historical_workload" and c["new_tokens"] == reference["new_tokens"]]
        totals = {mode: sum(c["summary"][mode]["end_to_end_wall_ms"]["median"] for c in cases)
                  for mode in ("uncached", "cached")}
        report["historical_workload_aggregate"].append({"new_tokens": reference["new_tokens"],
            "p2_004_speedup": reference["speedup"], "p2_010_speedup": totals["uncached"] / totals["cached"]})
    report["primary_speedup"] = distribution(primary)
    report["primary_by_context_length"] = {}
    for length in sorted({c["prompt_tokens"] for c in report["cases"] if c["family"] == "primary"}):
        cases = [c for c in report["cases"] if c["family"] == "primary" and c["prompt_tokens"] == length]
        report["primary_by_context_length"][length] = {
            "paired_speedup_across_workloads": distribution([c["paired_end_to_end_speedup"]["median"] for c in cases]),
            "modes": {mode: {key: distribution([c["summary"][mode][key]["median"] for c in cases])
                             for key in ("end_to_end_wall_ms", "tokens_per_second", "peak_allocated_bytes",
                                         "peak_above_resident_bytes", "peak_reserved_bytes")}
                      for mode in ("cached", "uncached")},
        }
    atomic_json(path, report)
    return exact

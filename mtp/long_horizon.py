"""Run one arm of the authorized seed-502 exploratory cohort on Kaggle."""

import argparse
from pathlib import Path
import os
import shutil

from .calibrated import TAU
from .pilot import ARMS, file_identity, read_json, require, run_arm, training_config
from .recovery import atomic_json, sha256_file


SEED = 502


def settings(plan, prefix):
    require(plan["task"] == "P2-007D" and plan["mode"] == "fresh_exploratory_cohort"
            and plan["seed"] == SEED and tuple(plan["arms"]) == tuple(ARMS)
            and plan["epochs_per_arm"] == 30 and plan["optimizer_updates_per_arm"] == 17850
            and plan["nonpadding_input_tokens_per_arm"] == 71811120
            and plan["val_targets"] == 245511 and plan["tau"] == TAU
            and plan["lr"] == prefix["optimizer"]["learning_rate"] == 0.0001
            and plan["schedule"] == prefix["optimizer"]["schedule"] == "constant"
            and plan["precision"] == prefix["precision"] == "fp16"
            and plan["micro_batch"] == prefix["batch_size"] == 32
            and plan["sequence_length"] == prefix["sequence_length"] == 128
            and plan["allowed_splits"] == ["train", "validation"], "Exploratory plan differs from the locked training conditions")
    return {**prefix, "seed": SEED, "execution_epochs": 30, "evaluation_epochs": list(range(31)),
            "comparison_epoch": 30, "optimizer_updates_per_arm": 17850, "nonpadding_input_tokens_per_arm": 71811120,
            "checkpoint_selection": "terminal_epoch_30", "experiment": plan["task"],
            "measurement_status": "prospective_single_seed_exploratory"}


def prepare_opening(arm, root, opening):
    needs_reference = arm != next(iter(ARMS))
    require((opening is not None) == needs_reference, "Matched standard-arm opening receipt missing or unexpected")
    if opening is not None:
        fields = {"initial_backbone_sha256", "initial_aux_sha256", "initial_rng_sha256", "fresh_optimizer_state",
                  "prepared_sha256", "input_manifest_sha256", "initial_validation"}
        require(set(opening) == fields and opening["fresh_optimizer_state"],
                "Reference opening does not identify the standard arm initialization")
        path = root / "matched_initial.json"
        require(not path.exists(), "Reference initialization path already exists")
        atomic_json(path, opening)


def exact_inputs(root, expected_hash, config):
    manifests = list(root.rglob("input_manifest.json"))
    require(len(manifests) == 1, "Expected one private train/validation dataset")
    data = manifests[0].parent
    require({path for path in root.rglob("*") if path.is_file()} ==
            {path for path in data.iterdir() if path.is_file()}, "Unexpected file outside train/validation dataset")
    return data, file_identity(data, manifests[0], expected_hash, config)


def main():
    # The shipped job runtime checker is the unmodified, byte-pinned pilot checker.
    from pilot_job import runtime

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha", required=True)
    parser.add_argument("--pilot-preregistration", type=Path, required=True)
    parser.add_argument("--software", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--stop-monotonic", type=float, required=True)
    parser.add_argument("--opening", type=Path)
    parser.add_argument("--opening-sha")
    args = parser.parse_args()
    require(bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")), "Exploratory training only runs on Kaggle")
    require(sha256_file(args.plan) == args.plan_sha, "Exploratory plan SHA-256 differs")
    plan = read_json(args.plan)
    prefix, _ = training_config(args.pilot_preregistration)
    config = settings(plan, prefix)
    env = runtime(read_json(args.software)["software"], args.commit)
    env.update(plan_sha256=args.plan_sha, task=plan["task"], pytorch_training_seed=SEED,
               free_bytes_before_training=shutil.disk_usage(args.output).free,
               matching_opening_sha256=args.opening_sha)
    require(env["free_bytes_before_training"] >= 10 * 2**30, "Private recovery scratch is below 10 GiB")
    data, stats = exact_inputs(Path("/kaggle/input"), plan["input_manifest_sha256"], config)
    atomic_json(args.output / "runtime.json", env)
    if args.opening is not None:
        require(sha256_file(args.opening) == args.opening_sha, "Reference opening digest differs")
    prepare_opening(args.arm, args.output, read_json(args.opening) if args.opening is not None else None)
    arm_root = args.output / args.arm
    arm_root.mkdir(exist_ok=False)
    run_arm(args.arm, data, arm_root, config, stats, env, plan["input_manifest_sha256"], args.stop_monotonic)


if __name__ == "__main__":
    main()

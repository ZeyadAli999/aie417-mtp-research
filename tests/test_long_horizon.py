import time

import pytest
import torch
from torch.utils.data import TensorDataset

from mtp.long_horizon import prepare_opening, settings
from mtp.pilot import ARMS, adamw, continue_training, match_initial
from mtp.recovery import capture_rng, restore_recovery, save_recovery
from mtp.train import initial_state
from test_calibrated_pilot import check_weights_match, config, seed_everything, tiny_model


def test_only_prospectively_fixed_long_horizon_is_accepted():
    base = dict(config(), precision="fp16", batch_size=32, sequence_length=128)
    plan = {"task": "P2-007D", "mode": "fresh_exploratory_cohort", "seed": 502, "arms": list(ARMS),
            "epochs_per_arm": 30, "optimizer_updates_per_arm": 17850, "nonpadding_input_tokens_per_arm": 71811120,
            "val_targets": 245511, "tau": 0.05, "lr": 0.0001, "schedule": "constant", "precision": "fp16",
            "micro_batch": 32, "sequence_length": 128, "allowed_splits": ["train", "validation"]}
    long = settings(plan, base)
    assert long["evaluation_epochs"] == list(range(31))
    assert long["seed"] == 502 and long["optimizer"]["learning_rate"] == 0.0001
    assert base["seed"] == 501 and base["execution_epochs"] == 3
    for mutation in ({"seed": 501}, {"epochs_per_arm": 3}, {"lr": 0.0002}, {"tau": 0.1}):
        with pytest.raises(RuntimeError, match="locked"):
            settings(dict(plan, **mutation), base)


def test_separate_jobs_match_the_standard_opening(tmp_path):
    opening = {key: "fixture" for key in (
        "initial_backbone_sha256", "initial_aux_sha256", "initial_rng_sha256", "prepared_sha256", "input_manifest_sha256"
    )}
    opening["fresh_optimizer_state"] = True
    metrics = {"valid_targets": 15}
    with pytest.raises(RuntimeError, match="receipt"):
        prepare_opening("ga_mtp_v1", tmp_path, None)
    prepare_opening("ga_mtp_v1", tmp_path, {**opening, "initial_validation": metrics})
    match_initial(tmp_path / "matched_initial.json", "ga_mtp_v1", opening, metrics)
    with pytest.raises(RuntimeError, match="starting state"):
        match_initial(tmp_path / "matched_initial.json", "calibrated_ga_mtp_v2", opening, {"valid_targets": 12})


def equal_tree(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            equal_tree(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            equal_tree(x, y)
    else:
        assert a == b


@pytest.mark.parametrize("arm", ARMS)
def test_exact_epoch_boundary_resume_including_optimizer_scaler_and_rng(arm, tmp_path):
    cpu = torch.device("cpu")
    options = dict(config(), execution_epochs=4, seed=502, precision="fp16")
    ids = torch.arange(20).view(5, 4) % 13
    batches = TensorDataset(ids, torch.ones_like(ids, dtype=torch.bool))
    identity = {"arm": arm, "experiment": "synthetic", "seed": 502, "schedule": "constant"}

    def run(epoch_stop, restore=None):
        seed_everything()
        torch.manual_seed(502)
        model = tiny_model(ARMS[arm])
        opt = adamw(model, options)
        scaler = torch.amp.GradScaler("cpu", init_scale=128, growth_interval=1_000_000)
        state = {"epoch": 0, "next_batch": 0, "tokens_processed": 0, "history": [], "epoch_history": [],
                 "training_seconds": 0.0, "logging_seconds": 0.0}
        if restore:
            state = restore_recovery(restore, model, opt, scaler, identity, cpu)

        def checkpoint():
            if state["epoch"] == 3 and state["next_batch"] == 0 and epoch_stop == 3:
                save_recovery(tmp_path, model, opt, scaler, state, identity, cpu, keep=2)

        continue_training(model, opt, scaler, cpu, batches, batches, state,
                          dict(options, execution_epochs=epoch_stop), arm, time.monotonic()+90,
                          lambda *_args, **_kwargs: None, checkpoint)
        return model, opt.state_dict(), scaler.state_dict(), state["history"], capture_rng(cpu)

    direct = run(4)
    run(3)
    path = tmp_path / "update-000000009.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert saved["state"]["epoch"] == 3 and saved["state"]["next_batch"] == 0
    assert saved["scaler"]["scale"] == 128
    resumed = run(4, path)
    check_weights_match(direct[0], resumed[0])
    for expected, actual in zip(direct[1:], resumed[1:]):
        equal_tree(expected, actual)

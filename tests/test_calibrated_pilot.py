import copy
import hashlib
import math
import random
import time

import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset
from transformers import GPT2Config, GPT2LMHeadModel

from mtp.calibrated import calibrated_metrics, calibrated_objective, calibrated_update
from mtp.controller import controller_metrics
from mtp.model import Predictor
from mtp.pilot import ARMS, V2, adamw, continue_training, file_identity, match_initial
from mtp.recovery import atomic_json, restore_recovery, save_recovery
from mtp.train import initial_state, training_scaler, update_step


CPU = torch.device("cpu")


@pytest.mark.parametrize("cosine,expected", [(-1, 0), (-0.01, 0), (0, 0), (0.025, 0.25), (0.05, 0.5),
                                             (0.10, 0.5), (1, 0.5)])
def test_calibrated_gate(cosine, expected):
    first = torch.tensor([1.0, 0.0])
    second = torch.tensor([cosine, math.sqrt(1-cosine**2)])
    result = calibrated_metrics(first, second)
    assert result["dynamic_lambda"] == pytest.approx(expected, abs=1e-7)
    assert result["gradient_cosine"] == pytest.approx(cosine)
    before = controller_metrics(first, second, "ga_mtp")
    assert result["dynamic_lambda"] + 1e-7 >= before["dynamic_lambda"]
    assert calibrated_metrics(first, second, tau=1) == before


def test_binding_cap_when_auxiliary_norm_dominates():
    result = calibrated_metrics(torch.tensor([1., 0.]), torch.tensor([3., 4.]))
    assert result["magnitude_cap_binds"]
    assert result["magnitude_ratio"] == pytest.approx(0.4)
    assert result["dynamic_lambda"] == pytest.approx(0.2)
    assert result["dynamic_lambda"] * result["hidden_aux_grad_norm"] == pytest.approx(1.0)


@pytest.mark.parametrize("norm", [0.0, 0.4e-12])
def test_undefined_norm_is_guarded(norm):
    metrics = calibrated_metrics(torch.tensor([norm, 0.]), torch.tensor([1., 0.]))
    assert metrics["dynamic_lambda"] == 0 and metrics["zero_weight_reason"] == "zero_norm"
    assert metrics["gradient_cosine"] is metrics["magnitude_ratio"] is metrics["magnitude_cap_binds"] is None


@pytest.mark.parametrize("nonfinite", [math.nan, math.inf, -math.inf])
def test_nonfinite_gradient_stops(nonfinite):
    with pytest.raises(FloatingPointError, match="Nonfinite calibrated"):
        calibrated_metrics(torch.tensor([1., 0.]), torch.tensor([nonfinite, 0.]))


def test_underflow_is_not_counted_as_a_conflict():
    with pytest.raises(FloatingPointError, match="underflow"):
        calibrated_metrics(torch.tensor([2e-12, 0.]), torch.tensor([1e-19, 1e10]))


@pytest.mark.parametrize("tau", [0, -0.05, 1.1, math.nan])
def test_rejects_unusable_calibration(tau):
    with pytest.raises(ValueError, match="saturation threshold"):
        calibrated_metrics(torch.ones(2), torch.ones(2), tau=tau)


def tiny_model(variant="ga_mtp"):
    config = GPT2Config(vocab_size=13, n_positions=8, n_embd=8, n_layer=1, n_head=2,
                        resid_pdrop=0.2, embd_pdrop=0.2, attn_pdrop=0.2)
    return Predictor(GPT2LMHeadModel(config), variant)


def seed_everything():
    random.seed(501)
    np.random.seed(501)
    torch.manual_seed(501)


def check_weights_match(first, second):
    for name, tensor in first.state_dict().items():
        torch.testing.assert_close(tensor, second.state_dict()[name], rtol=0, atol=0)


def test_detached_weight_and_two_horizon_gradient():
    seed_everything()
    model = tiny_model().eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    mask = torch.ones_like(ids, dtype=torch.bool)
    p, q, hidden = model(ids, mask, return_hidden=True)
    combined, l1, l2, diagnostic = calibrated_objective(p, q, hidden, ids, mask, training_scaler("fp32"), True)
    params = (model.lm.lm_head.weight, model.aux.weight)
    assert model.lm.transformer.wte.weight is params[0]
    assert all(p.grad is None for p in model.parameters())
    expected = torch.autograd.grad(l1 + diagnostic["dynamic_lambda"] * l2, params, retain_graph=True)
    actual = torch.autograd.grad(combined, params, retain_graph=True)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    with pytest.raises(FloatingPointError, match="Nonfinite horizon loss"):
        calibrated_objective(p, q * math.nan, hidden, ids, mask, training_scaler("fp32"), True)


def test_no_auxiliary_targets_skips_vjp():
    ids = torch.tensor([[1, 2, 0]])
    mask = torch.tensor([[True, True, False]])
    logits = torch.zeros(1, 3, 5, requires_grad=True)
    loss, main, aux, stats = calibrated_objective(logits, None, None, ids, mask, training_scaler("fp32"), False)
    assert loss is main and aux is None and stats["zero_weight_reason"] == "no_aux_targets"
    assert stats["dynamic_lambda"] == 0 and torch.autograd.grad(loss, logits)[0].norm() > 0


def test_fp16_scaled_vjps_produce_finite_detached_weight_on_cpu():
    hidden = torch.ones((1, 3, 2), requires_grad=True)
    head = torch.nn.Linear(2, 4)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[0.02, 0.00], [0.01, 0.00], [-0.01, 0.00], [0.03, 0.00]]))
    with torch.autocast("cpu", dtype=torch.float16):
        output = head(hidden)
    ids = torch.tensor([[0, 1, 2]])
    mask = torch.ones_like(ids, dtype=torch.bool)
    scaler = torch.amp.GradScaler("cpu", init_scale=128)
    loss, _, _, diagnostics = calibrated_objective(output, output, hidden, ids, mask, scaler, True)
    assert output.dtype == torch.float16 and math.isfinite(loss.item())
    assert scaler.get_scale() == 128 and 0 <= diagnostics["dynamic_lambda"] <= 0.5
    assert torch.isfinite(torch.autograd.grad(loss, hidden)[0]).all()


def config():
    return {"optimizer": {"schedule": "constant", "learning_rate": 0.0001, "weight_decay": 0.01, "foreach": False},
            "initial_and_expected_loss_scale": 128, "precision": "fp32", "seed": 501, "batch_size": 2,
            "execution_epochs": 3, "updates_per_epoch": 3, "nonpadding_input_tokens_per_epoch": 20,
            "validation_head1_targets": 15, "checkpoint_every_updates": 2}


def test_tau_one_update_is_bit_exact_v1():
    seed_everything()
    original = tiny_model()
    candidate = copy.deepcopy(original)
    ids = torch.tensor([[1, 2, 3, 4], [2, 5, 8, 11]])
    mask = torch.ones_like(ids, dtype=torch.bool)
    state = torch.get_rng_state()
    expected = update_step(original, adamw(original, config()), training_scaler("fp32"), ids, mask, CPU, "fp32", 0.5)
    torch.set_rng_state(state)
    actual = calibrated_update(candidate, adamw(candidate, config()), training_scaler("fp32"),
                               ids, mask, CPU, "fp32", True, tau=1)
    assert expected == actual
    check_weights_match(original, candidate)


def tiny_run(arm, *, epochs=3, halt=None, saved=None, resume=None, directory=None):
    seed_everything()
    options = config()
    options["execution_epochs"] = epochs
    ids = torch.arange(20).view(5, 4) % 13
    dataset = TensorDataset(ids, torch.ones_like(ids, dtype=torch.bool))
    model = tiny_model(ARMS[arm])
    torch.manual_seed(501)
    opt, scaler = adamw(model, options), training_scaler("fp32", fixed_scale=True)
    identity = {"arm": arm, "schedule": "constant", "prepared_sha256": "synthetic-only"}
    state = initial_state()
    state["epoch_history"] = []
    if resume:
        state = restore_recovery(resume, model, opt, scaler, identity, CPU)

    def report(kind, **event):
        if halt == "after_epoch_3" and kind == "epoch_validated" and event["epoch"] == 3:
            raise InterruptedError("Synthetic reference stopped after full epoch 3")

    def checkpoint():
        if directory:
            path = save_recovery(directory, model, opt, scaler, state, identity, CPU, keep=2)
            if saved is not None:
                saved.append(path)
            if halt == len(state["history"]):
                raise InterruptedError("Synthetic recovery boundary")

    try:
        continue_training(model, opt, scaler, CPU, dataset, dataset, state, options, arm, time.monotonic() + 120,
                          report, checkpoint)
    except InterruptedError:
        assert halt is not None
    return model, state


@pytest.mark.parametrize("arm", ARMS)
def test_three_epochs_match_reference_schedule_prefix(arm):
    short, pilot = tiny_run(arm)
    reference, long_prefix = tiny_run(arm, epochs=30, halt="after_epoch_3")
    assert pilot["history"] == long_prefix["history"]
    assert len(pilot["history"]) == 9 and pilot["tokens_processed"] == 60
    assert [e["epoch"] for e in pilot["epoch_history"]] == [1, 2, 3]
    assert [e["validation"] for e in pilot["epoch_history"]] == [e["validation"] for e in long_prefix["epoch_history"]]
    assert all(row["group_learning_rates"] == [0.0001] and row["optimizer_step_verified"] for row in pilot["history"])
    check_weights_match(short, reference)


@pytest.mark.parametrize("boundary", [2, 3])
def test_v2_starts_from_identical_recovery_cursor(tmp_path, boundary):
    baseline, full = tiny_run(V2)
    saved = []
    tiny_run(V2, halt=boundary, directory=tmp_path, saved=saved)
    resumed, recovered = tiny_run(V2, resume=saved[-1])
    assert recovered["history"] == full["history"]
    assert recovered["order_chain"] == full["order_chain"]
    check_weights_match(baseline, resumed)


def test_wrong_initialization_is_rejected(tmp_path):
    keys = ("initial_backbone_sha256", "initial_aux_sha256", "initial_rng_sha256", "fresh_optimizer_state",
            "prepared_sha256", "input_manifest_sha256")
    first = {key: "synthetic" for key in keys}
    p = tmp_path / "initial.json"
    match_initial(p, "standard_mtp", first, {"valid_targets": 6})
    match_initial(p, "ga_mtp_v1", first, {"valid_targets": 6})
    with pytest.raises(RuntimeError, match="starting state"):
        match_initial(p, V2, dict(first, initial_aux_sha256="other"), {"valid_targets": 6})


def test_mount_rejects_extra_files_or_wrong_contents(tmp_path):
    zero = hashlib.sha256(b"").hexdigest()
    files = {name: {"bytes": 0, "sha256": zero}
             for name in ("train.npz", "validation.npz", "stats.json", "config.json", "model.safetensors")}
    for name in files:
        (tmp_path / name).touch()
    manifest = tmp_path / "input_manifest.json"
    atomic_json(manifest, {"files": files})
    signature = hashlib.sha256(manifest.read_bytes()).hexdigest()
    p = tmp_path / "unauthorized-synthetic.npz"
    p.touch()
    with pytest.raises(RuntimeError, match="allowlist"):
        file_identity(tmp_path, manifest, signature, {})
    p.unlink()
    (tmp_path / "train.npz").write_bytes(b"bad")
    with pytest.raises(RuntimeError, match="size or digest"):
        file_identity(tmp_path, manifest, signature, {})

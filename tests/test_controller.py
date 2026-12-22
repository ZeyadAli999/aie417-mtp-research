import math

import pytest
import torch
from torch import nn
from transformers import GPT2Config, GPT2LMHeadModel

from mtp.controller import adaptive_objective, controller_metrics, hidden_gradient
from mtp.model import ADAPTIVE_VARIANTS, Predictor
from mtp.train import training_scaler


@pytest.mark.parametrize("variant,expected", zip(ADAPTIVE_VARIANTS, (0.15, 0.30, 0.25)))
def test_gate_and_cap_match_proposal(variant, expected):
    metrics = controller_metrics(torch.tensor([1., 0.]), torch.tensor([2.4, 3.2]), variant)
    assert metrics["gradient_cosine"] == pytest.approx(0.6)
    assert metrics["magnitude_ratio"] == pytest.approx(0.5)
    assert metrics["dynamic_lambda"] == pytest.approx(expected)
    assert metrics["magnitude_cap_binds"] is (None if variant == "alignment_only" else True)


@pytest.mark.parametrize("variant", ADAPTIVE_VARIANTS)
def test_controller_handles_negative_cosine_zero_norm_and_nonfinite_values(variant):
    first = torch.tensor([1., 0.])
    opposed = controller_metrics(first, -first, variant)
    assert opposed["gradient_cosine"] == -1
    assert opposed["dynamic_lambda"] == (0.5 if variant == "magnitude_cap_only" else 0)
    tiny = controller_metrics(first, torch.tensor([1e-13, 0]), variant)
    assert tiny["gradient_cosine"] is None
    assert tiny["dynamic_lambda"] == 0
    assert tiny["zero_weight_reason"] == "zero_norm"
    for bad in (math.inf, math.nan):
        with pytest.raises(FloatingPointError, match="diagnostic gradient"):
            controller_metrics(first, torch.tensor([bad, 0]), variant)


def test_detached_weight_preserves_auxiliary_and_tied_embedding_gradient():
    torch.manual_seed(417)
    config = GPT2Config(vocab_size=13, n_positions=8, n_layer=1, n_embd=8, n_head=2)
    model = Predictor(GPT2LMHeadModel(config), "magnitude_cap_only").eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    mask = torch.ones_like(ids, dtype=torch.bool)
    logits, aux, hidden = model(ids, mask, return_hidden=True)
    scaler = training_scaler("fp32")
    combined, l1, l2, diag = adaptive_objective(logits, aux, hidden, ids, mask, model.variant, scaler, True)
    params = model.lm.transformer.wte.weight, model.aux.weight
    assert model.lm.lm_head.weight is params[0]
    assert all(p.grad is None for p in model.parameters())
    assert 0 < diag["dynamic_lambda"] <= 0.5
    actual = torch.autograd.grad(combined, params, retain_graph=True)
    expected = torch.autograd.grad(l1 + float(diag["dynamic_lambda"]) * l2, params, retain_graph=True)
    assert actual[1].norm().item() > 0
    for gradient, reference in zip(actual, expected):
        torch.testing.assert_close(gradient, reference)

    with pytest.raises(FloatingPointError, match="horizon loss"):
        adaptive_objective(logits, aux * float("nan"), hidden, ids, mask, model.variant, scaler, True)


def test_missing_aux_targets_bypass_the_diagnostic():
    ids = torch.tensor([[1, 2, 0]])
    mask = torch.tensor([[True, True, False]])
    logits = torch.zeros(1, 3, 4, requires_grad=True)
    # The hidden argument is deliberately absent to verify no VJP is attempted.
    combined, l1, l2, diag = adaptive_objective(
        logits, None, None, ids, mask, "ga_mtp", training_scaler("fp32"), False
    )
    assert combined is l1 and l2 is None
    assert diag["zero_weight_reason"] == "no_aux_targets"
    assert diag["dynamic_lambda"] == 0
    assert torch.autograd.grad(combined, logits)[0].norm().item() > 0


def test_fp16_diagnostic_scales_before_the_head_vjp():
    hidden = torch.ones((1, 2), requires_grad=True)
    head = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        head.weight.fill_(0.01)
    with torch.autocast("cpu", dtype=torch.float16):
        prediction = head(hidden)
    fp16_loss = prediction.float().sum() * 1e-7
    reference = torch.autograd.grad(head(hidden).sum() * 1e-7, hidden)[0]
    unscaled = hidden_gradient(fp16_loss, hidden, torch.amp.GradScaler("cpu", enabled=False))
    scaled = hidden_gradient(fp16_loss, hidden, torch.amp.GradScaler("cpu", init_scale=128))
    assert unscaled.count_nonzero() == 0
    torch.testing.assert_close(scaled, reference, rtol=0.10, atol=0)

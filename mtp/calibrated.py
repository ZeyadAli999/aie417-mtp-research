"""Calibrated GA-MTP objective for the isolated seed-501 pilot."""

import math

import torch

from .controller import EPSILON, MAX_AUX_WEIGHT, adaptive_objective, hidden_gradient
from .model import head_statistics
from .train import autocast


TAU = 0.05


def calibrated_metrics(primary_gradient, auxiliary_gradient, tau=TAU):
    if not math.isfinite(tau) or not 0 < tau <= 1:
        raise ValueError("Cosine saturation threshold must be in (0, 1]")
    first = primary_gradient.detach().float().flatten()
    second = auxiliary_gradient.detach().float().flatten()
    a, b = first.norm(), second.norm()
    cosine = torch.dot(first / a.clamp_min(EPSILON), second / b.clamp_min(EPSILON)).clamp(-1, 1)
    ratio = a / (MAX_AUX_WEIGHT * b + EPSILON)
    weight = a.new_tensor(MAX_AUX_WEIGHT) * (cosine / tau).clamp(0, 1) * ratio.clamp_max(1)
    a, b, cosine, ratio, weight = torch.stack((a, b, cosine, ratio, weight)).tolist()
    if not all(map(math.isfinite, (a, b, cosine, ratio, weight))):
        raise FloatingPointError("Nonfinite calibrated hidden gradient or controller statistic")
    defined = min(a, b) > EPSILON
    if not defined:
        reason = "zero_norm"
        weight = 0.0
    elif cosine <= 0:
        reason = "nonpositive_cosine"
    elif weight == 0:
        raise FloatingPointError("Calibrated auxiliary weight underflow on a defined positive cosine")
    else:
        reason = None
    return {
        "hidden_primary_grad_norm": a, "hidden_aux_grad_norm": b, "gradient_cosine": cosine if defined else None,
        "magnitude_ratio": ratio if defined else None, "magnitude_cap_binds": ratio < 1 if defined else None,
        "dynamic_lambda": weight, "zero_weight_reason": reason,
    }


def calibrated_objective(primary, auxiliary, hidden, ids, mask, scaler, has_aux_targets, *, tau=TAU):
    if not has_aux_targets:
        return adaptive_objective(primary, None, None, ids, mask, "ga_mtp", scaler, False)
    primary_sum, primary_count, _ = head_statistics(primary, ids, mask, 1)
    auxiliary_sum, auxiliary_count, _ = head_statistics(auxiliary, ids, mask, 2)
    first = primary_sum / primary_count.clamp_min(1)
    second = auxiliary_sum / auxiliary_count.clamp_min(1)
    scale = scaler.get_scale()
    if not math.isfinite(scale) or scale <= 0:
        raise FloatingPointError("Invalid FP16 loss scale")
    if not torch.stack((first, second)).isfinite().all().item():
        raise FloatingPointError("Nonfinite horizon loss before calibrated hidden-space diagnostics")
    metrics = calibrated_metrics(hidden_gradient(first, hidden, scaler), hidden_gradient(second, hidden, scaler), tau)
    return first + metrics["dynamic_lambda"] * second, first, second, metrics


def calibrated_update(model, optimizer, scaler, ids, mask, device, precision, has_aux_targets, *, tau=TAU, max_grad_norm=1.0):
    """Use the same forward, clipping and optimizer semantics as unmodified V1."""
    ids, mask = ids.to(device), mask.to(device)
    optimizer.zero_grad(set_to_none=True)
    with autocast(device, precision):
        primary, auxiliary, hidden = model(ids, mask, include_aux=has_aux_targets, return_hidden=True)
    loss, first, second, diagnostics = calibrated_objective(
        primary, auxiliary, hidden, ids, mask, scaler, has_aux_targets, tau=tau
    )
    if not torch.isfinite(loss).item():
        raise FloatingPointError("Nonfinite calibrated training objective before optimizer step")
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True)
    shared = model.lm.transformer.h[0].attn.c_attn.weight
    shared_norm = shared.grad.norm().item()
    aux = model.aux.weight.grad
    aux_norm = aux.norm().item() if aux is not None else None
    sample = shared.detach().flatten()[:32]
    before = sample.clone()
    scaler.step(optimizer)
    scaler.update()
    return {"loss": loss.item(), "head1_loss": first.item(), "head2_loss": second.item() if second is not None else None,
            "grad_norm_before_clip": norm.item(), "shared_attention_grad_norm": shared_norm,
            "aux_projection_grad_norm": aux_norm, "sampled_weight_max_change": (sample - before).abs().max().item(),
            **diagnostics}

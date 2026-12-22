"""Gradient alignment and magnitude capping at the shared hidden tensor."""
import torch

from .model import head_statistics


MAX_AUX_WEIGHT = 0.5
EPSILON = 1e-12


def controller_metrics(primary_gradient, auxiliary_gradient, variant):
    first = primary_gradient.detach().float().flatten()
    second = auxiliary_gradient.detach().float().flatten()
    a = first.norm()
    b = second.norm()
    if not torch.stack((a, b)).isfinite().all().item():
        raise FloatingPointError("Nonfinite hidden-space diagnostic gradient")
    defined = (a > EPSILON) & (b > EPSILON)
    # Normalize first to avoid overflow in the product of the two norms.
    cosine = torch.dot(first / a.clamp_min(EPSILON), second / b.clamp_min(EPSILON)).clamp(-1, 1)
    alignment = cosine.clamp_min(0)
    ratio = a / (MAX_AUX_WEIGHT * b + EPSILON)
    cap = ratio.clamp_max(1)
    weight = a.new_tensor(MAX_AUX_WEIGHT)
    if variant != "magnitude_cap_only":
        weight = weight * alignment
    if variant != "alignment_only":
        weight = weight * cap
    weight = torch.where(defined, weight, 0)
    a_value, b_value, cosine_value, ratio_value, weight_value = torch.stack(
        (a, b, cosine, torch.where(defined, ratio, 0), weight)
    ).tolist()
    if min(a_value, b_value) <= EPSILON:
        reason = "zero_norm"
    elif variant != "magnitude_cap_only" and cosine_value <= 0:
        reason = "nonpositive_cosine"
    else:
        reason = "weight_underflow" if weight_value == 0 else None
    return {
        "hidden_primary_grad_norm": a_value,
        "hidden_aux_grad_norm": b_value,
        "gradient_cosine": cosine_value if reason != "zero_norm" else None,
        "magnitude_ratio": ratio_value if reason != "zero_norm" else None,
        "magnitude_cap_binds": ratio_value < 1 if reason != "zero_norm" and variant != "alignment_only" else None,
        "dynamic_lambda": weight_value,
        "zero_weight_reason": reason,
    }


def hidden_gradient(loss, hidden, scaler):
    # Scale before the VJP so gradients traversing autocast FP16 head operations
    # retain small values. Unscale in FP32 before every controller reduction.
    scaled = scaler.scale(loss)
    gradient, = torch.autograd.grad(scaled, hidden, retain_graph=True, create_graph=False)
    return gradient.detach().float() / scaler.get_scale()


def adaptive_objective(primary, auxiliary, hidden, ids, mask, variant, scaler, has_aux_targets):
    primary_sum, primary_count, _ = head_statistics(primary, ids, mask, 1)
    primary_loss = primary_sum / primary_count.clamp_min(1)
    if not has_aux_targets:
        return primary_loss, primary_loss, None, {
            "hidden_primary_grad_norm": None,
            "hidden_aux_grad_norm": None,
            "gradient_cosine": None,
            "magnitude_ratio": None,
            "magnitude_cap_binds": None,
            "dynamic_lambda": 0.0,
            "zero_weight_reason": "no_aux_targets",
        }
    auxiliary_sum, auxiliary_count, _ = head_statistics(auxiliary, ids, mask, 2)
    auxiliary_loss = auxiliary_sum / auxiliary_count.clamp_min(1)
    if not torch.stack((primary_loss, auxiliary_loss)).isfinite().all().item():
        raise FloatingPointError("Nonfinite horizon loss before hidden-space diagnostics")
    diagnostics = controller_metrics(hidden_gradient(primary_loss, hidden, scaler),
                                     hidden_gradient(auxiliary_loss, hidden, scaler), variant)
    return primary_loss + diagnostics["dynamic_lambda"] * auxiliary_loss, primary_loss, auxiliary_loss, diagnostics

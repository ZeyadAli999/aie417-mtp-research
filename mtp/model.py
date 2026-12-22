"""DistilGPT2 with an optional second future-token head."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import GPT2Config, GPT2LMHeadModel

from .recovery import atomic_save

ADAPTIVE_VARIANTS = ("ga_mtp", "alignment_only", "magnitude_cap_only")
VARIANTS = ("ntp", "mtp", *ADAPTIVE_VARIANTS)


class Predictor(nn.Module):
    def __init__(self, lm: GPT2LMHeadModel, variant: str):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant: {variant}")
        self.lm = lm
        self.variant = variant
        self.aux = None
        if variant != "ntp":
            self.aux = nn.Linear(lm.config.n_embd, lm.config.n_embd, bias=False)
            nn.init.normal_(self.aux.weight, std=lm.config.initializer_range)

    @classmethod
    def from_pretrained(cls, model_id: str, revision: str, variant: str):
        lm = GPT2LMHeadModel.from_pretrained(model_id, revision=revision, use_safetensors=True)
        return cls(lm, variant)

    def forward(self, ids, mask, *, include_aux=True, return_hidden=False):
        # Call the causal trunk directly. Hugging Face never sees labels here.
        hidden = self.lm.transformer(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        primary = self.lm.lm_head(hidden)
        auxiliary = self.lm.lm_head(self.aux(hidden)) if include_aux and self.aux is not None else None
        if return_hidden:
            return primary, auxiliary, hidden
        return primary, auxiliary

    def save_checkpoint(self, path: Path, metadata: dict):
        atomic_save(path, {
            "format_version": 1, "variant": self.variant, "config": self.lm.config.to_dict(),
            "state_dict": self.state_dict(), "metadata": metadata,
        })

    @classmethod
    def load_checkpoint(cls, path: Path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["format_version"] != 1:
            raise ValueError("Unsupported checkpoint version")
        model = cls(GPT2LMHeadModel(GPT2Config.from_dict(checkpoint["config"])), checkpoint["variant"])
        model.load_state_dict(checkpoint["state_dict"])
        return model, checkpoint["metadata"]


def shifted_targets(ids, mask, horizon: int):
    """Align each position t to t+h, masking any span containing padding."""
    if ids.size(1) <= horizon:
        return ids[:, :0]
    valid = mask.bool().unfold(1, horizon + 1, 1).all(dim=-1)
    return ids[:, horizon:].masked_fill(~valid, -100)


def head_statistics(logits, ids, mask, horizon: int):
    targets = shifted_targets(ids, mask, horizon)
    scores = logits[:, : targets.size(1)].float()
    valid = targets.ne(-100)
    total_loss = F.cross_entropy(
        scores.reshape(-1, scores.size(-1)), targets.reshape(-1), ignore_index=-100, reduction="sum",
    )
    return total_loss, valid.sum(), ((scores.argmax(dim=-1) == targets) & valid).sum()


def objective(primary, auxiliary, ids, mask, lambda_aux: float):
    primary_sum, primary_count, _ = head_statistics(primary, ids, mask, 1)
    primary_loss = primary_sum / primary_count.clamp_min(1)
    if auxiliary is None:
        return primary_loss, primary_loss, None
    auxiliary_sum, auxiliary_count, _ = head_statistics(auxiliary, ids, mask, 2)
    auxiliary_loss = auxiliary_sum / auxiliary_count.clamp_min(1)
    return primary_loss + lambda_aux * auxiliary_loss, primary_loss, auxiliary_loss

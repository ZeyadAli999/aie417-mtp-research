import math

import pytest
import torch
import torch.nn.functional as F
from transformers import GPT2Config, GPT2LMHeadModel

from mtp.model import Predictor, head_statistics, objective, shifted_targets
from mtp.train import evaluate

CPU = torch.device("cpu")


def tiny(variant):
    torch.manual_seed(417)
    config = GPT2Config(
        vocab_size=11, n_positions=16, n_layer=1, n_embd=8, n_head=2,
        resid_pdrop=0, embd_pdrop=0, attn_pdrop=0,
    )
    return Predictor(GPT2LMHeadModel(config), variant)


@pytest.mark.parametrize("horizon, expected", [
    (1, [[2, 3, 0, -100], [5, 0, -100, -100], [-100, -100, -100, -100]]),
    (2, [[3, 0, -100], [0, -100, -100], [-100, -100, -100]]),
])
def test_exact_targets_with_end_padding_and_genuine_eos(horizon, expected):
    ids = torch.tensor([[1, 2, 3, 0, 0], [4, 5, 0, 0, 0], [6, 0, 8, 7, 0]])
    mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0], [1, 0, 1, 0, 0]])
    assert shifted_targets(ids, mask, horizon).tolist() == expected


def test_ntp_matches_hugging_face_shifted_loss_exactly_once():
    model = tiny("ntp").eval()
    ids = torch.tensor([[3, 4, 0, 0], [2, 8, 5, 0]])
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])
    logits, aux = model(ids, mask)
    ours, _, _ = objective(logits, aux, ids, mask, 0.5)
    labels = ids.masked_fill(mask == 0, -100)
    reference = model.lm(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False).loss
    torch.testing.assert_close(ours, reference)


def test_both_heads_are_causal():
    model = tiny("mtp").eval()
    ids = torch.tensor([[1, 2, 3, 4, 5], [1, 2, 3, 9, 10]])
    for logits in model(ids, torch.ones_like(ids)):
        torch.testing.assert_close(logits[0, :3], logits[1, :3], atol=1e-7, rtol=1e-5)
        assert not torch.allclose(logits[0, 3:], logits[1, 3:])


def test_weighted_cross_entropy_uses_each_heads_valid_count():
    ids = torch.tensor([[0, 1, 2, 0]])
    mask = torch.tensor([[True, True, True, False]])
    first = torch.tensor([[[0., 2., 0.], [0., 0., 1.], [900., 0., 0.], [900., 0., 0.]]])
    second = torch.tensor([[[0., 0., 3.], [900., 0., 0.], [900., 0., 0.], [900., 0., 0.]]])
    total, l1, l2 = objective(first, second, ids, mask, 0.5)
    expected_1 = (math.log1p(2 * math.exp(-2)) + math.log1p(2 * math.exp(-1))) / 2
    expected_2 = math.log1p(2 * math.exp(-3))
    assert l1.item() == pytest.approx(expected_1)
    assert l2.item() == pytest.approx(expected_2)
    assert total.item() == pytest.approx(expected_1 + 0.5 * expected_2)


@pytest.mark.parametrize("length, valid", [(1, 1), (2, 2), (4, 2), (4, 0)])
def test_empty_auxiliary_head_is_finite_and_has_zero_gradient(length, valid):
    ids = torch.arange(length).reshape(1, length)
    mask = torch.arange(length).reshape(1, length) < valid
    logits = torch.zeros(1, length, 5, requires_grad=True)
    aux = torch.ones(1, length, 5, requires_grad=True)
    total, primary, auxiliary = objective(logits, aux, ids, mask, 0.5)
    assert auxiliary.item() == 0
    assert total.item() == pytest.approx(math.log(5) if valid == 2 else 0)
    assert primary.item() == total.item()
    total.backward()
    assert aux.grad.abs().sum().item() == 0


def test_auxiliary_alone_reaches_backbone_and_second_head():
    model = tiny("mtp")
    ids = torch.tensor([[1, 6, 2, 7, 0]])
    mask = torch.ones_like(ids)
    shared = model.lm.transformer.h[0].attn.c_attn.weight
    primary, auxiliary = model(ids, mask)
    combined, l1, l2 = objective(primary, auxiliary, ids, mask, 0.5)
    main_grad, = torch.autograd.grad(l1, shared, retain_graph=True)
    aux_backbone, aux_projection = torch.autograd.grad(l2, (shared, model.aux.weight), retain_graph=True)
    combined_backbone, combined_projection = torch.autograd.grad(combined, (shared, model.aux.weight))
    assert all(grad.abs().sum().item() > 0 for grad in (main_grad, aux_backbone, aux_projection))
    torch.testing.assert_close(combined_backbone, main_grad + 0.5 * aux_backbone)
    torch.testing.assert_close(combined_projection, 0.5 * aux_projection)


def test_evaluation_uses_head_one_and_aggregates_over_valid_tokens():
    ntp = tiny("ntp")
    mtp = tiny("mtp")
    mtp.lm.load_state_dict(ntp.lm.state_dict())
    batches = [
        (torch.tensor([[1, 2, 3, 0]]), torch.tensor([[True, True, True, True]])),
        (torch.tensor([[7, 0, 0, 0]]), torch.tensor([[True, True, False, False]])),
    ]
    result = evaluate(ntp, batches, CPU, "fp32")
    assert result == evaluate(mtp, batches, CPU, "fp32")
    with torch.no_grad():
        scores = torch.cat([ntp(ids, mask)[0][0, :count] for (ids, mask), count in zip(batches, (3, 1))])
        labels = torch.tensor([2, 3, 0, 0])
        expected = F.cross_entropy(scores, labels).item()
        correct = (scores.argmax(-1) == labels).sum().item()
    assert result["valid_targets"] == 4
    assert result["correct"] == correct
    assert result["top1_accuracy"] == correct / 4
    assert result["cross_entropy"] == pytest.approx(expected)
    assert result["perplexity"] == pytest.approx(math.exp(expected))


@pytest.mark.parametrize("variant", ["ntp", "mtp"])
def test_checkpoint_round_trip_restores_logits_and_metadata(tmp_path, variant):
    model = tiny(variant).eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    mask = torch.ones_like(ids)
    metadata = {"seed": 417, "updates": 1}
    loss = objective(*model(ids, mask), ids, mask, 0.5)[0]
    loss.backward()
    torch.optim.SGD(model.parameters(), lr=0.05).step()
    model.save_checkpoint(tmp_path / "model.pt", metadata)
    loaded, restored = Predictor.load_checkpoint(tmp_path / "model.pt")
    assert restored == metadata
    assert loaded.variant == variant
    assert loaded.lm.lm_head.weight is loaded.lm.transformer.wte.weight
    for original, recovered in zip(model(ids, mask), loaded.eval()(ids, mask)):
        if original is None:
            assert recovered is None
        else:
            torch.testing.assert_close(original, recovered, atol=0, rtol=0)

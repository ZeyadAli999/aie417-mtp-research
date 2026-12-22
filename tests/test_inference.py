import pytest
import torch
from transformers import GenerationConfig, GPT2Config, GPT2LMHeadModel

from mtp.inference import greedy_tokens


@pytest.fixture
def model():
    torch.manual_seed(417)
    config = GPT2Config(vocab_size=31, n_positions=24, n_layer=2, n_head=2, n_embd=16,
                        bos_token_id=0, eos_token_id=None, pad_token_id=0)
    return GPT2LMHeadModel(config).eval()


@pytest.mark.parametrize("prompt,length", [([4], 1), ([7, 2, 8], 4), ([12, 7, 2, 8, 3], 10)])
def test_greedy_modes_match_reference(model, prompt, length):
    ids = torch.tensor([prompt])
    config = GenerationConfig(max_new_tokens=length, do_sample=False, use_cache=False, pad_token_id=0)
    reference = model.generate(ids, generation_config=config)[:, ids.shape[1]:]
    for mode in (False, True):
        actual = greedy_tokens(model, ids, length, use_cache=mode)
        assert torch.equal(actual, reference)


def test_cache_only_refeeds_the_latest_token_and_resets_per_request(model):
    prompt = torch.tensor([[4, 3, 2, 1]])
    seen = []

    def record(_, args, kwargs):
        seen.append((kwargs["input_ids"].shape[1], kwargs["past_key_values"] is not None))

    hook = model.register_forward_pre_hook(record, with_kwargs=True)
    first = greedy_tokens(model, prompt, 4, use_cache=True)
    assert seen == [(4, False), (1, True), (1, True), (1, True)]
    seen.clear()
    greedy_tokens(model, torch.tensor([[9, 0]]), 4, use_cache=False)
    assert seen == [(2, False), (3, False), (4, False), (5, False)]
    seen.clear()
    repeated = greedy_tokens(model, prompt, 4, use_cache=True)
    assert seen[0] == (4, False)
    assert torch.equal(repeated, first)
    hook.remove()


def test_cached_fp32_position_mask_and_next_token_match_full_prefix(model):
    prompt = torch.tensor([[4, 3, 2, 1]])
    suffix = torch.tensor([[7]])
    full = torch.cat((prompt, suffix), dim=1)
    with torch.inference_mode():
        cache = model(prompt, use_cache=True).past_key_values
        assert cache.get_seq_length() == 4
        observed = model(suffix, past_key_values=cache, use_cache=True, logits_to_keep=1).logits
        assert cache.get_seq_length() == 5
        explicit = model(suffix, past_key_values=model(prompt, use_cache=True).past_key_values,
                         attention_mask=torch.ones_like(full), position_ids=torch.tensor([[4]]),
                         use_cache=True, logits_to_keep=1).logits
        expected = model(full, use_cache=False, logits_to_keep=1).logits
    torch.testing.assert_close(observed, explicit)
    torch.testing.assert_close(observed, expected, rtol=1e-4, atol=1e-6)
    assert torch.equal(observed.argmax(dim=-1), expected.argmax(dim=-1))


def test_context_limit_is_checked_before_generation(model):
    with pytest.raises(ValueError, match="fit the model context"):
        greedy_tokens(model, torch.ones((1, 20), dtype=torch.long), 5, use_cache=True)


@pytest.mark.parametrize("cached", [False, True])
def test_benchmark_markers_preserve_greedy_tokens(model, cached):
    prompt = torch.tensor([[4, 3, 2, 1]])
    markers = []
    measured = greedy_tokens(model, prompt, 4, use_cache=cached, mark=markers.append)
    assert markers == ["start", "prefill_start", "prefill", "first", "end"]
    assert torch.equal(measured, greedy_tokens(model, prompt, 4, use_cache=cached))

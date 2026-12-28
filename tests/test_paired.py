"""experiments/paired: the block-by-block driver the measured runs used."""

import copy

import pytest
import torch
import transformers

import substill as ss
from experiments.paired.paired import narrow_decoder


def tiny_llama(layers=3):
    torch.manual_seed(17)
    config = transformers.LlamaConfig(
        vocab_size=100,
        hidden_size=32,
        intermediate_size=96,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=layers,
    )
    return transformers.LlamaForCausalLM(config).eval()


def energy(model, batches, keep):
    mlps = [b.mlp for b in model.model.layers]
    with torch.no_grad(), ss.GramRecorder([m.down_proj for m in mlps]) as rec:
        for b in batches:
            model.model(b, use_cache=False)
    return [
        ss.energy_units(g, m.down_proj.weight, keep) for g, m in zip(rec.gram, mlps, strict=True)
    ]


@pytest.mark.parametrize(("beta", "alpha"), [(0.0, 0.0), (0.25, 0.125)])
def test_both_replays_match_ordinary_forwards(beta, alpha):
    model = tiny_llama()
    batches = list(torch.randint(100, (3, 2, 16)))
    with torch.no_grad():
        dense = model.model(batches[0], use_cache=False).last_hidden_state
    units = energy(model, batches, 48)
    teacher, student = narrow_decoder(model, batches, units, ridge=0.01, beta=beta, alpha=alpha)
    assert all(b.mlp.down_proj.in_features == 48 for b in model.model.layers)
    with torch.no_grad():
        narrowed = model.model(batches[0], use_cache=False).last_hidden_state
    torch.testing.assert_close(teacher, dense)
    torch.testing.assert_close(student, narrowed)
    assert not torch.allclose(student, dense)


def test_keeping_every_unit_with_the_local_target_changes_nothing():
    model = tiny_llama()
    expected = copy.deepcopy(model)
    batches = list(torch.randint(100, (2, 2, 16)))
    units = [torch.arange(96)] * 3
    narrow_decoder(model, batches, units, ridge=0.01, beta=0.0, alpha=0.0)
    with torch.no_grad():
        a = model.model(batches[0], use_cache=False).last_hidden_state
        b = expected.model(batches[0], use_cache=False).last_hidden_state
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


def test_refuses_a_scaled_mlp_write():
    model = tiny_llama(layers=1)
    block = model.model.layers[0]
    forward = block.mlp.forward
    block.mlp.forward = lambda x: 2 * forward(x)
    batches = [torch.randint(100, (2, 16))]
    with pytest.raises(ValueError, match="additive"):
        narrow_decoder(model, batches, [torch.arange(48)], ridge=0.01, beta=0.0, alpha=0.0)
    assert block.mlp.down_proj.in_features == 96


def test_the_library_option_reproduces_the_measured_driver():
    # shrink_mlps(refit="paired") must compute what experiments/paired measured.
    # Width 96 at keep 0.5 rounds to 64 units in blocks of 32.
    model = tiny_llama()
    measured = copy.deepcopy(model)
    batches = list(torch.randint(100, (3, 2, 16)))
    ss.shrink_mlps(model, [{"input_ids": b} for b in batches], 0.5, refit="paired")
    narrow_decoder(
        measured, batches, energy(measured, batches, 64), ridge=0.01, beta=0.25, alpha=0.125
    )
    for a, b in zip(model.model.layers, measured.model.layers, strict=True):
        assert torch.equal(a.mlp.gate_proj.weight, b.mlp.gate_proj.weight)
        torch.testing.assert_close(a.mlp.down_proj.weight, b.mlp.down_proj.weight)

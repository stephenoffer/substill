"""experiments/paired: the outside review's paired writer solver and the block-by-block driver."""

import copy
import math

import pytest
import torch
import transformers

import substill as ss
from experiments.paired.paired import narrow_decoder, refit_paired_writer


def test_paired_matches_weighted_augmented_qr_and_does_not_mutate():
    rng = torch.Generator().manual_seed(105)
    z, y, w = [
        torch.randn(*s, generator=rng, dtype=torch.float64) for s in [(6, 4, 7), (6, 4, 3), (3, 7)]
    ]
    z[..., 5] = z[..., 6]
    scale = torch.rand(6, 4, 1, generator=rng).sqrt()
    z, y = z * scale, y * scale
    w.requires_grad_(True)
    original = w.detach().clone()
    result = refit_paired_writer(w, zip(z.split(2), y.split(2), strict=True), ridge=0.04)
    reg = (0.04 * z.square().sum() / 7).sqrt()
    design = torch.cat((z.flatten(0, 1), reg * torch.eye(7, dtype=w.dtype)))
    target = torch.cat((y.flatten(0, 1), reg * w.T))
    expected = torch.linalg.lstsq(design, target, driver="gels").solution.T
    torch.testing.assert_close(result, expected, rtol=1e-10, atol=1e-10)
    assert torch.equal(w, original)
    assert not result.requires_grad


def test_paired_reduces_to_the_energy_refit_on_original_inputs():
    x = torch.randn(50, 5, dtype=torch.double)
    w = torch.randn(4, 5, dtype=torch.double)
    units = torch.tensor([3, 0, 1])
    fit = refit_paired_writer(w[:, units], [(x[:, units], x @ w.T)])
    torch.testing.assert_close(fit, ss.refit_writer(x.T @ x, w, units))


def test_exact_prefix_compensation_with_fixed_bias():
    x = torch.eye(4, dtype=torch.double)
    w = torch.arange(12, dtype=torch.double).reshape(3, 4)
    bias = torch.tensor([5.0, -2.0, 10.0])
    skip = 2 * x[:, :3]
    target = x @ w.T + bias
    fit = refit_paired_writer(w, [(x, target - skip - bias)], ridge=0.01)
    torch.testing.assert_close(x @ fit.T + bias + skip, target + (0.01 / 1.01) * skip)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_returned_weight_never_raises_the_objective_after_the_cast(dtype):
    g = torch.Generator().manual_seed(8)
    w = torch.randn(5, 12, generator=g).to(dtype)
    zero = refit_paired_writer(w, [(torch.zeros(2, 12), torch.ones(2, 5))])
    assert zero.data_ptr() != w.data_ptr() and torch.equal(zero, w)
    for size in (1e-3, 1.0):
        z = torch.randn(80, 12, generator=g).double()
        y = z @ w.double().T + size * torch.randn(80, 5, generator=g)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            new = refit_paired_writer(w, [(z, y)])
        assert new.dtype == dtype
        reg = 0.01 * z.square().sum() / 12
        loss = (z @ new.double().T - y).square().sum() + reg * (new.double() - w).square().sum()
        assert loss <= (z @ w.double().T - y).square().sum() + 1e-12


@pytest.mark.parametrize(
    "pairs",
    [
        [],
        [(torch.empty(0, 2), torch.empty(0, 2))],
        [(torch.ones(1, 2, 2), torch.ones(2, 2))],
        [(torch.eye(2), torch.eye(2).long())],
        [(torch.eye(2), torch.eye(2) * torch.nan)],
        [(torch.eye(2), torch.ones(2, 3))],
    ],
)
def test_invalid_pairs(pairs):
    with pytest.raises(ValueError):
        refit_paired_writer(torch.eye(2), pairs)


@pytest.mark.parametrize("ridge", [math.nan, math.inf, -1.0, 0.0])
def test_invalid_ridge(ridge):
    with pytest.raises(ValueError, match="ridge"):
        refit_paired_writer(torch.eye(2), [(torch.eye(2), torch.eye(2))], ridge=ridge)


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

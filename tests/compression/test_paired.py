"""The paired refit: its solver, and shrink_mlps(refit="paired")."""

import copy
import math

import pytest
import torch
from torch import nn

import substill as ss
from substill import shrink_mlps

transformers = pytest.importorskip("transformers")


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
    result = ss.refit_paired_writer(w, zip(z.split(2), y.split(2), strict=True), ridge=0.04)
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
    fit = ss.refit_paired_writer(w[:, units], [(x[:, units], x @ w.T)])
    torch.testing.assert_close(fit, ss.refit_writer(x.T @ x, w, units))


def test_exact_prefix_compensation_with_fixed_bias():
    x = torch.eye(4, dtype=torch.double)
    w = torch.arange(12, dtype=torch.double).reshape(3, 4)
    bias = torch.tensor([5.0, -2.0, 10.0])
    skip = 2 * x[:, :3]
    target = x @ w.T + bias
    fit = ss.refit_paired_writer(w, [(x, target - skip - bias)], ridge=0.01)
    torch.testing.assert_close(x @ fit.T + bias + skip, target + (0.01 / 1.01) * skip)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_returned_weight_never_raises_the_objective_after_the_cast(dtype):
    g = torch.Generator().manual_seed(8)
    w = torch.randn(5, 12, generator=g).to(dtype)
    zero = ss.refit_paired_writer(w, [(torch.zeros(2, 12), torch.ones(2, 5))])
    assert zero.data_ptr() != w.data_ptr() and torch.equal(zero, w)
    for size in (1e-3, 1.0):
        z = torch.randn(80, 12, generator=g).double()
        y = z @ w.double().T + size * torch.randn(80, 5, generator=g)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            new = ss.refit_paired_writer(w, [(z, y)])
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
        ss.refit_paired_writer(torch.eye(2), pairs)


@pytest.mark.parametrize("ridge", [math.nan, math.inf, -1.0, 0.0])
def test_invalid_ridge(ridge):
    with pytest.raises(ValueError, match="ridge"):
        ss.refit_paired_writer(torch.eye(2), [(torch.eye(2), torch.eye(2))], ridge=ridge)


def tiny_llama(layers=2, seed=0):
    torch.manual_seed(seed)
    cfg = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=128,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    return transformers.LlamaForCausalLM(cfg).eval()


def batches(n=3, seq=16, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [{"input_ids": torch.randint(0, 64, (2, seq), generator=g)} for _ in range(n)]


def test_paired_shrink_narrows_reports_and_reloads(tmp_path):
    model, calib = tiny_llama(), batches()
    before = copy.deepcopy(model)
    report = shrink_mlps(model, calib, 0.5, refit="paired")
    assert (report.kind, report.select, report.refit) == ("language", "energy", "paired")
    assert set(report.widths.values()) == {(128, 64)}
    assert model.config.intermediate_size == 64
    # Same units as the independent refit, different writers.
    independent = copy.deepcopy(before)
    shrink_mlps(independent, calib, 0.5)
    for a, b in zip(model.model.layers, independent.model.layers, strict=True):
        assert torch.equal(a.mlp.up_proj.weight, b.mlp.up_proj.weight)
        assert not torch.allclose(a.mlp.down_proj.weight, b.mlp.down_proj.weight)
    model.save_pretrained(tmp_path)
    again = transformers.LlamaForCausalLM.from_pretrained(tmp_path).eval()
    ids = calib[0]["input_ids"]
    with torch.no_grad():
        torch.testing.assert_close(again(ids).logits, model(ids).logits)


def test_paired_shrink_leaves_padding_out():
    model, calib = tiny_llama(), batches(seq=12)
    trimmed = copy.deepcopy(model)
    padded = []
    for b in calib:
        ids = b["input_ids"].clone()
        ids[:, 8:] = 3  # right padding: causal attention keeps it out of the real tokens
        mask = torch.ones_like(ids)
        mask[:, 8:] = 0
        padded.append({"input_ids": ids, "attention_mask": mask})
    shrink_mlps(model, padded, 0.5, refit="paired")
    shrink_mlps(trimmed, [{"input_ids": b["input_ids"][:, :8]} for b in calib], 0.5, refit="paired")
    for a, b in zip(model.model.layers, trimmed.model.layers, strict=True):
        assert torch.equal(a.mlp.up_proj.weight, b.mlp.up_proj.weight)
        torch.testing.assert_close(a.mlp.down_proj.weight, b.mlp.down_proj.weight)


def test_paired_keep_everything_changes_nothing():
    model = tiny_llama()
    expected = copy.deepcopy(model)
    report = shrink_mlps(model, batches(), 1.0, refit="paired")
    assert report.widths == {}
    for a, b in zip(model.parameters(), expected.parameters(), strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("bad", [{"refit": "joint"}, {"refit": "paired", "select": "swaps"}])
def test_paired_invalid_options(bad):
    with pytest.raises(ValueError, match="refit"):
        shrink_mlps(tiny_llama(), batches(), 0.5, **bad)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(8, 64), nn.Linear(64, 8)

    def forward(self, x):
        return x + self.fc2(torch.relu(self.fc1(x)))


def test_paired_needs_decoder_blocks_and_says_so_before_calibrating():
    def unexpected(model, batch):
        pytest.fail("the structure is checked before calibration")

    with pytest.raises(ValueError, match="post_attention_layernorm"):
        shrink_mlps(Block(), [torch.randn(4, 8)], 0.5, refit="paired", forward=unexpected)


def test_paired_refuses_a_scaled_write_and_changes_nothing():
    model = tiny_llama()
    for layer in model.model.layers:
        forward = layer.mlp.forward
        layer.mlp.forward = lambda x, f=forward: 2 * f(x)
    expected = [p.clone() for p in model.parameters()]
    with pytest.raises(ValueError, match="unscaled"):
        shrink_mlps(model, batches(), 0.5, refit="paired")
    for a, b in zip(model.parameters(), expected, strict=True):
        assert torch.equal(a, b)
    assert model.model.layers[0].mlp.down_proj.in_features == 128


def test_paired_restores_the_cache_setting():
    model = tiny_llama()
    model.config.use_cache = True
    shrink_mlps(model, batches(), 0.5, refit="paired")
    assert model.config.use_cache is True

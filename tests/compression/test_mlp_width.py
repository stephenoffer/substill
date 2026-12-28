"""Energy-ranked MLP narrowing with a refitted down-projection."""

import pytest
import torch
from torch import nn

from substill.compression.mlp_width import GramRecorder, energy_units, narrow_mlp, refit_writer


class Gated(nn.Module):
    def __init__(self, d=8, n=24):
        super().__init__()
        self.gate_proj = nn.Linear(d, n, bias=False)
        self.up_proj = nn.Linear(d, n, bias=False)
        self.down_proj = nn.Linear(n, d, bias=False)

    def forward(self, x):
        return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class Plain(nn.Module):
    def __init__(self, d=8, n=24):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(d, n), nn.Linear(n, d)

    def forward(self, x):
        return self.fc2(nn.functional.gelu(self.fc1(x)))


@pytest.mark.parametrize("cls", [Gated, Plain])
def test_refit_is_the_least_squares_writer_and_beats_keeping_columns(cls):
    torch.manual_seed(0)
    mlp = cls().double()
    x = torch.randn(4000, 8, dtype=torch.double)
    writer = mlp.down_proj if cls is Gated else mlp.fc2
    with GramRecorder([writer]) as rec:
        y = mlp(x)
    acts = []
    h = writer.register_forward_pre_hook(lambda _m, a: acts.append(a[0]))
    mlp(x)
    h.remove()
    a = acts[0]
    torch.testing.assert_close(rec.gram[0], a.T @ a)
    units = energy_units(rec.gram[0], writer.weight, 12)
    W = writer.weight.detach()
    # ridge 0 is ordinary least squares from the kept activations to the full writer output
    want = torch.linalg.lstsq(a[:, units], a @ W.T).solution.T
    torch.testing.assert_close(refit_writer(rec.gram[0], W, units, ridge=0.0), want)

    plain = cls().double()
    plain.load_state_dict(mlp.state_dict())
    narrow_mlp(plain, units)
    refit = cls().double()
    refit.load_state_dict(mlp.state_dict())
    narrow_mlp(refit, units, refit_writer(rec.gram[0], W, units))
    err = {k: (m(x) - y).square().mean() for k, m in (("plain", plain), ("refit", refit))}
    # W[:, S] is a feasible point of the ridge objective, so on the calibration data the refit
    # can never do worse than keeping the columns.
    assert err["refit"] < err["plain"], err
    assert refit(x).shape == y.shape


def test_energy_keeps_the_units_that_write_the_most():
    gram = torch.diag(torch.tensor([1.0, 9.0, 4.0, 1.0], dtype=torch.double))
    writer = torch.tensor([[1.0, 1.0, 1.0, 3.0]])
    # energies 1, 9, 4, 9: units 1 and 3 tie for first
    assert energy_units(gram, writer, 2).tolist() == [1, 3]
    with pytest.raises(ValueError):
        energy_units(gram, writer, 0)


def test_keeping_every_unit_with_no_ridge_reproduces_the_mlp():
    torch.manual_seed(1)
    mlp = Gated().double()
    x = torch.randn(500, 8, dtype=torch.double)
    with GramRecorder([mlp.down_proj]) as rec:
        y = mlp(x)
    units = torch.arange(24)
    narrow_mlp(mlp, units, refit_writer(rec.gram[0], mlp.down_proj.weight, units, ridge=0.0))
    torch.testing.assert_close(mlp(x), y)


def test_recording_with_grad_enabled_keeps_no_autograd_graph():
    # Calibration loops often forget torch.no_grad(); accumulating a graph per batch would
    # hold every batch's activations alive.
    mlp = Gated()
    with GramRecorder([mlp.down_proj]) as rec:
        for _ in range(3):
            mlp(torch.randn(16, 8))
    assert rec.gram[0].grad_fn is None and not rec.gram[0].requires_grad
    assert rec.count[0] == 48


def test_a_narrowed_hf_model_round_trips_through_save_pretrained(tmp_path):
    """The documented recipe (narrow every MLP, then set config.intermediate_size) reloads."""
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=32,
    )
    model = transformers.LlamaForCausalLM(cfg).eval()
    x = torch.randint(0, 64, (2, 12))
    mlps = [layer.mlp for layer in model.model.layers]
    with GramRecorder([m.down_proj for m in mlps]) as rec:
        model(x)
    for m, gram in zip(mlps, rec.gram, strict=True):
        keep = energy_units(gram, m.down_proj.weight, 32)
        narrow_mlp(m, keep, writer_weight=refit_writer(gram, m.down_proj.weight, keep))
    assert all(m.intermediate_size == 32 for m in mlps)
    model.config.intermediate_size = 32
    model.save_pretrained(tmp_path)
    back = transformers.AutoModelForCausalLM.from_pretrained(tmp_path).eval()
    with torch.no_grad():
        assert torch.equal(model(x).logits, back(x).logits)


class Fused(nn.Module):
    """Phi-3's layout: one gate_up_proj whose first half of rows are gates, second half ups."""

    def __init__(self, d=8, n=24):
        super().__init__()
        self.gate_up_proj = nn.Linear(d, 2 * n, bias=False)
        self.down_proj = nn.Linear(n, d, bias=False)

    def forward(self, x):
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(nn.functional.silu(gate) * up)


def test_fused_gate_up_narrows_exactly_like_separate_gate_and_up():
    torch.manual_seed(0)
    fused = Fused().double()
    split = Gated().double()
    with torch.no_grad():
        split.gate_proj.weight.copy_(fused.gate_up_proj.weight[:24])
        split.up_proj.weight.copy_(fused.gate_up_proj.weight[24:])
        split.down_proj.weight.copy_(fused.down_proj.weight)
    x = torch.randn(300, 8, dtype=torch.double)
    with GramRecorder([fused.down_proj, split.down_proj]) as rec:
        fused(x), split(x)
    torch.testing.assert_close(rec.gram[0], rec.gram[1])
    units = energy_units(rec.gram[0], fused.down_proj.weight, 10)
    narrow_mlp(fused, units, refit_writer(rec.gram[0], fused.down_proj.weight, units))
    narrow_mlp(split, units, refit_writer(rec.gram[1], split.down_proj.weight, units))
    assert fused.gate_up_proj.out_features == 20
    torch.testing.assert_close(fused(x), split(x))


def test_a_narrowed_phi3_round_trips_through_save_pretrained(tmp_path):
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.Phi3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=32,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    model = transformers.Phi3ForCausalLM(cfg).eval()
    x = torch.randint(0, 64, (2, 12))
    mlps = [layer.mlp for layer in model.model.layers]
    with GramRecorder([m.down_proj for m in mlps]) as rec:
        model(x)
    for m, gram in zip(mlps, rec.gram, strict=True):
        keep = energy_units(gram, m.down_proj.weight, 32)
        narrow_mlp(m, keep, writer_weight=refit_writer(gram, m.down_proj.weight, keep))
    model.config.intermediate_size = 32
    model.save_pretrained(tmp_path)
    back = transformers.AutoModelForCausalLM.from_pretrained(tmp_path).eval()
    with torch.no_grad():
        assert torch.equal(model(x).logits, back(x).logits)


# From the paired-refit review (d5811280): each failed on the code before it.


@pytest.mark.parametrize("ridge", [float("nan"), float("inf"), -1.0])
def test_invalid_ridge(ridge):
    with pytest.raises(ValueError, match="ridge"):
        refit_writer(torch.eye(2), torch.eye(2), torch.arange(2), ridge)


def test_zero_ridge_preserves_the_unobserved_component():
    # Two duplicate inputs make the kept block singular; ridge 0 must still solve, keeping the
    # prior where the data say nothing.
    x = torch.tensor([[1.0, 1.0, 2.0]], dtype=torch.double)
    w = torch.tensor([[2.0, 4.0, 3.0]], dtype=torch.double)
    gram = x.T @ x
    fit = refit_writer(gram, w, torch.arange(2), 0)
    torch.testing.assert_close(fit, torch.tensor([[5.0, 7.0]], dtype=w.dtype))
    torch.testing.assert_close(refit_writer(gram, w, torch.arange(3), 0), w)


@pytest.mark.parametrize("dtype", [torch.bool, torch.uint8])
def test_masks_rejected_before_mutation(dtype):
    m = nn.Module()
    m.fc1, m.fc2 = nn.Linear(4, 2), nn.Linear(2, 4)
    old = m.fc1
    units = torch.tensor([1, 0], dtype=dtype)
    with pytest.raises(ValueError):
        narrow_mlp(m, units)
    assert m.fc1 is old
    with pytest.raises(ValueError):
        refit_writer(torch.eye(2), m.fc2.weight, units)


@pytest.mark.parametrize("dtype", [torch.int8, torch.int16, torch.int32, torch.long])
def test_signed_indices_do_not_overflow_on_fused_projection(dtype):
    m = nn.Module()
    m.gate_up_proj, m.down_proj = nn.Linear(2, 260), nn.Linear(130, 2)
    units = torch.tensor([5, 0], dtype=dtype)
    original = m.gate_up_proj.weight
    w = refit_writer(torch.eye(130), m.down_proj.weight, units)
    narrow_mlp(m, units, w)
    torch.testing.assert_close(m.gate_up_proj.weight, original[[5, 0, 135, 130]])


def test_recorder_reentry_and_failed_registration_do_not_leak():
    m = nn.Linear(2, 3)
    rec = GramRecorder([m])
    with rec:
        with pytest.raises(RuntimeError), rec:
            pass
        m(torch.ones(4, 2))
    with rec:
        m(torch.ones(3, 2))
    m(torch.ones(10, 2))
    assert rec.count == [7]
    broken = GramRecorder([m, None])
    with pytest.raises(AttributeError), broken:
        pass
    m(torch.ones(2, 2))
    assert broken.count == [0, 0]


def test_recorder_keeps_float_products_under_autocast():
    layer = nn.Linear(5, 2)
    x = torch.randn(27, 5, generator=torch.Generator().manual_seed(71))
    with GramRecorder([layer]) as rec, torch.autocast("cpu", dtype=torch.bfloat16):
        layer(x)
    torch.testing.assert_close(rec.gram[0], (x.T @ x).double(), rtol=0, atol=0)


def test_refuse_nonfinite_writer_or_energy():
    w = torch.eye(2)
    w[0, 0] = torch.nan
    with pytest.raises(ValueError, match="finite"):
        energy_units(torch.eye(2), w, 1)
    with pytest.raises(ValueError, match="finite"):
        refit_writer(torch.eye(2), w, torch.arange(1))
    with pytest.raises(ValueError, match="finite"):
        energy_units(w, torch.eye(2), 1)

"""AWQ-style quantization replaces linears and preserves rough accuracy."""

from __future__ import annotations

import copy
import warnings

import pytest
import torch
import torch.nn as nn

from substill.compression.quantization import (
    QuantizedLinear,
    quantize_student,
)


def test_quantize_student_replaces_linears():
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(16, 16, bias=False)
            self.l2 = nn.Linear(16, 8, bias=True)

        def forward(self, x):
            return self.l2(self.l1(x))

    m = Tiny()
    x = torch.randn(4, 16)
    y_before = m(x)
    report = quantize_student(m, profile=None, bits=4, group_size=8)
    assert report.replaced == 2
    assert isinstance(m.l1, QuantizedLinear)
    assert isinstance(m.l2, QuantizedLinear)
    y_after = m(x)
    # Quantization error should be small relative to the output norm.
    rel = float((y_before - y_after).norm().item()) / float(y_before.norm().item() + 1e-8)
    assert rel < 0.3


def test_quantized_linear_bias_preserved():
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.l = nn.Linear(4, 4, bias=True)

        def forward(self, x):
            return self.l(x)

    m = Tiny()
    b_before = m.l.bias.detach().clone()
    quantize_student(m, profile=None, bits=4, group_size=4)
    assert torch.allclose(m.l.bias.detach(), b_before, atol=1e-6)


def test_quantized_bf16_model_with_biases_runs():
    """The bias used to stay fp32 while x and W were bf16, and F.linear refused."""
    m = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 8)).to(torch.bfloat16)
    x = torch.randn(4, 16, dtype=torch.bfloat16)
    y_before = m(x).float()
    report = quantize_student(m, profile=None, bits=8, group_size=8)
    assert report.replaced == 2 and report.skipped == []
    y_after = m(x)
    assert y_after.dtype == torch.bfloat16
    rel = float((y_before - y_after.float()).norm() / y_before.norm())
    assert rel < 0.1


def test_qad_finetune_accepts_tuple_batches():
    from substill.compression.quantization import qad_finetune

    teacher = nn.Sequential(nn.Linear(8, 8))
    student = nn.Sequential(nn.Linear(8, 8))
    quantize_student(student, profile=None, bits=8, group_size=8)
    loader = [(torch.randn(4, 8),)] * 3
    out = qad_finetune(student, teacher, loader, steps=2, device="cpu")
    assert out["steps"] == 2


def test_linears_read_through_weight_by_their_parent_are_left_alone():
    """nn.MultiheadAttention passes `out_proj.weight` to its kernel, and an encoder layer's
    inference fast path reads `linear1/2.weight`; a QuantizedLinear has no `.weight`, so
    replacing them broke the forward (torchvision's ViT included)."""

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = nn.MultiheadAttention(16, 2, batch_first=True)
            self.fc = nn.Linear(16, 16)

        def forward(self, x):
            return self.fc(self.attn(x, x, x)[0])

    x = torch.randn(2, 5, 16)
    m = Block()
    report = quantize_student(m, bits=8, group_size=8)
    assert isinstance(m.fc, QuantizedLinear) and report.replaced == 1
    assert type(m.attn.out_proj) is nn.modules.linear.NonDynamicallyQuantizableLinear
    assert report.skipped == ["attn.out_proj (MultiheadAttention reads its .weight directly)"]
    m(x)

    enc = nn.TransformerEncoderLayer(16, 2, 32, dropout=0.0, batch_first=True).eval()
    report = quantize_student(nn.Sequential(enc), bits=8, group_size=8)
    assert sorted(s.split(" ")[0] for s in report.skipped) == [
        "0.linear1",
        "0.linear2",
        "0.self_attn.out_proj",
    ]
    with torch.no_grad():
        enc(x)  # the fast path


def test_a_layer_that_cannot_be_copied_warns_and_is_listed():
    """An uninitialized lazy layer cannot be quantized; it is skipped, and says so."""
    m = nn.Sequential(nn.LazyLinear(8), nn.Linear(8, 8))
    with pytest.warns(RuntimeWarning, match=r"left 0 \(ValueError"):
        report = quantize_student(m, bits=8, group_size=8)
    assert report.replaced == 1 and isinstance(m[1], QuantizedLinear)
    assert len(report.skipped) == 1 and report.skipped[0].startswith("0 (ValueError")


def test_unexpected_errors_are_not_swallowed(monkeypatch):
    import substill.compression.quantization as q

    def broken(*args, **kwargs):
        raise TypeError("a bug, not an unquantizable layer")

    monkeypatch.setattr(q, "_replace_linear", broken)
    with pytest.raises(TypeError, match="a bug"):
        quantize_student(nn.Sequential(nn.Linear(8, 8)), bits=8, group_size=8)


def test_default_scheme_is_minmax_without_a_warning_and_awq_matches_it():
    torch.manual_seed(0)
    base = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 8))
    x = torch.randn(4, 16)
    plain, awq = copy.deepcopy(base), copy.deepcopy(base)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quantize_student(plain, bits=4, group_size=8)
    with pytest.warns(RuntimeWarning, match="AWQ"):
        quantize_student(awq, scheme="awq", bits=4, group_size=8)
    assert torch.equal(plain(x), awq(x))


def test_grouped_fake_quant_matches_the_per_group_loop():
    """A width the group size divides is fake-quantized as one (rows, groups, size) view;
    any other width takes the per-group loop. On the same groups the two must agree exactly,
    in values and in gradients."""
    from substill.compression.quantization import _group_fake_quant

    torch.manual_seed(0)
    W = torch.randn(24, 40, requires_grad=True)
    whole = _group_fake_quant(W[:, :36], 4, 12)  # 3 whole groups: one view
    loop = _group_fake_quant(W, 4, 12)[:, :36]  # 40 = 3 * 12 + 4: the loop
    assert torch.equal(whole, loop)
    g = torch.randn(24, 36)
    (gw,) = torch.autograd.grad((whole * g).sum(), W)
    (gl,) = torch.autograd.grad((loop * g).sum(), W)
    assert torch.equal(gw, gl)

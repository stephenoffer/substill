"""Review fixes in RRNorm."""

from __future__ import annotations

import pytest
import torch

from substill.util.rr_norm import RRNorm


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("center", [False, True])
def test_rr_norm_does_not_overflow_in_half_precision(dtype, center):
    """x.pow(2) in fp16 overflows above an RMS of about 256, and the output was all zeros."""
    d = 16
    g = torch.Generator().manual_seed(0)
    x32 = 1000 * torch.randn(3, d, generator=g)
    norm = RRNorm(d, init_scale=1.5, center=center)
    with torch.no_grad():
        norm.q.copy_(torch.linalg.qr(torch.randn(d, d, generator=g))[0])
    want = norm(x32)
    got = norm.to(dtype)(x32.to(dtype))
    assert got.dtype == dtype
    assert torch.allclose(got.float(), want, atol=0.05, rtol=0.02), (got.float() - want).abs().max()


def test_rr_norm_float32_output_is_unchanged():
    d = 8
    g = torch.Generator().manual_seed(1)
    x = 5 * torch.randn(2, 4, d, generator=g)
    norm = RRNorm(d, init_scale=0.7)
    want = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + norm.eps) * norm.scale @ norm.q
    assert torch.equal(norm(x), want)

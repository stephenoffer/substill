"""Review fixes in the Stiefel optimizer."""

from __future__ import annotations

import pytest
import torch

from substill.training.stiefel_optim import _cayley_step, _project_tangent


@pytest.mark.parametrize(("n", "k"), [(64, 16), (16, 16)])
def test_cayley_step_moves_lr_times_the_tangent_in_both_parts(n, k):
    """W = M U^T - U M^T gives W U = 2 U Omega + U_perp K: the vertical part moved twice as
    far, and a square parameter (RRNorm's Q, all vertical) at twice the learning rate."""
    g = torch.Generator().manual_seed(0)
    U = torch.linalg.qr(torch.randn(n, k, generator=g, dtype=torch.float64))[0]
    M = _project_tangent(torch.randn(n, k, generator=g, dtype=torch.float64), U)
    lr = 1e-6
    step = (U - _cayley_step(U, M, lr)) / lr  # to first order in lr

    vertical = (U.T @ step).norm() / (U.T @ M).norm()
    assert float(vertical) == pytest.approx(1.0, rel=1e-4)
    if n > k:
        perp = torch.eye(n, dtype=U.dtype) - U @ U.T
        horizontal = (perp @ step).norm() / (perp @ M).norm()
        assert float(horizontal) == pytest.approx(1.0, rel=1e-4)
    assert torch.allclose(step, M, atol=1e-4)


@pytest.mark.parametrize(("n", "k"), [(64, 16), (16, 16)])
def test_cayley_step_stays_on_the_manifold_at_a_large_step(n, k):
    g = torch.Generator().manual_seed(1)
    U = torch.linalg.qr(torch.randn(n, k, generator=g, dtype=torch.float64))[0]
    M = _project_tangent(torch.randn(n, k, generator=g, dtype=torch.float64), U)
    U_new = _cayley_step(U, M, 0.5)
    assert torch.allclose(U_new.T @ U_new, torch.eye(k, dtype=U.dtype), atol=1e-10)

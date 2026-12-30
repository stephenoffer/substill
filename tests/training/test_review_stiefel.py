"""Review fixes in the Stiefel optimizer."""

from __future__ import annotations

import pytest
import torch

from substill.training.stiefel_optim import _cayley_step, _project_tangent, stiefel_param_groups


class _Broken(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.U = torch.nn.Parameter(torch.eye(4))

    def stiefel_parameters(self):
        raise RuntimeError("cannot list the bases")


def test_stiefel_param_groups_lets_an_error_in_stiefel_parameters_propagate():
    """It was swallowed, and the module's bases silently trained under AdamW, off the manifold."""
    with pytest.raises(RuntimeError, match="cannot list the bases"):
        stiefel_param_groups(_Broken(), base_lr=1e-3)


def test_stiefel_param_groups_ignores_a_non_callable_attribute_of_that_name():
    m = torch.nn.Linear(3, 3)
    m.stiefel_parameters = None
    (group,) = stiefel_param_groups(m, base_lr=1e-3)
    assert not group["stiefel"] and len(group["params"]) == 2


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

"""Review fixes in the KD and subspace losses."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from substill.losses.procrustes import _inv_sqrt_via_eigh, procrustes_distance


def _unit_rows(N, k, seed):
    g = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(N, k, generator=g), dim=-1)


def _fully_whitened(Z, eps=1e-5):
    """The whitening before the fix: each side by its own sample second moment."""
    return Z @ _inv_sqrt_via_eigh(Z.T @ Z / (Z.shape[0] - 1), eps)


@pytest.mark.parametrize("N", [8, 32, 64])
def test_whitened_procrustes_does_not_collapse_when_tokens_are_few(N):
    """With N <= k real tokens, whitening each side by its own second moment made both Grams
    (N - 1) I, so some rotation matched any two inputs: the loss and its gradient were ~0."""
    k = 64
    Zs, Zt = _unit_rows(N, k, 0).requires_grad_(), _unit_rows(N, k, 1)
    loss = procrustes_distance(Zs, Zt)
    # At N <= k the whitening is a scale normalization only: unit rows give unwhitened Procrustes.
    assert float(loss) == pytest.approx(float(procrustes_distance(Zs, Zt, whiten=False)), rel=1e-4)
    assert float(loss) > 0.01
    loss.backward()
    assert Zs.grad.norm() > 1e-2


def test_whitened_procrustes_is_unchanged_with_many_tokens():
    k, N = 64, 4096
    Zs, Zt = _unit_rows(N, k, 0), _unit_rows(N, k, 1)
    old = procrustes_distance(_fully_whitened(Zs), _fully_whitened(Zt), whiten=False)
    assert float(procrustes_distance(Zs, Zt)) == pytest.approx(float(old), rel=1e-3)


def test_whitened_procrustes_stays_rotation_invariant():
    k, N = 16, 40  # between the two regimes: partly shrunk
    Zs, Zt = _unit_rows(N, k, 0), _unit_rows(N, k, 1)
    R = torch.linalg.qr(torch.randn(k, k, generator=torch.Generator().manual_seed(2)))[0]
    base = procrustes_distance(Zs, Zt)
    assert float(procrustes_distance(Zs @ R, Zt)) == pytest.approx(float(base), abs=1e-5)
    assert float(procrustes_distance(Zs, Zt @ R)) == pytest.approx(float(base), abs=1e-5)

"""Tests for circuit-preserving init (CPSD Phase 2-CPI): OV circuit + block-diag basis."""

import torch
from torch import Tensor


# Measurement helper kept with the tests that use it (no library code calls it).
@torch.no_grad()
def ov_circuit_residual(
    W_O: Tensor,
    W_V: Tensor,
    V_v: Tensor,
    V_o: Tensor | None = None,
) -> float:
    """Relative Frobenius error of the OV operator under (V_v, V_o) absorption.

    The teacher OV operator is ``M = W_O @ W_V``. Under absorption it becomes
    ``M' = W_O V_o V_o^T  ·  V_v V_v^T W_V``. With the **shared** basis
    (``V_o = V_v``) this is ``W_O P W_V`` with ``P = V V^T`` (one projector); with
    independent bases the two projectors do not cancel. Returns ``||M - M'|| / ||M||``.

    Shapes: ``W_O (d, d_h)``, ``W_V (d_h, d)``, ``V_v (d_h, k)``, ``V_o (d, ?)`` —
    for the value circuit ``V_o`` lives in the same ``d_h`` value space as ``V_v``
    (the head/value space), so pass ``V_o`` with first dim ``d_h``; default
    ``V_o = V_v`` (shared).
    """
    if V_o is None:
        V_o = V_v
    M = W_O @ W_V  # (d, d)
    P_v = V_v @ V_v.T  # (d_h, d_h)
    P_o = V_o @ V_o.T  # (d_h, d_h)
    M_approx = (W_O @ P_o) @ (P_v @ W_V)
    return float((M - M_approx).norm() / M.norm().clamp_min(1e-9))


def test_shared_basis_preserves_ov_circuit_better_than_disjoint():
    # Value activations live in a low-rank subspace; the shared PCA basis should
    # preserve the OV operator while an independent (disjoint) basis breaks it.
    torch.manual_seed(2)
    d, d_h, k = 32, 16, 8
    # Construct W_V so that values occupy a k-dim subspace of the head space.
    U, _ = torch.linalg.qr(torch.randn(d_h, d_h))
    sv = torch.cat([torch.ones(k), 0.02 * torch.ones(d_h - k)])  # energy in top-k
    W_V = (U * sv) @ torch.randn(d_h, d)  # (d_h, d)
    W_O = torch.randn(d, d_h)

    # Shared basis = PCA of value activations.
    X = torch.randn(4096, d)
    v = X @ W_V.T  # (N, d_h)
    cov = v.T @ v
    evals, evecs = torch.linalg.eigh(cov)
    V = evecs[:, torch.argsort(evals, descending=True)][:, :k]  # (d_h, k)

    # Disjoint basis: an unrelated random orthonormal k-subspace for the O side.
    V_o_disjoint = torch.linalg.qr(torch.randn(d_h, d_h))[0][:, :k]

    shared = ov_circuit_residual(W_O, W_V, V_v=V, V_o=V)
    disjoint = ov_circuit_residual(W_O, W_V, V_v=V, V_o=V_o_disjoint)
    assert shared < 0.1, f"shared-basis OV residual too high: {shared}"
    assert disjoint > 3 * shared, (
        f"shared ({shared}) should beat disjoint ({disjoint}) substantially"
    )

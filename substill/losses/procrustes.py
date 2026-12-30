"""Whitened orthogonal-Procrustes alignment on retained subspace coefficients.

The loss is the residual of the optimal orthogonal alignment::

    min_R ||Z_s R - Z_t||_F^2,   R^T R = I

This is rotation-invariant on both sides (rotating ``Z_s`` or ``Z_t``
inside the retained subspace does not change the loss), which
addresses the "CKA is too permissive / coord_mse is too rigid"
trade-off from the design brief.

When ``whiten=True`` (default), each side is multiplied by the inverse square root of its
uncentered second moment ``Z^T Z / (N - 1)``, shrunk toward a scaled identity by
``min(1, k / N)`` (see `_whiten`), before alignment. With many tokens per retained dimension
this strips scale and within-subspace shape differences, leaving the matching of principal
directions; with ``N <= k`` tokens only the scale is removed, since ``N`` samples cannot
estimate a ``k x k`` shape.

Implementation note: the whitening uses ``torch.linalg.eigh`` on a ridged symmetric matrix.
The optimal rotation tries ``torch.linalg.svd`` first and falls back to ``eigh`` on
``M^T M`` only if the SVD raises ``LinAlgError``.
"""

from __future__ import annotations

import warnings

import torch
from torch import Tensor


def _inv_sqrt_via_eigh(cov: Tensor, eps: float) -> Tensor:
    """Return ``cov^(-1/2)`` via eigh on a ridged symmetric matrix.

    ``cov`` is symmetric positive-semidefinite; ``eps`` scales the
    ridge added to the diagonal so eigenvalues near zero don't blow up
    the inverse square root.
    """
    k = cov.shape[0]
    ridge = eps * cov.diagonal().abs().mean().clamp_min(eps)
    cov = cov + ridge * torch.eye(k, dtype=cov.dtype, device=cov.device)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    inv_sqrt_diag = (eigvals.clamp_min(eps)) ** -0.5
    # V @ diag(inv_sqrt_diag) @ V^T, computed as (V * inv_sqrt_diag) @ V^T so
    # each column j of V is scaled by inv_sqrt_diag[j].
    return (eigvecs * inv_sqrt_diag) @ eigvecs.T


def _whiten(Z: Tensor, *, eps: float = 1e-5) -> Tensor:
    """Return ``Z @ S^(-1/2)`` for ``S`` a shrunk second moment of ``Z``.

    Z has shape ``(N, k)``. ``S_hat = Z^T Z / (N - 1)`` is the uncentered second moment, and
    the whitening uses ``S = (1 - rho) S_hat + rho (tr(S_hat) / k) I`` with
    ``rho = min(1, k / N)``: shrinkage toward a scaled identity, after Ledoit and Wolf
    (2004), with the weight set by the sample size. Fully whitening each side with its own
    ``S_hat`` would make both sides' Grams ``(N - 1) I`` once ``N <= k``, and some rotation
    then matches any two inputs exactly: the loss and its gradient vanish. For ``N`` a few
    times ``k`` the full whitening still drives the loss down by fitting sampling noise. With
    the shrinkage, ``N <= k`` whitens by the scalar ``sqrt(tr(S_hat) / k)`` alone (unwhitened
    Procrustes, normalized for scale), and ``N >> k`` approaches full whitening. The shrinkage
    lifts every eigenvalue by about ``rho`` times the mean one, so a direction whose variance is
    below that is whitened less than fully: on a spectrum with condition number ``kappa`` the
    loss reaches its fully whitened value only once ``N >> k * kappa``.

    The inverse-square-root factor is detached before the multiply, so
    gradients flow through ``Z`` but not back through the eigh — this
    avoids the backward instability on near-degenerate spectra
    (``1 / (lambda_i - lambda_j)`` in eigh's vjp), and whitening stays
    semantically a data-dependent normalization.
    """
    N, k = Z.shape
    if N < 2:
        return Z
    with torch.no_grad():
        second = (Z.detach().T @ Z.detach()) / (N - 1)
        rho = min(1.0, k / N)
        target = second.diagonal().mean() * torch.eye(k, dtype=Z.dtype, device=Z.device)
        cov = (1.0 - rho) * second + rho * target
        try:
            inv_sqrt = _inv_sqrt_via_eigh(cov, eps)
        except torch.linalg.LinAlgError:
            warnings.warn(
                "procrustes: whitening eigh failed; comparing un-whitened features",
                RuntimeWarning,
                stacklevel=3,
            )
            return Z
    return Z @ inv_sqrt


def _optimal_rotation(M: Tensor, eps: float) -> Tensor:
    """Best orthogonal R* (as ``U V^T`` from SVD of ``Z_s^T Z_t``).

    Computed under ``no_grad`` by the caller so autograd flows only through
    the residual ``Z_s R* - Z_t``. Differentiating through the SVD / eigh
    that produces R is ill-conditioned when spectra cluster (vjp has
    ``1/(λ_i - λ_j)`` terms) — this can produce NaN gradients at
    the CKA→Procrustes hand-off once procrustes weight crossed ~0.3.
    """
    try:
        U, _, Vh = torch.linalg.svd(M, full_matrices=False)
        return (U @ Vh).contiguous()
    except torch.linalg.LinAlgError:
        k = M.shape[1]
        try:
            MtM = 0.5 * (M.T @ M + (M.T @ M).T)
            ridge = eps * torch.eye(k, dtype=M.dtype, device=M.device)
            _, V = torch.linalg.eigh(MtM + ridge)
            U_half = M @ V
            U_half = U_half / U_half.norm(dim=0, keepdim=True).clamp_min(eps)
            return (U_half @ V.T).contiguous()
        except torch.linalg.LinAlgError:
            warnings.warn(
                "procrustes: SVD and eigh both failed; using the identity rotation",
                RuntimeWarning,
                stacklevel=3,
            )
            return torch.eye(k, dtype=M.dtype, device=M.device)


def procrustes_distance(
    Z_s: Tensor,
    Z_t: Tensor,
    *,
    whiten: bool = True,
    eps: float = 1e-5,
) -> Tensor:
    """Whitened orthogonal-Procrustes residual, normalized to ``[0, 1]``.

    Both inputs have shape ``(N, k)``. Computes ``||Z_s R* - Z_t||_F^2`` with
    R* the optimal orthogonal rotation (detached) divided by
    ``||Z_s||_F^2 + ||Z_t||_F^2`` so the value is in ``[0, 1]`` regardless of
    ``k`` or whether whitening ran.

    Returns a 0-dim scalar (``requires_grad`` if inputs do).
    """
    if Z_s.shape != Z_t.shape:
        raise ValueError(f"Procrustes requires equal shapes, got {Z_s.shape} vs {Z_t.shape}")
    if Z_s.dim() != 2:
        raise ValueError(f"Procrustes requires 2D (N, k), got {Z_s.shape}")
    N = Z_s.shape[0]
    if N == 0:
        return Z_s.new_zeros(())

    if whiten:
        Z_s = _whiten(Z_s, eps=eps)
        Z_t = _whiten(Z_t, eps=eps)

    if not torch.isfinite(Z_s).all() or not torch.isfinite(Z_t).all():
        # Propagate, so a caller's non-finite-loss guard sees the divergence.
        return Z_s.new_full((), float("nan"))

    with torch.no_grad():
        M = Z_s.detach().T @ Z_t.detach()
        R = _optimal_rotation(M, eps).to(device=Z_s.device, dtype=Z_s.dtype)

    residual = Z_s @ R - Z_t
    raw = residual.pow(2).sum()
    # Detach the normalizer — it's a scale, not part of the alignment signal,
    # and detaching it removes another path where a near-zero denominator can
    # create runaway gradients on top of the already-detached R.
    norm_sq = (Z_s.pow(2).sum() + Z_t.pow(2).sum()).detach()
    return (raw / norm_sq.clamp_min(eps)).clamp_min(0.0)


def covariance_calibration(
    Z_s: Tensor,
    Z_t: Tensor,
) -> Tensor:
    """``||M(Z_s) - M(Z_t)||_F^2 / k^2`` — second-moment calibration.

    ``M(Z) = Z^T Z / (N - 1)`` is the uncentered second moment, not a covariance: the mean is
    not subtracted.
    """
    if Z_s.shape != Z_t.shape:
        raise ValueError(f"covariance_calibration shapes differ: {Z_s.shape} vs {Z_t.shape}")
    k = Z_s.shape[-1]
    if Z_s.shape[0] < 2:
        return Z_s.new_zeros(())
    cov_s = (Z_s.T @ Z_s) / max(1, Z_s.shape[0] - 1)
    cov_t = (Z_t.T @ Z_t) / max(1, Z_t.shape[0] - 1)
    return ((cov_s - cov_t).pow(2).sum()) / float(k * k)


def norm_calibration(Z_s: Tensor, Z_t: Tensor) -> Tensor:
    """``(||Z_s||_F - ||Z_t||_F)^2 / N`` — scale calibration.

    Under :class:`~substill.losses.subspace.F_ASDLoss`'s default ``normalize_features=True``
    every row has unit norm, so both sides have norm ``sqrt(N)`` and this term is zero (rows
    of near-zero norm aside); it acts only with ``normalize_features=False``.
    """
    n = max(1, Z_s.shape[0])
    return (Z_s.norm() - Z_t.norm()).pow(2) / float(n)


__all__ = [
    "procrustes_distance",
    "covariance_calibration",
    "norm_calibration",
]

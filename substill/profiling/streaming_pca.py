"""Streaming / randomized PCA for behavioral-rank profiling.

Three backends:

``"exact"``
    Accumulate the full ``C x C`` covariance via
    :class:`substill.profiling.activation_capture.CovarianceAccumulator`,
    then ``torch.linalg.eigh``. Correctness baseline.

``"randomized"``
    Halko-Martinsson-Tropp randomized range finder on a streamed sketch
    ``C @ Omega`` with ``Omega`` a ``(C, k + p)`` Gaussian matrix and
    ``p=10`` oversampling. Memory ``O(C * (k + p))``; never materializes
    ``C x C``. One pass over the data, so no power iterations.

``"oja"``
    Online k-PCA via normalized Oja updates on a rank-k basis
    ``U in R^{C x k}`` with periodic QR re-orthogonalization: each step is divided by
    ``1 + oja_lr * ||C_b U||`` (``C_b`` the batch covariance), which bounds it whatever the
    variance scale.

All three estimate the principal subspace of the **centered** covariance. The exact and
randomized backends center with float64 sums, so a mean that is large next to the spread does
not steer them; Oja centers each batch by the running mean of the batches seen so far, which
is approximate over the first batches. :func:`substill.profile` does not use this class: its
basis is the exact eigenbasis of the uncentered second moment ``E[x x^T]``.
"""

from __future__ import annotations

import warnings
from typing import Literal

import torch
from torch import Tensor

from ..util.device import accum_device
from .activation_capture import CovarianceAccumulator

Backend = Literal["exact", "randomized", "oja"]


class StreamingPCA:
    """Unified streaming-PCA interface over the three backends."""

    def __init__(
        self,
        channels: int,
        *,
        k: int,
        backend: Backend = "exact",
        oversample: int = 10,
        power_iter: int = 0,
        oja_lr: float = 1e-2,
        oja_reortho_every: int = 50,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        seed: int = 0,
    ) -> None:
        if channels < 1:
            raise ValueError(f"channels must be >= 1, got {channels}")
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        if k > channels:
            raise ValueError(f"k ({k}) must be <= channels ({channels})")
        if backend not in ("exact", "randomized", "oja"):
            raise ValueError(f"unknown backend: {backend!r}")
        if power_iter:
            warnings.warn(
                "StreamingPCA(power_iter=...) is deprecated and ignored: a power iteration "
                "needs another pass over the data, which a one-pass sketch does not take.",
                DeprecationWarning,
                stacklevel=2,
            )

        self.channels = channels
        self.k = k
        self.backend: Backend = backend
        self.oversample = oversample
        self.power_iter = power_iter
        self.oja_lr = oja_lr
        self.oja_reortho_every = oja_reortho_every
        self.device = torch.device(device)
        self.dtype = dtype

        self._gen = torch.Generator(device="cpu")
        self._gen.manual_seed(seed)
        self._n_samples = 0
        self._step = 0
        # The sums are float64: centering subtracts mu mu^T from E[x x^T], which cancels to
        # noise in float32 once the mean is large next to the spread. On the CPU for MPS.
        self._acc_device = accum_device(self.device)
        self._sum = torch.zeros(channels, device=self._acc_device, dtype=torch.float64)

        if backend == "exact":
            self._acc = CovarianceAccumulator(channels)
        elif backend == "randomized":
            sketch_dim = k + oversample
            omega = torch.randn(channels, sketch_dim, generator=self._gen, dtype=dtype)
            self._omega = omega.to(device=self._acc_device, dtype=torch.float64)
            self._Y = torch.zeros(
                channels, sketch_dim, device=self._acc_device, dtype=torch.float64
            )
        elif backend == "oja":
            u = torch.randn(channels, k, generator=self._gen, dtype=dtype).to(self.device)
            u, _ = torch.linalg.qr(u)
            self._U = u
        self._eigenvalues: Tensor | None = None
        self._basis: Tensor | None = None

    # -- public update ----------------------------------------------------

    def update(self, activation: Tensor) -> None:
        """Update PCA estimate from a batch of activations.

        ``activation`` is reshaped to ``(N, channels)`` where ``N`` is
        the number of samples in this batch. Accepted input shapes:
        ``(B, C)``, ``(B, T, C)``, ``(B, C, H, W)``.
        """
        x = self._flatten(activation)
        n = x.shape[0]
        self._n_samples += n

        if self.backend == "exact":
            # Reshape for CovarianceAccumulator.update (wants B,C or B,T,C etc)
            self._acc.update(activation)
            return

        x64 = x.to(self._acc_device).double()  # moved first: an Apple GPU has no float64
        self._sum += x64.sum(0)

        if self.backend == "randomized":
            # Accumulate X^T X @ Omega without building C x C; centered at finalize.
            self._Y += x64.T @ (x64 @ self._omega)
            return

        if self.backend == "oja":
            # Oja on data centered by the running mean, with C_b = X^T X / N for this batch:
            # U <- U + lr * (I - U U^T) C_b U / (1 + lr * ||C_b U||). The normalization keeps
            # each step below 1 in norm, so a large variance cannot blow U up between QR steps.
            mean = (self._sum / self._n_samples).to(device=self.device, dtype=self.dtype)
            x = x.to(device=self.device, dtype=self.dtype) - mean
            cu = x.T @ (x @ self._U) / max(1, n)
            proj = self._U @ (self._U.T @ cu)
            self._U = self._U + (self.oja_lr / (1 + self.oja_lr * cu.norm())) * (cu - proj)
            self._step += 1
            if self._step % self.oja_reortho_every == 0:
                self._U, _ = torch.linalg.qr(self._U)
            return

    # -- public finalize --------------------------------------------------

    def top_k(self) -> tuple[Tensor, Tensor]:
        """Return ``(basis, eigenvalues)`` with shapes ``(C, k)`` / ``(k,)``.

        Eigenvalues are sorted descending. ``"oja"`` keeps no covariance, so it
        returns ones in place of eigenvalues; use ``"exact"`` or ``"randomized"``,
        or project a calibration batch onto the basis, when they matter.
        """
        if self.backend == "exact":
            cov = self._acc.finalize().to(self.device).to(self.dtype)
            eigvals, eigvecs = torch.linalg.eigh(cov)
            order = torch.argsort(eigvals, descending=True)
            eigvals = eigvals[order]
            eigvecs = eigvecs[:, order]
            self._basis = eigvecs[:, : self.k].contiguous()
            self._eigenvalues = eigvals[: self.k].clamp_min(0.0).contiguous()
            return self._basis, self._eigenvalues

        if self.backend == "randomized":
            if self._n_samples == 0:
                raise RuntimeError("StreamingPCA.update was never called")
            # Centered sketch: (E[x x^T] - mu mu^T) @ Omega, in float64 (see __init__).
            mu = self._sum / float(self._n_samples)
            Y = self._Y / float(self._n_samples) - mu.unsqueeze(1) * (mu @ self._omega)
            Q, _ = torch.linalg.qr(Y)
            # Project and solve small eigenproblem: B = Q^T C Q is approximated
            # by Q^T (C @ Omega) @ pinv(Q^T Omega)
            QtY = Q.T @ Y  # (k+p, k+p)
            QtOmega = Q.T @ self._omega  # (k+p, k+p)
            # Solve for small covariance B : B @ QtOmega = QtY
            B = torch.linalg.lstsq(QtOmega.T, QtY.T).solution.T
            B = 0.5 * (B + B.T)
            eigvals, eigvecs = torch.linalg.eigh(B)
            order = torch.argsort(eigvals, descending=True)
            eigvals = eigvals[order]
            eigvecs = eigvecs[:, order]
            basis = Q @ eigvecs
            out = {"device": self.device, "dtype": self.dtype}
            self._basis = basis[:, : self.k].to(**out).contiguous()
            self._eigenvalues = eigvals[: self.k].clamp_min(0.0).to(**out).contiguous()
            return self._basis, self._eigenvalues

        if self.backend == "oja":
            U, _ = torch.linalg.qr(self._U)
            # eigenvalue estimate: diag(U^T C U) is unavailable without cov.
            # Use raw singular-value surrogate: for a rank-k subspace with
            # normalized Oja updates, diag(U^T U) ~ 1 after QR, so we return
            # uniform ones — users who need eigenvalues should use "exact"
            # or a one-pass re-projection on a calibration batch.
            self._basis = U[:, : self.k].contiguous()
            self._eigenvalues = torch.ones(self.k, device=U.device, dtype=U.dtype)
            return self._basis, self._eigenvalues

        raise AssertionError(f"unreachable backend: {self.backend!r}")

    # -- helpers ----------------------------------------------------------

    def _flatten(self, x: Tensor) -> Tensor:
        if x.dim() == 2:
            return x
        if x.dim() == 3:
            # (B, T, C) → (B*T, C)
            return x.reshape(-1, x.shape[-1])
        if x.dim() == 4:
            # (B, C, H, W) → (B*H*W, C)
            return x.permute(0, 2, 3, 1).reshape(-1, x.shape[1])
        raise ValueError(f"StreamingPCA.update: expected 2/3/4D tensor, got {tuple(x.shape)}")


__all__ = ["StreamingPCA", "Backend"]

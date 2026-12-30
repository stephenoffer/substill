"""SVD decomposition of activation covariance to find the principal subspace."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor


def _marchenko_pastur_median(beta: float) -> float:
    """Median of the Marchenko-Pastur law with aspect ratio ``beta`` in (0, 1] and unit variance.

    The density is ``sqrt((b - x)(x - a)) / (2 pi beta x)`` on ``[a, b]``,
    ``a, b = (1 -+ sqrt(beta))^2``; the median is found from its cumulative integral.
    """
    a, b = (1 - math.sqrt(beta)) ** 2, (1 + math.sqrt(beta)) ** 2
    # Substitute x = a + u^2: the density's 1/sqrt edge singularities (at x = 0 when beta = 1)
    # become a smooth integrand, f(x) dx = sqrt(b - x) u^2 / (pi beta x) du.
    u = torch.linspace(0, math.sqrt(b - a), 200_001, dtype=torch.float64)
    x = a + u * u
    g = (b - x).clamp_min(0).sqrt() * u * u / (math.pi * beta * x.clamp_min(1e-300))
    cdf = torch.cat([g.new_zeros(1), torch.cumulative_trapezoid(g, u)])
    cdf = cdf / cdf[-1]
    return float(x[torch.searchsorted(cdf, torch.tensor([0.5], dtype=cdf.dtype))].item())


@dataclass
class LayerProfile:
    """Activation profile for one layer.

    ``source`` records what the covariance was computed from:

    - ``"output"``: the block's forward output.
    - ``"delta"``: the residual update
      ``dx_l = output - shortcut(input)``.
    - ``"branch"``: the output of a residual branch sub-module (for
      example ``conv3`` in a Bottleneck, or ``attn`` / ``mlp`` in a
      transformer block).

    The loss checks this field before mixing profiles across sources.
    """

    name: str
    eigenvalues: Tensor
    principal_components: Tensor
    effective_rank: int
    total_channels: int
    compression_ratio: float
    source: str = "output"


class SVDAnalyzer:
    """Analyze activation covariance matrices via eigendecomposition.

    ``definition`` controls how effective rank is derived from the
    spectrum:

    - ``"variance"`` (default): smallest ``k`` with cumulative
      variance at least ``variance_threshold``. Classic, sensitive
      to the tail.
    - ``"stable"``: ``ceil(sum(lam) / lam_max)``. Dimensionless, no
      threshold. Uses ceiling so heavy-tailed spectra do not collapse
      to 1.
    - ``"participation"``: ``ceil((sum(lam))^2 / sum(lam^2))``.
      Measures spread of the spectrum; robust to long tails.
    - ``"entropy"``: ``ceil(exp(H(p)))`` where ``p_i = lam_i / sum(lam)``.
      Smooth, between stable and variance rank.

    ``noise_model`` controls how the noise floor is estimated before
    rank computation:

    - ``"eps"`` (default): treat eigenvalues below
      ``eps_relative * lam_max`` as zero. Defends against
      float-precision noise.
    - ``"mp"``: Gavish-Donoho / Marchenko-Pastur bulk-edge threshold.
      Requires ``n_effective``, the covariance's effective sample
      count adjusted for spatial correlation. Eigenvalues below
      ``omega(beta)^2 * sigma^2`` are treated as noise, where
      ``beta = C / N_eff``, ``omega(beta)`` is the Gavish-Donoho
      coefficient, and the noise variance ``sigma^2 = median / mu_beta``
      comes from the median eigenvalue of the whole spectrum, with
      ``mu_beta`` the Marchenko-Pastur median (Gavish-Donoho's rule for
      unknown noise, which assumes most directions are noise).

    ``shrinkage`` applies a covariance-level regularizer before
    eigendecomposition:

    - ``"none"`` (default): no shrinkage.
    - ``"ledoit_wolf"``: linear shrinkage toward a scaled identity,
      ``cov' = (1-alpha) * cov + alpha * (tr(cov) / C) * I``.
    """

    _DEFINITIONS = ("variance", "stable", "participation", "entropy")
    _NOISE_MODELS = ("eps", "mp")
    _SHRINKAGE = ("none", "ledoit_wolf")

    def __init__(
        self,
        variance_threshold: float = 0.95,
        definition: str = "variance",
        eps_relative: float = 1e-6,
        noise_model: str = "eps",
        shrinkage: str = "none",
        n_effective: int | None = None,
    ):
        if definition not in self._DEFINITIONS:
            raise ValueError(f"definition must be one of {self._DEFINITIONS}, got {definition!r}")
        if noise_model not in self._NOISE_MODELS:
            raise ValueError(
                f"noise_model must be one of {self._NOISE_MODELS}, got {noise_model!r}"
            )
        if shrinkage not in self._SHRINKAGE:
            raise ValueError(f"shrinkage must be one of {self._SHRINKAGE}, got {shrinkage!r}")
        if not 0 < variance_threshold < 1:
            raise ValueError(f"variance_threshold must be in (0, 1), got {variance_threshold}")
        self.variance_threshold = variance_threshold
        self.definition = definition
        self.eps_relative = eps_relative
        self.noise_model = noise_model
        self.shrinkage = shrinkage
        self.n_effective = n_effective

    def analyze(
        self,
        name: str,
        covariance: Tensor,
        source: str = "output",
    ) -> LayerProfile:
        """Eigendecompose the covariance and compute effective rank."""
        # Symmetrize defensively: accumulated covariance can drift by
        # ~1e-6 due to floating-point non-associativity.
        covariance = 0.5 * (covariance + covariance.T)
        if self.shrinkage == "ledoit_wolf":
            covariance = self._ledoit_wolf_shrink(covariance)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)

        idx = torch.argsort(eigenvalues, descending=True)
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        # A sizeable negative eigenvalue means the accumulator is
        # broken. Fail loudly rather than masking it with clamp.
        lam_max = eigenvalues.max().clamp(min=0)
        if lam_max > 0:
            most_negative = eigenvalues.min()
            if most_negative < -1e-4 * lam_max:
                raise ValueError(
                    f"{name}: covariance is not PSD (lam_min/lam_max = "
                    f"{(most_negative / lam_max).item():.2e}). Check the accumulator."
                )
        eigenvalues = eigenvalues.clamp(min=0)

        effective_rank = self.compute_effective_rank(eigenvalues)
        total_channels = covariance.shape[0]

        return LayerProfile(
            name=name,
            eigenvalues=eigenvalues,
            principal_components=eigenvectors[:, :effective_rank],
            effective_rank=effective_rank,
            total_channels=total_channels,
            compression_ratio=effective_rank / total_channels,
            source=source,
        )

    def compute_effective_rank(self, eigenvalues: Tensor) -> int:
        """Effective rank of a descending spectrum. Scale-free: only ratios of it matter.

        With no variance at all, 1.
        """
        # float64, where squares of a small spectrum don't underflow; on the CPU, which has it.
        ev = self._denoise(eigenvalues).cpu().double()
        if self.definition == "variance":
            return self._variance_rank(ev, self.variance_threshold)
        if self.definition == "stable":
            return self._stable_rank(ev)
        if self.definition == "participation":
            return self._participation_rank(ev)
        if self.definition == "entropy":
            return self._entropy_rank(ev)
        raise RuntimeError(f"Unreachable: {self.definition}")

    def _denoise(self, eigenvalues: Tensor) -> Tensor:
        """Zero out eigenvalues below the estimated noise floor.

        For ``noise_model="eps"`` the floor is
        ``eps_relative * lam_max``. For ``"mp"`` it is the
        Gavish-Donoho bulk-edge threshold.
        """
        lam_max = eigenvalues.max()
        if lam_max <= 0:
            return eigenvalues

        if self.noise_model == "mp":
            threshold = self._mp_threshold(eigenvalues)
        else:
            threshold = self.eps_relative * lam_max

        return torch.where(
            eigenvalues >= threshold,
            eigenvalues,
            torch.zeros_like(eigenvalues),
        )

    def _mp_threshold(self, eigenvalues: Tensor) -> Tensor:
        """Gavish-Donoho bulk-edge threshold.

        Falls back to the eps-based threshold when ``n_effective`` is
        not set, non-positive, or smaller than C. The derivation
        assumes ``C <= N`` and ``beta in (0, 1]``. If ``beta >= 1``
        the estimator is ill-posed, so the eps fallback also applies.
        """
        C = int(eigenvalues.shape[0])
        n_eff = self.n_effective
        lam_max = eigenvalues.max()
        if not n_eff or n_eff <= 0 or n_eff < C:
            return self.eps_relative * lam_max
        beta = C / float(n_eff)
        if not 0 < beta <= 1:
            return self.eps_relative * lam_max
        omega = math.sqrt(
            2 * (beta + 1) + 8 * beta / ((beta + 1) + math.sqrt(beta * beta + 14 * beta + 1))
        )
        # Noise level from the median eigenvalue (Gavish & Donoho's unknown-noise rule): with
        # few signal directions the median sits in the noise bulk, whose median for unit noise
        # is the Marchenko-Pastur median mu_beta.
        median = float(eigenvalues.median().item())
        if median <= 0:
            return self.eps_relative * lam_max
        sigma_sq = median / _marchenko_pastur_median(beta)
        threshold = (omega * omega) * sigma_sq
        return torch.tensor(threshold, dtype=eigenvalues.dtype, device=eigenvalues.device)

    @staticmethod
    def _ledoit_wolf_shrink(covariance: Tensor) -> Tensor:
        """Linear shrinkage toward a scaled identity.

        With only the covariance (not the raw samples) the full
        Ledoit-Wolf optimal intensity cannot be computed from sample
        moments. A pragmatic ``alpha = 0.1`` is used.
        """
        C = covariance.shape[0]
        trace = torch.diagonal(covariance).sum()
        target = (trace / C) * torch.eye(
            C,
            device=covariance.device,
            dtype=covariance.dtype,
        )
        alpha = 0.1
        return (1 - alpha) * covariance + alpha * target

    # Each rank below returns 1 only for a spectrum with nothing in it: a fixed floor such as
    # 1e-10 would also catch every real spectrum on a small enough scale.

    @staticmethod
    def _variance_rank(eigenvalues: Tensor, threshold: float) -> int:
        total = eigenvalues.sum()
        if not total > 0:
            return 1
        cumulative = torch.cumsum(eigenvalues, dim=0)
        mask = cumulative / total >= threshold
        if not mask.any():
            return len(eigenvalues)
        k = int(mask.nonzero(as_tuple=True)[0][0].item()) + 1
        return max(1, k)

    @staticmethod
    def _stable_rank(eigenvalues: Tensor) -> int:
        lam_max = eigenvalues.max()
        if not lam_max > 0:
            return 1
        # Ceiling keeps heavy-tailed spectra from collapsing to 1-2
        # even when the tail carries meaningful signal.
        k = int(math.ceil((eigenvalues.sum() / lam_max).item()))
        return max(1, min(k, len(eigenvalues)))

    @staticmethod
    def _participation_rank(eigenvalues: Tensor) -> int:
        denom = (eigenvalues**2).sum()
        if not denom > 0:
            return 1
        k = int(math.ceil(((eigenvalues.sum() ** 2) / denom).item()))
        return max(1, min(k, len(eigenvalues)))

    @staticmethod
    def _entropy_rank(eigenvalues: Tensor) -> int:
        total = eigenvalues.sum()
        if not total > 0:
            return 1
        p = eigenvalues / total
        p = p[p > 0]
        entropy = -(p * p.log()).sum()
        k = int(math.ceil(entropy.exp().item()))
        return max(1, min(k, len(eigenvalues)))


__all__ = ["LayerProfile", "SVDAnalyzer"]

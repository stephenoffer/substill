"""Stability diagnostics: is a retained subspace stable under resampling?

:func:`bootstrap_principal_angles` re-runs the capture/SVD pipeline on random halves of a
calibration set and reports principal angles between the retained subspaces (median, P90 and
max per layer). :func:`stability_adjusted_rank` caps a behavioral rank at the largest ``k``
whose subspace stays stable across bootstrap splits.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Subset

from .activation_capture import ActivationCaptureEngine
from .svd_analysis import SVDAnalyzer


def _principal_angles_deg(V_a: Tensor, V_b: Tensor) -> Tensor:
    """Principal angles (degrees) between two column-orthonormal bases."""
    k = min(V_a.shape[1], V_b.shape[1])
    if k == 0:
        return torch.zeros(0)
    M = V_a[:, :k].T @ V_b[:, :k]
    s = torch.linalg.svdvals(M).clamp(-1.0, 1.0)
    angles = torch.arccos(s) * (180.0 / math.pi)
    angles, _ = torch.sort(angles)
    return angles


@dataclass
class StabilityStats:
    """Per-layer stability summary across bootstrap runs."""

    name: str
    k: int
    median_angle_deg: float
    p90_angle_deg: float
    max_angle_deg: float
    n_pairs: int


def bootstrap_principal_angles(
    teacher: torch.nn.Module,
    calib_dataset,
    layer_names: Sequence[str],
    *,
    n_boot: int = 5,
    frac: float = 0.5,
    variance_threshold: float = 0.95,
    rank_definition: str = "variance",
    activation_source: str = "output",
    covariance_mode: str = "per_pixel",
    spatial_subsample: int = 1,
    batch_size: int = 128,
    num_workers: int = 2,
    device: str = "cpu",
    seed: int = 0,
) -> dict[str, StabilityStats]:
    """Bootstrap principal angles between top-k subspaces per layer.

    Runs the capture+SVD pipeline ``n_boot`` times on independent
    random subsets of ``calib_dataset`` (each of size
    ``frac * len(dataset)``), then computes pairwise principal angles
    between the retained subspaces.

    Returns one :class:`StabilityStats` per layer, with the
    median / P90 / max angle across all ``C(n_boot, 2)`` pair
    comparisons and the number of contributing pairs.
    """
    if n_boot < 2:
        raise ValueError(f"n_boot must be >= 2 to form pairs, got {n_boot}")
    if not 0 < frac <= 1.0:
        raise ValueError(f"frac must be in (0, 1], got {frac}")

    N = len(calib_dataset)
    subset_size = max(1, int(round(N * frac)))

    per_layer_subspaces: dict[str, list[Tensor]] = {name: [] for name in layer_names}

    rng = torch.Generator()
    rng.manual_seed(seed)

    for _ in range(n_boot):
        indices = torch.randperm(N, generator=rng)[:subset_size].tolist()
        subset = Subset(calib_dataset, indices)
        loader = DataLoader(
            subset,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
        )
        engine = ActivationCaptureEngine(
            teacher,
            list(layer_names),
            covariance_mode=covariance_mode,
            spatial_subsample=spatial_subsample,
            source=activation_source,
        )
        accumulators = engine.run(loader, device=device)

        svd = SVDAnalyzer(
            variance_threshold=variance_threshold,
            definition=rank_definition,
        )

        for name in layer_names:
            acc = accumulators[name]
            cov = acc.finalize()
            profile = svd.analyze(name, cov, source=activation_source)
            per_layer_subspaces[name].append(
                profile.principal_components.detach().cpu().clone()
            )

    out: dict[str, StabilityStats] = {}
    for name in layer_names:
        subspaces = per_layer_subspaces[name]
        angles_deg_all: list[Tensor] = []
        for a in range(len(subspaces)):
            for b in range(a + 1, len(subspaces)):
                angles_deg_all.append(_principal_angles_deg(subspaces[a], subspaces[b]))
        if not angles_deg_all:
            continue
        min_k = min(v.shape[0] for v in angles_deg_all)
        if min_k == 0:
            continue
        stacked = torch.stack([v[:min_k] for v in angles_deg_all])
        flat = stacked.flatten()
        out[name] = StabilityStats(
            name=name,
            k=int(min_k),
            median_angle_deg=float(flat.median().item()),
            p90_angle_deg=float(torch.quantile(flat, 0.9).item()),
            max_angle_deg=float(flat.max().item()),
            n_pairs=int(stacked.shape[0]),
        )

    return out


def stability_stats_to_json(stats: dict[str, StabilityStats]) -> dict:
    """Serialize stability stats for :func:`json.dump`."""
    return {
        name: {
            "k": s.k,
            "median_angle_deg": s.median_angle_deg,
            "p90_angle_deg": s.p90_angle_deg,
            "max_angle_deg": s.max_angle_deg,
            "n_pairs": s.n_pairs,
        }
        for name, s in stats.items()
    }


def stability_adjusted_rank(
    bases: Sequence[Tensor],
    proposed_rank: int,
    *,
    angle_cap_deg: float = 15.0,
    min_rank: int = 1,
) -> tuple[int, float]:
    """Cap a rank at the largest stable k across bootstrap bases.

    Each entry of ``bases`` is a ``(C, K)`` orthonormal basis from one
    bootstrap split. For each candidate ``k = 1..proposed_rank``, we
    compute the largest pairwise principal angle across the ``k``-
    truncated bases (the worst retained direction, not the typical one).
    The returned rank is the largest ``k`` for which that angle is at most
    ``angle_cap_deg``.

    Returns ``(k_stable, max_angle_at_k_stable)``. If no candidate
    meets the cap, returns ``(min_rank, max_angle_at_min_rank)``.
    """
    if proposed_rank < 1:
        raise ValueError(f"proposed_rank must be >= 1, got {proposed_rank}")
    if len(bases) < 2:
        return int(proposed_rank), 0.0

    k_max = min(proposed_rank, min(b.shape[1] for b in bases))
    if k_max < 1:
        return int(min_rank), float("inf")

    k_stable = min_rank
    angle_at_stable = float("inf")
    for k in range(1, k_max + 1):
        angles = []
        for a in range(len(bases)):
            for b in range(a + 1, len(bases)):
                ang = _principal_angles_deg(bases[a][:, :k], bases[b][:, :k])
                if ang.numel() > 0:
                    angles.append(ang)
        if not angles:
            continue
        flat = torch.cat(angles)
        # Use the MAX pairwise principal angle: the cap reflects the
        # worst retained direction, not the typical one.
        worst = float(flat.max().item())
        if worst <= angle_cap_deg:
            k_stable = k
            angle_at_stable = worst
        else:
            break
    if angle_at_stable == float("inf"):
        angles = []
        for a in range(len(bases)):
            for b in range(a + 1, len(bases)):
                ang = _principal_angles_deg(
                    bases[a][:, :min_rank], bases[b][:, :min_rank]
                )
                if ang.numel() > 0:
                    angles.append(ang)
        angle_at_stable = float(torch.cat(angles).max().item()) if angles else 0.0
    return int(k_stable), float(angle_at_stable)


__all__ = [
    "StabilityStats",
    "bootstrap_principal_angles",
    "stability_adjusted_rank",
    "stability_stats_to_json",
]

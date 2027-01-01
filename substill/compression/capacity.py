"""Change an attention block's attainable output space at a measured projection budget.

Keep the original number of queries and KV groups. Share an input factor
across the queries to pay for their extra routes and a full-width writer.
This opt-in primitive assumes bias-free linear projections.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..util.device import to_float64


@dataclass(frozen=True)
class RouteBudget:
    """Counts for Q and output projections plus QK and AV matmuls per query token.

    Key/value projections are unchanged. The operation count omits softmax,
    rotary position encoding, normalization, memory and kernel overheads.
    """

    rank: int
    parameters: int
    reference_parameters: int
    macs: int
    reference_macs: int


def route_budget(
    width: int,
    head_dim: int,
    retained_heads: int,
    routes: int,
    *,
    key_length: int,
    match_macs: bool = True,
) -> RouteBudget:
    """Choose the largest shared rank that meets the given dense projection budget."""
    dims = width, head_dim, retained_heads, routes, key_length
    if any(type(x) is not int or x < 1 for x in dims) or retained_heads >= routes:
        raise ValueError("need positive dimensions and strictly more routes than retained heads")
    a, b = retained_heads * head_dim, routes * head_dim
    ref = 2 * width * a
    allowance = ref - width * b
    if match_macs:
        allowance -= 2 * (b - a) * key_length
    rank = min(width, b, allowance // (width + b))
    if rank < 1:
        raise ValueError("cannot fund a full writer and query factor within this budget")
    count = width * b + (width + b) * rank
    return RouteBudget(rank, count, ref, count + 2 * b * key_length, ref + 2 * a * key_length)


class SharedQuery(nn.Module):
    """Two bias-free multiplies sharing the first projection among all query heads.

    The stored weight maps inputs to the shared features. The expansion maps
    them to the original per-head coordinates before any positional encoding.
    """

    def __init__(self, first: Tensor, second: Tensor):
        super().__init__()
        if (
            first.ndim != 2
            or second.ndim != 2
            or first.shape[0] != second.shape[1]
            or not first.numel()
            or not second.numel()
            or first.dtype != second.dtype
            or first.device != second.device
            or not first.is_floating_point()
            or not torch.isfinite(first).all()
            or not torch.isfinite(second).all()
        ):
            raise ValueError("expected finite, compatible first and second factors")
        self.in_features = first.size(1)
        self.out_features = second.size(0)
        self.weight = nn.Parameter(first.detach().clone().contiguous())
        self.expand = nn.Parameter(second.detach().clone().contiguous())

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(F.linear(x, self.weight), self.expand)


@dataclass(frozen=True)
class RouteSpectrum:
    """Optimal nested projections for one separable input/output metric."""

    energy: Tensor
    left: Tensor
    right: Tensor
    dtype: torch.dtype
    euclidean: bool
    device: torch.device

    @torch.no_grad()
    def factor(self, rank: int) -> SharedQuery:
        if type(rank) is not int or not 1 <= rank <= len(self.energy):
            raise ValueError("rank out of range")
        # An economical SVD balances the two factors in ordinary weight space.
        if self.euclidean:
            A = self.left[:, :rank].flip(1)
            compressed = self.right[:rank].flip(0)
        else:
            A, R = torch.linalg.qr(self.left[:, :rank], mode="reduced")
            compressed = R @ self.right[:rank]
        u, s, vh = torch.linalg.svd(compressed, full_matrices=False)
        scale = s.sqrt()
        first, second = scale[:, None] * vh, (A @ u) * scale
        return SharedQuery(*(f.to(self.dtype).to(self.device) for f in (first, second)))


def allocate_ranks(spectra: list[RouteSpectrum], budget: int, *, floor: int = 1) -> list[int]:
    """Optimal total rank under an equal cost per retained component.

    Optimal for spectra sorted in descending order, as :func:`route_spectrum` returns them.
    Splits a rank budget over route spectra (exported as
    ``substill.experimental.allocate_ranks``). Not
    :func:`substill.compression.rank_allocator.allocate_ranks`, the greedy parameter-budget
    knapsack whose ranks :func:`substill.build_student` takes as a ``rank_map``.
    """
    if (
        not spectra
        or type(budget) is not int
        or type(floor) is not int
        or floor < 1
        or any(len(s.energy) < floor for s in spectra)
        or not len(spectra) * floor <= budget <= sum(len(s.energy) for s in spectra)
    ):
        raise ValueError("invalid total rank budget or floor")
    # Ties favor earlier layers and lower indices.
    candidates = [(float(e), i) for i, s in enumerate(spectra) for e in s.energy[floor:].tolist()]
    ranks = [floor] * len(spectra)
    for _, i in sorted(candidates, key=lambda x: -x[0])[: budget - sum(ranks)]:
        ranks[i] += 1
    return ranks


@torch.no_grad()
def route_spectrum(
    weight: Tensor, moment: Tensor, *, ridge: float = 1e-4, output_metric: Tensor | None = None
) -> RouteSpectrum:
    """Minimize tr[G (W-Wr) C (W-Wr)^T] at every rank.

    C is a PSD input moment with relative ridge. The optional G must be
    strictly positive definite, e.g. a damped second moment of gradients
    of the desired final output with respect to pre-rotation queries. G may
    live on the weight's device or where its float64 sums do (the CPU for
    an Apple GPU, as :func:`euler_adjoint_metric` returns it). The spectrum
    is computed in float64 there; :meth:`RouteSpectrum.factor` returns the
    factors in the weight's dtype on the weight's device.
    """
    if (
        weight.ndim != 2
        or moment.shape != (weight.size(1), weight.size(1))
        or weight.device != moment.device
        or not weight.numel()
        or not 0 <= ridge < float("inf")
        or not all(t.is_floating_point() and torch.isfinite(t).all() for t in (weight, moment))
    ):
        raise ValueError("invalid weight, moment or ridge")
    w, C = to_float64(weight), to_float64(moment)
    if not torch.allclose(C, C.T, atol=1e-8, rtol=1e-5):
        raise ValueError("asymmetric moment")
    C = (C + C.T) / 2
    if torch.linalg.eigvalsh(C)[0] < -1e-6 * C.abs().amax():
        raise ValueError("indefinite moment")
    C.diagonal().add_(C.diagonal().mean() * ridge)
    root = None
    if output_metric is not None:
        g = output_metric
        if (
            g.shape != (w.size(0), w.size(0))
            or g.device not in (weight.device, w.device)
            or not g.is_floating_point()
            or not torch.isfinite(g).all()
            or not torch.allclose(g, g.T, rtol=1e-5, atol=1e-10)
        ):
            raise ValueError("invalid output metric")
        g = to_float64(g, w.device)
        root, info = torch.linalg.cholesky_ex((g + g.T) / 2)
        if info.item():
            raise ValueError("output metric must be positive definite")
        root = root.T
        w = root @ w
    M = w @ C @ w.T
    e, U = torch.linalg.eigh((M + M.T) / 2)
    n = min(w.shape)
    P = U.flip(1)[:, :n]
    left = P if root is None else torch.linalg.solve_triangular(root, P, upper=True)
    energy = e.flip(0)[:n].clamp_min(0)
    return RouteSpectrum(energy, left, P.T @ w, weight.dtype, root is None, weight.device)


@torch.no_grad()
def synthesize_routes(
    weight: Tensor,
    moment: Tensor,
    rank: int,
    *,
    ridge: float = 1e-4,
    output_metric: Tensor | None = None,
) -> SharedQuery:
    """Fit a shared query with input activation and optional output weighting."""
    return route_spectrum(weight, moment, ridge=ridge, output_metric=output_metric).factor(rank)


def _keep(outs: list[Tensor | None], i: int):
    def hook(_module, _args, y):
        if outs[i] is not None:
            raise ValueError("a module ran more than once in one step")
        outs[i] = y

    return hook


def euler_adjoint_metric(
    step: Callable[[int, Tensor], Tensor],
    states: Sequence[Tensor],
    probe: Tensor,
    modules: Sequence[nn.Module],
    *,
    dt: float,
) -> tuple[list[Tensor], Tensor]:
    """Sum g g^T at each module output, for g the probe's sensitivity through an Euler rollout.

    The rollout is ``x[k+1] = x[k] + dt * step(k, x[k])`` and ``states[k]`` holds ``x[k]``
    for every step, recorded without gradients. Steps are replayed one at a time in reverse,
    so no multi-step graph is kept. With adjoint ``a = probe`` at the final state,
    ``a <- a + dt * J_x^T a`` and each output ``y`` of ``modules`` receives
    ``g = dt * J_y^T a``. For probes with identity covariance the expected sum is the
    Gauss-Newton metric ``J^T J`` of the final state; probes scaled by ``W^(1/2)`` give
    ``J^T W J``. Each module must run exactly once per step. Rows over all leading axes
    count separately. Returns one FP64 ``[out, out]`` matrix per module (on the CPU for an
    Apple GPU, which has no float64) and the adjoint at ``states[0]``, which equals the
    gradient of ``<probe, x_final>`` there.
    """
    if not states or probe.shape != states[-1].shape:
        raise ValueError("need states and a probe shaped like the final state")
    sums: list[Tensor | None] = [None] * len(modules)
    adj = probe
    for k in reversed(range(len(states))):
        outs: list[Tensor | None] = [None] * len(modules)
        x = states[k].detach().requires_grad_()
        handles = [mod.register_forward_hook(_keep(outs, i)) for i, mod in enumerate(modules)]
        try:
            with torch.enable_grad():
                v = step(k, x)
        finally:
            for h in handles:
                h.remove()
        if any(y is None for y in outs):
            raise ValueError("every module must run once per step")
        dx, *grads = torch.autograd.grad(v, [x, *outs], grad_outputs=dt * adj)
        adj = adj + dx
        for i, g in enumerate(grads):
            g = to_float64(g.flatten(0, -2))
            sums[i] = g.T @ g if sums[i] is None else sums[i].addmm_(g.T, g)
    return sums, adj

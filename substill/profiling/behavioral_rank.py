"""Behavioral rank selection — F-ASD's headline novelty.

For a branch with orthonormal basis ``V in R^{C x C}`` (columns sorted
by descending eigenvalue), we choose the smallest rank ``k`` such that
patching the branch activation ``x`` with ``P_k x = V[:, :k] V[:, :k]^T x``
keeps the teacher's next-token log-probability nearly unchanged on a calibration set.

``x`` itself is projected, not ``mu + P_k (x - mu)``, because the student built from the
profile carries ``V^T x`` with no mean offset. :func:`substill.profile` therefore passes the
eigenbasis of the second moment ``E[x x^T]``, whose leading directions hold the mean as well
as the variance. With a centered-covariance basis the mean would sit in low-variance
directions in no particular order, and the search would have to go deep to keep it.

Concretely the score for a candidate ``k`` is::

    R(k) = sum_t w_t * KL(p_T(.|x_t) || p_T^(k)(.|x_t)) / sum_t w_t

where ``w_t`` are optional per-token weights
(:mod:`substill.profiling.token_weighting`). The returned rank ``k`` meets the tolerance,
``R(k) <= tol``, and the rank below it does not (or ``k = min_rank``). When ``R`` is
non-increasing in ``k`` that is the smallest ``k`` with ``R(k) <= tol``. That is the usual
case with eigenvalues sorted descending, but it is not guaranteed; where ``R`` is not
monotone, a smaller ``k`` the search did not test may also meet the tolerance. If even
``max_rank`` misses it, ``max_rank`` is returned with a warning.

Supports two searches, which give the same rank on a non-increasing ``R``:

``"bisect"`` (default):
    Bisection on ``[min_rank, max_rank]``: about ``log2(max_rank)`` evaluations.

``"linear"``:
    Walk a geometric ladder of ``k`` values (1, 2, 4, ...) to the first that meets the
    tolerance, then bisect between it and the rung below. Its ``kl_curve`` also records ``R``
    at every rung below the crossing.

Either way the returned ``kl_curve`` has one entry per tested ``k``.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from typing import Literal

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import functional as F

from ..autodetect import BranchSpec
from ..util.batches import attention_mask_of, logits_of, run, to_device
from ..util.device import eval_mode, resolve_device
from ..util.validation import check_choice

Search = Literal["bisect", "linear"]


def _default_ladder(max_rank: int) -> list[int]:
    """Geometric ladder of candidate ranks, always ending in max_rank."""
    if max_rank <= 0:
        return []
    out: list[int] = []
    k = 1
    while k < max_rank:
        out.append(k)
        k = max(k + 1, k * 2)
    out.append(int(max_rank))
    return out


def _weighted_kl(
    ref_logits: Tensor,
    pat_logits: Tensor,
    weights: Tensor | None,
) -> tuple[float, float]:
    """Token-weighted KL(ref || pat): the weighted sum and the total weight.

    Computed in float32 at least: in bfloat16 the log-softmax rounding alone puts a floor of
    about 1e-3 under the KL, the size of the tolerances it is compared with.
    """
    if ref_logits.shape != pat_logits.shape:
        raise ValueError(f"logits shape mismatch: {ref_logits.shape} vs {pat_logits.shape}")
    dtype = torch.promote_types(ref_logits.dtype, torch.float32)
    logp_ref = F.log_softmax(ref_logits.to(dtype), dim=-1)
    logp_pat = F.log_softmax(pat_logits.to(dtype), dim=-1)
    p_ref = logp_ref.exp()
    per_tok = (p_ref * (logp_ref - logp_pat)).sum(dim=-1)
    if weights is None:
        return float(per_tok.sum().item()), float(per_tok.numel())
    w = weights.to(per_tok.device, dtype=per_tok.dtype)
    if w.shape != per_tok.shape:
        raise ValueError(
            f"token weights shape {w.shape} does not match per-token shape {per_tok.shape}"
        )
    return float((per_tok * w).sum().item()), float(w.sum().item())


def _project(x: Tensor, spec: BranchSpec, V_k: Tensor) -> Tensor:
    """``x`` with its branch channels (the spec's slice, or all) projected onto ``V_k V_k^T``.

    The projection runs in float32 at least and is cast back to ``x``'s dtype: a ``V``
    rounded to bfloat16 is not orthonormal, so ``V V^T`` would not be the identity at full
    rank.
    """
    if x.dim() == 4:
        raise ValueError(
            f"branch {spec.name!r} gave a 4-D activation {tuple(x.shape)}; the patch projects the "
            f"last axis, which for a convolution's (B, C, H, W) is the width, not the channels"
        )
    dtype = torch.promote_types(x.dtype, torch.float32)
    V = V_k.to(device=x.device, dtype=dtype)

    def proj(h: Tensor) -> Tensor:
        return (h.to(dtype) @ V @ V.T).to(x.dtype)

    if spec.slice is None:
        return proj(x)
    a, b = spec.slice
    return torch.cat([x[..., :a], proj(x[..., a:b]), x[..., b:]], dim=-1)


def _patch_hook(spec: BranchSpec, V_k: Tensor):
    """Build a forward hook that projects the branch activation through V_k V_k^T."""

    def hook(mod, inputs, output):
        if isinstance(output, Tensor):
            return _project(output, spec, V_k)
        if isinstance(output, (tuple, list)):
            return (_project(output[0], spec, V_k), *output[1:])
        return output

    return hook


def _patch_input_hook(spec: BranchSpec, V_k: Tensor):
    """Build a forward pre-hook that projects the module's first input through V_k V_k^T."""

    def hook(mod, args):
        if not args or not isinstance(args[0], Tensor):
            return None
        return (_project(args[0], spec, V_k), *args[1:])

    return hook


def _register_patch(module: nn.Module, spec: BranchSpec, V_k: Tensor):
    """Patch the side of ``module`` the branch was profiled on (``spec.hook_point``)."""
    if spec.hook_point == "input":
        return module.register_forward_pre_hook(_patch_input_hook(spec, V_k))
    return module.register_forward_hook(_patch_hook(spec, V_k))


@torch.no_grad()
def _run_teacher(teacher: nn.Module, batch, device) -> Tensor:
    return logits_of(run(teacher, to_device(batch, device)))


@torch.no_grad()
def _score_rank(
    teacher: nn.Module,
    spec: BranchSpec,
    basis: Tensor,
    k: int,
    calib_batches: list,
    device,
    ref_logits_per_batch: list[Tensor],
    weights_per_batch: list[Tensor | None] | None,
) -> float:
    """Weighted KL over every calibration token, ``sum w KL / sum w``, patching V[:, :k]."""
    V_k = basis[:, :k].contiguous()
    module = teacher.get_submodule(spec.module_path)
    hook = _register_patch(module, spec, V_k)
    try:
        total = weight = 0.0
        for idx, batch in enumerate(calib_batches):
            pat_logits = _run_teacher(teacher, batch, device)
            w = weights_per_batch[idx] if weights_per_batch is not None else None
            s, n = _weighted_kl(ref_logits_per_batch[idx], pat_logits, w)
            total, weight = total + s, weight + n
        return total / max(weight, 1e-8)
    finally:
        hook.remove()


@torch.no_grad()
def choose_behavioral_rank(
    teacher: nn.Module,
    spec: BranchSpec,
    basis: Tensor,
    calib_batches: Iterable,
    *,
    tol: float = 0.02,
    search: Search = "bisect",
    token_weights: Iterable[Tensor | None] | None = None,
    max_rank: int | None = None,
    min_rank: int = 1,
    device: str | torch.device | None = None,
) -> tuple[int, list[tuple[int, float]]]:
    """Choose a behavioral rank meeting the KL tolerance: the smallest when the KL falls with rank.

    Parameters
    ----------
    teacher
        Frozen teacher model. Will be switched to ``eval()`` mode.
    spec
        :class:`BranchSpec` identifying the branch (module + slice + kind).
    basis
        ``(C_branch, C_branch)`` orthonormal eigenvector matrix with
        columns sorted by descending eigenvalue. (Rank is measured
        against the sliced channel dimension, not the full module
        output.)
    calib_batches
        Iterable of batches (dict / tensor / tuple) ready to pass to
        ``teacher(...)``.
    tol
        Maximum acceptable token-weighted KL between the unpatched and
        patched teacher.
    search
        ``"bisect"`` (default) or ``"linear"`` (geometric ladder).
    token_weights
        One weight tensor per calibration batch, matching the logits
        ``(B, T)`` shape. Use :mod:`substill.profiling.token_weighting`.
        A batch's attention mask, if it has one, multiplies its weights, so
        padding never counts.
    max_rank
        Upper bound on ``k``. Defaults to ``basis.shape[1]``.
    min_rank
        Lower bound on ``k`` (must be >= 1).
    device
        Device on which to run the teacher. Defaults to the teacher's
        current device.

    Returns:
    -------
    (k, kl_curve)
        ``k`` is the chosen rank: one meeting ``tol`` whose rank below misses it (see the
        module docstring); ``max_rank``, with a ``UserWarning``, if even that misses ``tol``.
        ``kl_curve`` is a list of ``(rank_tested, kl)`` pairs, in the order they were
        evaluated, for diagnostics.
    """
    check_choice("search", search, Search)
    if min_rank < 1:
        raise ValueError(f"min_rank must be >= 1, got {min_rank}")
    if basis.dim() != 2:
        raise ValueError(f"basis must be (C, C) or (C, K), got {tuple(basis.shape)}")
    K_full = basis.shape[1]
    if max_rank is None:
        max_rank = K_full
    max_rank = int(min(max_rank, K_full))
    if max_rank < min_rank:
        raise ValueError(f"max_rank ({max_rank}) must be >= min_rank ({min_rank})")

    device = resolve_device(teacher, device)
    with eval_mode(teacher):  # measuring only: the caller's model keeps its mode
        calib_list = list(calib_batches)
        weights_list: list[Tensor | None] | None
        if token_weights is not None:
            weights_list = list(token_weights)
            if len(weights_list) != len(calib_list):
                raise ValueError("token_weights must have the same length as calib_batches")
        else:
            weights_list = None
        masks = [attention_mask_of(b) for b in calib_list]
        if any(m is not None for m in masks):
            weights_list = weights_list or [None] * len(calib_list)
            weights_list = [
                w if m is None else (m.float() if w is None else w * m.to(w))
                for w, m in zip(weights_list, masks, strict=True)
            ]

        # Cache reference logits once.
        ref_logits: list[Tensor] = []
        for batch in calib_list:
            ref_logits.append(_run_teacher(teacher, batch, device).detach())

        def eval_k(k: int) -> float:
            return _score_rank(
                teacher, spec, basis, k, calib_list, device, ref_logits, weights_list
            )

        kl_curve: list[tuple[int, float]] = []

        def score(k: int) -> float:
            s = eval_k(k)
            kl_curve.append((k, s))
            return s

        def bisect(lo: int, hi: int) -> int:
            # lo misses the tolerance (or is below min_rank), hi meets it. Narrow to adjacent
            # ranks: on a KL curve that falls with rank, hi is then the smallest rank meeting
            # it. (Two nearby scores at different ranks say nothing about where the crossing
            # is, so there is no early stop.)
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if score(mid) <= tol:
                    hi = mid
                else:
                    lo = mid
            return hi

        def missed(kl: float) -> tuple[int, list[tuple[int, float]]]:
            # The teacher needs more than max_rank directions here; max_rank is the best on offer.
            warnings.warn(
                f"branch {spec.name!r}: even max_rank={max_rank} misses the KL tolerance "
                f"({kl:.3g} > {tol:.3g}); returning max_rank. Raise max_rank or the tolerance.",
                UserWarning,
                stacklevel=4,  # past this helper, choose_behavioral_rank and no_grad's wrapper
            )
            return max_rank, kl_curve

        if search == "linear":
            # Walk the ladder to the first rung meeting the tolerance, then bisect down to the
            # rung below it, so the answer matches the bisect search.
            ladder = [k for k in _default_ladder(max_rank) if k >= min_rank]
            below, kl = min_rank - 1, float("nan")
            for k in ladder:
                kl = score(k)
                if kl <= tol:
                    return bisect(below, k), kl_curve
                below = k
            return missed(kl)

        if (kl := score(max_rank)) > tol:
            return missed(kl)
        if score(min_rank) <= tol:
            return min_rank, kl_curve
        return bisect(min_rank, max_rank), kl_curve


__all__ = ["choose_behavioral_rank", "Search"]

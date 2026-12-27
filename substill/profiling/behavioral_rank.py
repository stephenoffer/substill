"""Behavioral rank selection — F-ASD's headline novelty.

For a branch with orthonormal basis ``V in R^{C x C}`` (columns sorted
by descending eigenvalue), we choose the smallest rank ``k`` such that
patching the branch activation ``x`` with ``P_k x = V[:, :k] V[:, :k]^T x``
keeps the teacher's next-token log-probability nearly unchanged on a calibration set.

``V`` is usually the eigenbasis of the *centered* covariance, yet ``x`` itself is projected,
not ``mu + P_k (x - mu)``: the student built from the profile carries ``V^T x`` with no mean
offset, so the mean's component outside the basis is lost there too, and the score has to
charge for it.

Concretely the score for a candidate ``k`` is::

    R(k) = sum_t w_t * KL(p_T(.|x_t) || p_T^(k)(.|x_t)) / sum_t w_t

where ``w_t`` are optional per-token weights
(:mod:`substill.profiling.token_weighting`). The returned rank is the
smallest ``k`` with ``R(k) <= tol``.

Supports two searches:

``"bisect"`` (default):
    Monotone bisection on ``[1, max_rank]``. Assumes ``R`` is roughly
    non-increasing in ``k`` (the usual case when eigenvalues are sorted
    descending). The returned :attr:`kl_curve` has one entry per
    tested ``k``.

``"linear"``:
    Walk a geometric ladder of ``k`` values and report the crossing
    point. Preferred when the user wants the full ``kl_curve`` for
    diagnostics.
"""

from __future__ import annotations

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
    """Token-weighted KL(ref || pat): the weighted sum and the total weight."""
    if ref_logits.shape != pat_logits.shape:
        raise ValueError(f"logits shape mismatch: {ref_logits.shape} vs {pat_logits.shape}")
    logp_ref = F.log_softmax(ref_logits, dim=-1)
    logp_pat = F.log_softmax(pat_logits, dim=-1)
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
    """``x`` with its branch channels (the spec's slice, or all) projected onto ``V_k V_k^T``."""
    V = V_k.to(device=x.device, dtype=x.dtype)
    if spec.slice is None:
        return x @ V @ V.T
    a, b = spec.slice
    return torch.cat([x[..., :a], x[..., a:b] @ V @ V.T, x[..., b:]], dim=-1)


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
    """Choose the smallest behavioral rank meeting the KL tolerance.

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
        ``k`` is the chosen rank. ``kl_curve`` is a list of
        ``(rank_tested, kl)`` pairs, in the order they were evaluated,
        for diagnostics.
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

        if search == "linear":
            ladder = _default_ladder(max_rank)
            ladder = [k for k in ladder if k >= min_rank]
            if not ladder or ladder[-1] != max_rank:
                ladder.append(max_rank)
            chosen = max_rank
            for k in ladder:
                score = eval_k(k)
                kl_curve.append((k, score))
                if score <= tol:
                    chosen = k
                    break
            return chosen, kl_curve

        # Bisect on [lo, hi].
        lo, hi = min_rank, max_rank
        score_hi = eval_k(hi)
        kl_curve.append((hi, score_hi))
        if score_hi > tol:
            # Full rank itself doesn't meet tolerance — the teacher *needs* more
            # than `max_rank` directions to preserve its output. Return max_rank
            # as the best feasible answer and flag it via the KL curve so the
            # caller can decide whether to raise `max_rank`.
            return max_rank, kl_curve
        score_lo = eval_k(lo)
        kl_curve.append((lo, score_lo))
        if score_lo <= tol:
            return lo, kl_curve
        # Bisect to adjacent ranks: lo fails the tolerance, hi meets it. That is at most
        # log2(max_rank) more evaluations, and on a KL curve that falls with rank it returns the
        # smallest rank meeting the tolerance. (Two nearby scores at different ranks say nothing
        # about where the crossing is, so there is no early stop.)
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            score_mid = eval_k(mid)
            kl_curve.append((mid, score_mid))
            if score_mid <= tol:
                hi = mid
            else:
                lo = mid
        return hi, kl_curve


__all__ = ["choose_behavioral_rank", "Search"]

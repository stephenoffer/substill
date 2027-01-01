"""Remove individual weights of a linear layer by the signal they carry, and refit the rest.

A linear layer writes ``y = W x``. With the input's Gram matrix ``A = E[x x^T]`` from
calibration data (:class:`~substill.compression.mlp_width.GramRecorder` records it):

* Weight ``W_ij`` adds ``W_ij x_j`` to output ``i``, so the energy it writes is
  ``W_ij^2 A_jj``: the per-weight form of the unit score in :mod:`.mlp_width`. A large weight
  on an input that is always near zero writes nothing; magnitude pruning keeps it anyway.
* Zeroing weights also deletes what they wrote. :func:`prune_refit` lets the kept weights in
  each row absorb that error: it walks the columns in order, and when it zeroes ``W_ij`` it
  moves the error onto row ``i``'s later columns through the inverse Gram matrix (Optimal Brain
  Surgeon in SparseGPT's sequential form; Frantar and Alistarh, 2023). Each step is the best
  correction for ``E||(W - W') x||^2`` with every later column free, but later columns that
  absorbed error can be cut in turn, so the result is an approximation to least squares, not
  its solution: on the final mask a refitted row's error sits above the least-squares optimum
  for that mask (a median 11-34% above it on synthetic correlated inputs 64 and 256 wide, at
  50-70% removed). Which weights go is chosen with the same correction in view:
  ``W_ij^2 / [(A_{j:,j:})^-1]_00``, the inverse of ``A`` restricted to column ``j`` and the
  columns after it. That depends on the column order, equals ``W_ij^2 / [A^-1]_jj`` only for
  the first column, and reduces to the energy score when inputs are uncorrelated.

Zeroed weights save memory and compute only with sparse storage or kernels. ``n:m`` sparsity
(at most ``n`` nonzeros in every ``m`` consecutive inputs, e.g. 2:4) is, on a linear layer, the
pattern GPUs run faster.

Every function here also takes a stack of matrices, ``(..., out, in)`` with Gram matrices
``(..., in, in)``, and prunes each one on its own: the blocks of a grouped convolution or of
packed attention projections (:class:`~substill.compression.matrices.Matrix` gives any layer's
weight in that form).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from substill.compression.mlp_width import _full_precision
from substill.util.device import to_float64


def kept_per_row(sparsity: float, cols: int) -> int:
    """How many of a row's ``cols`` weights pruning to ``sparsity`` keeps.

    The nearest whole number to ``(1 - sparsity) * cols``, a half rounded up (half of 9 keeps
    5), and at least one. :func:`prune_weights` and
    :class:`~substill.compression.gradual.GradualPruner` both count with it, so a row one of them
    pruned to a target is not cut again by the other.
    """
    return max(1, math.floor((1 - sparsity) * cols + 0.5))


def weight_energy(weight: Tensor, gram: Tensor) -> Tensor:
    """The output energy each weight writes, ``W_ij^2 A_jj``, shaped like ``weight``."""
    diag = gram.diagonal(dim1=-2, dim2=-1).float().to(weight.device)
    return weight.float().square() * diag[..., None, :]


def _mask_rows(score: Tensor, k: int, n: int, m: int) -> Tensor:
    """True where a weight is removed: the lowest ``k`` of each row, or n:m groups."""
    if m:
        groups = score.reshape(*score.shape[:-1], -1, m)
        drop = groups.topk(m - n, dim=-1, largest=False).indices
        return (
            torch.zeros_like(groups, dtype=torch.bool).scatter_(-1, drop, True).reshape(score.shape)
        )
    if k == 0:
        return torch.zeros_like(score, dtype=torch.bool)
    drop = score.topk(k, dim=-1, largest=False).indices
    return torch.zeros_like(score, dtype=torch.bool).scatter_(-1, drop, True)


@torch.no_grad()
def prune_weights(
    weight: Tensor,
    gram: Tensor | None,
    sparsity: float = 0.5,
    *,
    n: int = 0,
    m: int = 0,
    how: str = "refit",
    seed: int = 0,
) -> Tensor:
    """Zero weights of ``weight`` (``out x in``, or a stack of them); returns the new weight.

    The result has ``weight``'s shape, dtype and device.

    Every row keeps exactly :func:`kept_per_row` of its weights (or ``n`` of every ``m``), and
    ``sparsity=0`` returns an unchanged copy.

    Args:
        weight: The layer's weight.
        gram: The ``(in, in)`` Gram matrix of its input (one per matrix of a stack). Not used
            by ``how="magnitude"`` or ``"random"``.
        sparsity: Fraction of each row's weights to zero (ignored when ``m`` is set).
        n: With ``m``, the most nonzero weights kept in each group of ``m``.
        m: Group width for n:m sparsity (0: unstructured, by ``sparsity``).
        how: ``"refit"`` (SparseGPT's sequential score, kept weights refitted; :func:`prune_refit`),
            ``"energy"`` (lowest ``W_ij^2 A_jj`` zeroed, no refit), ``"magnitude"`` (lowest
            ``|W_ij|`` zeroed) or ``"random"``.
        seed: For ``how="random"``.

    Raises:
        ValueError: On an unknown ``how``, a sparsity outside [0, 1), an ``m`` that does not
            divide the input width, or ``n`` without ``m``.
    """
    if not 0 <= sparsity < 1:
        raise ValueError("sparsity must be in [0, 1)")
    if (m or n) and (not m or weight.shape[-1] % m or not 0 < n < m):
        raise ValueError("n:m needs 0 < n < m and m dividing the input width")
    if how == "refit":
        return prune_refit(weight, gram, sparsity, n=n, m=m)
    if how == "energy":
        score = weight_energy(weight, gram)
    elif how == "magnitude":
        score = weight.float().abs()
    elif how == "random":
        g = torch.Generator().manual_seed(seed)
        score = torch.rand(weight.shape, generator=g).to(weight.device)
    else:
        raise ValueError(f"unknown how: {how!r}")
    cols = weight.shape[-1]
    return weight.masked_fill(_mask_rows(score, cols - kept_per_row(sparsity, cols), n, m), 0)


def _score(W: Tensor, d: Tensor, dead: Tensor) -> Tensor:
    """OBS removal cost ``W_ij^2 / d_j^2``; an input that never fired costs nothing to cut."""
    return (W.square() / d.square()[:, None, :]).masked_fill(dead[:, None, :], 0)


def _inverse_cholesky(H: Tensor, damp: float) -> Tensor:
    """Upper Cholesky factor of ``(H + damp * mean(diag) I)^-1``, per matrix of a stack ``H``.

    A wide layer's Gram matrix can be too ill-conditioned for float32 (Qwen2.5-7B's
    18,944-wide down-projection was); where float64 fails too, the damping grows tenfold. The
    factoring runs where float64 is available (the CPU, for an Apple GPU), and the factor comes
    back on ``H``'s device in its dtype.
    """
    if H.dim() == 2:
        return _inverse_cholesky(H[None], damp)[0]
    H64 = to_float64(H)
    mean = H64.diagonal(dim1=-2, dim2=-1).mean(-1)
    eye = torch.eye(H.shape[-1], dtype=H64.dtype, device=H64.device)
    out, todo = torch.empty_like(H64), torch.arange(len(H64), device=H64.device)
    for scale in (1, 10, 100):
        L, info = torch.linalg.cholesky_ex(
            H64[todo] + (scale * damp * mean[todo])[:, None, None] * eye
        )
        U, info_u = torch.linalg.cholesky_ex(torch.cholesky_inverse(L), upper=True)
        ok = (info == 0) & (info_u == 0)
        out[todo[ok]] = U[ok]
        todo = todo[~ok]
        if not len(todo):
            return out.to(H.device, H.dtype)
    raise torch.linalg.LinAlgError("Gram matrix is not positive definite even with 100x damping")


@torch.no_grad()
def prune_refit(
    weight: Tensor,
    gram: Tensor,
    sparsity: float = 0.5,
    *,
    n: int = 0,
    m: int = 0,
    block: int = 128,
    damp: float = 0.01,
) -> Tensor:
    """Zero weights by SparseGPT's sequential score and correct the kept ones for the error.

    With ``H = A + lam I`` (``lam`` is ``damp`` times the mean of ``A``'s diagonal over the
    inputs that fired, so the cut does not depend on ``A``'s overall scale) and ``U`` the upper
    Cholesky factor of ``H^-1``, weight ``W_ij`` scores ``W_ij^2 / U_jj^2``, where
    ``U_jj^2 = [(H_{j:,j:})^-1]_00`` and ``W`` holds the weights as the earlier columns' updates
    left them. This is SparseGPT's sequential form: it depends on the column order and equals
    ``W_ij^2 / [H^-1]_jj`` only for the first column. Each cut's error moves onto the row's
    later columns through ``U`` (see the module's description; the result approximates least
    squares on the final mask, it does not solve it).

    Masks are chosen ``block`` columns at a time (every ``m`` columns for n:m, with ``block``
    rounded down to a multiple of ``m``). Every row takes the same share of its
    ``K = in - kept_per_row(sparsity, in)`` cuts in each block,
    ``floor(K * end / in) - floor(K * start / in)``, so the shares add up to exactly that count
    for any block size; SparseGPT instead sets one threshold per block across all rows, so its
    rows lose different numbers of weights. An input that never fired in calibration
    (``A_jj = 0``) writes nothing, so its weights are cut first; beyond the budget they are left
    as they are. A stack ``(..., out, in)`` with Gram matrices ``(..., in, in)`` is pruned
    matrix by matrix, in one batched pass.

    A block's mask is chosen before its updates move the weights. Where ``A`` is singular or
    nearly so (a LayerNorm whose bias is zero centres its output, so each input vector sums to
    zero), the first update can move the later weights so far that the mask no longer fits
    them. So each row ends as whichever does better on the damped objective the refit
    minimizes, ``(w - W) H (w - W)^T``: the refitted row, or the row with its lowest
    ``W_ij^2 A_jj`` cut and nothing refitted at all. The refitted row usually wins on wide
    layers, but not always: pruning Qwen2.5-0.5B to 70%, 144 rows ended as the plain cut, most
    of them in its 896-wide attention output projections.
    """
    if block < 1:
        raise ValueError(f"block must be >= 1, got {block}")
    cols = weight.shape[-1]
    if m or n:
        if not m or cols % m or not 0 < n < m:
            raise ValueError("n:m needs 0 < n < m and m dividing the input width")
        block = m * max(1, block // m)
    elif not 0 <= sparsity < 1:
        raise ValueError("sparsity must be in [0, 1)")
    elif sparsity == 0:
        return weight.detach().clone()
    dev = weight.device
    # Contiguous copies: a transposed weight (GPT-2's Conv1D) sliced and updated in place
    # aborts on an Apple GPU (torch 2.2's MPS slicing of non-contiguous views).
    W0 = weight.detach().to(dev, torch.float32).reshape(-1, *weight.shape[-2:]).contiguous()
    W = W0.clone()
    cuts = cols - kept_per_row(sparsity, cols)
    H = (
        gram.to(dev, torch.float32)
        .reshape(-1, cols, cols)
        .clone(memory_format=torch.contiguous_format)
    )
    energy = H.diagonal(dim1=-2, dim2=-1).clone()
    # Inputs that never fire: their weights write nothing, and once H has no off-diagonal
    # entries for them their removal moves no other weight.
    dead = energy == 0
    # The damping is a share of the mean energy of the inputs that fired. A dead input's diagonal
    # stands in at that mean, so it neither moves the mean nor ties the cut to the Gram's scale.
    live = (~dead).sum(-1, keepdim=True)
    mean = torch.where(live > 0, energy.mean(-1, keepdim=True) * (cols / live.clamp(min=1)), 1.0)
    H.diagonal(dim1=-2, dim2=-1).copy_(torch.where(dead, mean, energy))
    Hinv = _inverse_cholesky(H, damp)
    with _full_precision(dev):  # float32 products in float32, under autocast or TF32 too
        for i1 in range(0, cols, block):
            i2 = min(i1 + block, cols)
            W1, Hinv1 = W[..., i1:i2].clone(), Hinv[:, i1:i2, i1:i2]
            err = torch.zeros_like(W1)
            d = Hinv1.diagonal(dim1=-2, dim2=-1)
            dead1 = dead[:, i1:i2]
            k = cuts * i2 // cols - cuts * i1 // cols
            mask = None if m else _mask_rows(_score(W1, d, dead1), k, 0, 0)
            for i in range(i2 - i1):
                if m and i % m == 0:  # scored on the weights as the earlier columns left them
                    part = _score(W1[..., i : i + m], d[:, i : i + m], dead1[:, i : i + m])
                    piece = _mask_rows(part, 0, n, m)
                    mask = torch.zeros_like(W1, dtype=torch.bool) if mask is None else mask
                    mask[..., i : i + m] = piece
                w = W1[..., i]
                q = w.masked_fill(mask[..., i], 0)
                e = (w - q) / d[:, i, None]
                W1[..., i:] -= e[..., None] * Hinv1[:, None, i, i:]
                W1[..., i] = q
                err[..., i] = e
            W[..., i1:i2] = W1
            W[..., i2:] -= err @ Hinv[:, i1:i2, i2:]
        plain = W0.masked_fill(_mask_rows(W0.square() * energy[:, None, :], cuts, n, m), 0)
        H.diagonal(dim1=-2, dim2=-1).copy_(energy + damp * mean)  # the damping the solve used
        worse = _cost(W - W0, H) > _cost(plain - W0, H)
    W = torch.where(worse[..., None], plain, W)
    return W.reshape(weight.shape).to(weight.dtype)


def _cost(d: Tensor, H: Tensor) -> Tensor:
    """``d_r H d_r^T`` for each row ``d_r`` of each matrix of a stack."""
    return ((d @ H) * d).sum(-1)

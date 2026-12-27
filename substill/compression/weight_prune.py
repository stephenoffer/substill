"""Remove individual weights of a linear layer by the signal they carry, and refit the rest.

A linear layer writes ``y = W x``. With the input's Gram matrix ``A = E[x x^T]`` from
calibration data (:class:`~substill.compression.mlp_width.GramRecorder` records it):

* Weight ``W_ij`` adds ``W_ij x_j`` to output ``i``, so the energy it writes is
  ``W_ij^2 A_jj``: the per-weight form of the unit score in :mod:`.mlp_width`. A large weight
  on an input that is always near zero writes nothing; magnitude pruning keeps it anyway.
* Zeroing weights also deletes what they wrote. :func:`prune_refit` lets the kept weights in
  each row absorb that error: it walks the columns in order, and when it zeroes ``W_ij`` it
  moves the error onto row ``i``'s later columns through the inverse Gram matrix, the optimal
  correction for ``E||(W - W') x||^2`` (Optimal Brain Surgeon, in SparseGPT's column order;
  Frantar and Alistarh, 2023). Which weights go is chosen with the same correction in view:
  ``W_ij^2 / [A^-1]_jj``, which reduces to the energy score when inputs are uncorrelated.

Zeroed weights save memory and compute only with sparse storage or kernels. ``n:m`` sparsity
(at most ``n`` nonzeros in every ``m`` consecutive inputs, e.g. 2:4) is the pattern GPUs run
faster.
"""

from __future__ import annotations

import torch
from torch import Tensor


def weight_energy(weight: Tensor, gram: Tensor) -> Tensor:
    """The output energy each weight writes, ``W_ij^2 A_jj``, shaped like ``weight``."""
    return weight.float().square() * gram.diagonal().float().to(weight.device)


def _mask_rows(score: Tensor, k: int, n: int, m: int) -> Tensor:
    """True where a weight is removed: the lowest ``k`` of each row, or n:m groups."""
    if m:
        groups = score.reshape(score.shape[0], -1, m)
        drop = groups.topk(m - n, dim=-1, largest=False).indices
        return (
            torch.zeros_like(groups, dtype=torch.bool).scatter_(-1, drop, True).reshape(score.shape)
        )
    if k == 0:
        return torch.zeros_like(score, dtype=torch.bool)
    drop = score.topk(k, dim=1, largest=False).indices
    return torch.zeros_like(score, dtype=torch.bool).scatter_(1, drop, True)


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
    """Zero weights of ``weight`` (``out x in``); returns the new weight, same dtype and device.

    Every row loses exactly ``int(sparsity * in)`` weights (or keeps ``n`` of every ``m``), and
    ``sparsity=0`` returns an unchanged copy.

    Args:
        weight: The layer's weight.
        gram: The ``(in, in)`` Gram matrix of its input. Not used by ``how="magnitude"`` or
            ``"random"``.
        sparsity: Fraction of each row's weights to zero (ignored when ``m`` is set).
        n: With ``m``, the most nonzero weights kept in each group of ``m``.
        m: Group width for n:m sparsity (0: unstructured, by ``sparsity``).
        how: ``"refit"`` (energy-guided choice, kept weights refitted; :func:`prune_refit`),
            ``"energy"`` (lowest ``W_ij^2 A_jj`` zeroed, no refit), ``"magnitude"`` (lowest
            ``|W_ij|`` zeroed) or ``"random"``.
        seed: For ``how="random"``.

    Raises:
        ValueError: On an unknown ``how``, a sparsity outside [0, 1), or an ``m`` that does not
            divide the input width.
    """
    if not 0 <= sparsity < 1:
        raise ValueError("sparsity must be in [0, 1)")
    if m and (weight.shape[1] % m or not 0 < n < m):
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
    return weight.masked_fill(_mask_rows(score, int(sparsity * weight.shape[1]), n, m), 0)


def _score(W: Tensor, d: Tensor, dead: Tensor) -> Tensor:
    """OBS removal cost ``W_ij^2 / d_j^2``; an input that never fired costs nothing to cut."""
    return (W.square() / d.square()).masked_fill(dead, 0)


def _inverse_cholesky(H: Tensor, damp: float) -> Tensor:
    """Upper Cholesky factor of ``(H + damp * mean(diag) I)^-1``, in float64.

    A wide layer's Gram matrix can be too ill-conditioned for float32 (Qwen2.5-7B's
    18,944-wide down-projection was); if float64 fails too, the damping grows tenfold.
    """
    H64 = H.double()
    mean = H64.diagonal().mean()
    for scale in (1, 10, 100):
        L, info = torch.linalg.cholesky_ex(
            H64 + scale * damp * mean * torch.eye(len(H64), dtype=H64.dtype, device=H64.device)
        )
        if info == 0:
            U, info = torch.linalg.cholesky_ex(torch.cholesky_inverse(L), upper=True)
            if info == 0:
                return U.to(H.dtype)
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
    """Zero weights chosen by ``W_ij^2 / [A^-1]_jj`` and correct the kept ones for the error.

    Masks are chosen ``block`` columns at a time (every ``m`` columns for n:m, with ``block``
    rounded down to a multiple of ``m``). Each block takes its share of the row's
    ``int(sparsity * in)`` cuts, ``floor(K * end / in) - floor(K * start / in)``, so the shares
    add up to exactly that count for any block size. An input that never fired in calibration
    (``A_jj = 0``) writes nothing, so its weights are cut first; beyond the budget they are left
    as they are. ``damp`` adds that fraction of the mean diagonal to ``A`` before inverting.
    """
    if block < 1:
        raise ValueError(f"block must be >= 1, got {block}")
    cols = weight.shape[1]
    if m:
        if cols % m or not 0 < n < m:
            raise ValueError("n:m needs 0 < n < m and m dividing the input width")
        block = m * max(1, block // m)
    elif not 0 <= sparsity < 1:
        raise ValueError("sparsity must be in [0, 1)")
    elif sparsity == 0:
        return weight.detach().clone()
    dev = weight.device
    W = weight.detach().to(dev, torch.float32).clone()
    cuts = int(sparsity * cols)
    H = gram.to(dev, torch.float32).clone()
    # Inputs that never fire: their weights write nothing, and once H has no off-diagonal
    # entries for them their removal moves no other weight.
    dead = H.diagonal() == 0
    H[dead, dead] = 1
    Hinv = _inverse_cholesky(H, damp)
    for i1 in range(0, cols, block):
        i2 = min(i1 + block, cols)
        W1, Hinv1 = W[:, i1:i2].clone(), Hinv[i1:i2, i1:i2]
        err = torch.zeros_like(W1)
        d = Hinv1.diagonal()
        dead1 = dead[i1:i2]
        k = cuts * i2 // cols - cuts * i1 // cols
        mask = None if m else _mask_rows(_score(W1, d, dead1), k, 0, 0)
        for i in range(i2 - i1):
            if m and i % m == 0:  # scored on the weights as the earlier columns left them
                part = _score(W1[:, i : i + m], d[i : i + m], dead1[i : i + m])
                piece = _mask_rows(part, 0, n, m)
                mask = torch.zeros_like(W1, dtype=torch.bool) if mask is None else mask
                mask[:, i : i + m] = piece
            w = W1[:, i]
            q = w.masked_fill(mask[:, i], 0)
            e = (w - q) / d[i]
            W1[:, i:] -= e[:, None] * Hinv1[i, i:][None, :]
            W1[:, i] = q
            err[:, i] = e
        W[:, i1:i2] = W1
        W[:, i2:] -= err @ Hinv[i1:i2, i2:]
    return W.to(weight.dtype)

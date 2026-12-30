"""Block-diagonal per-head sparse correction.

The absorbed-init weight ``W_S = V_out^T W_T V_in`` sees the teacher's weight only
through the bases: what ``W_T`` does outside ``span(V_in)`` and ``span(V_out)`` is lost.

This module adds a structured-sparse term to a square linear::

    W = W_base + BlockDiag(S_1, …, S_H)

where each ``S_h ∈ R^{d_h × d_h}`` is dense within one head's coordinates and zero
across heads. Cost: ``H · d_h² = d · d_h`` parameters per linear, for a square linear of
width ``d = H · d_h``. For a 2048-wide, 16-head student that's ``2048 * 128 = 262K`` extra
parameters per square linear (``CorrectedLinear`` and the factored modules require
``in == out``, which rules out the FFN projections); it is separate from the bases, so it
is easy to ablate.

What it can and cannot recover depends on the coordinates it acts in:

- In the **student's** coordinates (:class:`CorrectedLinear` on an absorbed student,
  :class:`~substill.compression.factored_linear.TeacherFactoredLinear`'s correction), it
  adds capacity *inside* the retained subspace only. It cannot recover directions outside
  it: the student's input is already ``V_in^T x``. Nor is there a projected residual to warm
  start it from: for orthonormal bases
  ``V_out^T (W_T - V_out V_out^T W_T V_in V_in^T) V_in = 0`` identically.
- In the **teacher's** coordinates
  (:class:`~substill.compression.factored_linear.FactoredLinear`'s correction), it acts on
  the full input and can hold the head-diagonal blocks of the residual
  ``W_T - V_out V_out^T W_T V_in V_in^T``, part of what the projection lost.

Initialization: zeros, so the model starts at its base weight and the correction grows
during distillation. :meth:`BlockDiagonalCorrection.warm_init_from_residual` copies the
diagonal blocks of a residual, which is only nonzero in the teacher's coordinates.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class BlockDiagonalCorrection(nn.Module):
    """Per-head block-diagonal residual ``S = BlockDiag(S_1, …, S_H)``.

    Stored as a single dense tensor of shape ``(num_heads, d_head, d_head)``
    rather than a true block-diagonal matrix; this is faster on GPU and the
    forward path applies it head-wise.

    ``forward(x)`` computes::

        x : (..., num_heads * d_head)         input
        x_h : (..., num_heads, d_head)         reshape
        y_h : (..., num_heads, d_head) = einsum('...hi,hij->...hj', x_h, S)
        y : (..., num_heads * d_head)          flatten back

    For per-head FFN intermediate dimensions where ``num_heads`` doesn't
    naturally apply, set ``num_heads=1`` and ``d_head=intermediate_size``;
    the correction degenerates to a single dense matrix (full-rank residual).

    Parameters
    ----------
    num_heads : int
    d_head : int
    init : str
        ``"zero"`` (default) starts the correction at zero; the absorbed weight
        is the entire student weight at init. ``"random"`` initialises with
        small Gaussian noise (rarely useful; mostly for ablation).
    """

    def __init__(
        self,
        num_heads: int,
        d_head: int,
        *,
        init: str = "zero",
    ):
        super().__init__()
        if num_heads < 1 or d_head < 1:
            raise ValueError(f"num_heads and d_head must be >= 1, got {num_heads}, {d_head}")
        self.num_heads = num_heads
        self.d_head = d_head
        self.weight = nn.Parameter(torch.empty(num_heads, d_head, d_head))
        self._init(init)

    def _init(self, init: str) -> None:
        with torch.no_grad():
            if init == "zero":
                self.weight.zero_()
            elif init == "random":
                nn.init.normal_(self.weight, std=0.02)
            else:
                raise ValueError(f"unknown init {init!r}")

    def forward(self, x: Tensor) -> Tensor:
        d_in = self.num_heads * self.d_head
        if x.shape[-1] != d_in:
            raise ValueError(
                f"BlockDiagonalCorrection: expected last dim {d_in}, got {x.shape[-1]}"
            )
        leading = x.shape[:-1]
        x_h = x.view(*leading, self.num_heads, self.d_head)
        # Per-head matmul: y_h[h, i] = sum_j x_h[h, j] * S[h, j, i]
        y_h = torch.einsum("...hi,hij->...hj", x_h, self.weight)
        return y_h.reshape(*leading, d_in)

    def dense(self) -> Tensor:
        """Return the correction as one ``(out, in)`` Linear weight.

        ``x @ dense().T`` equals ``forward(x)``: ``forward`` computes ``y_h = x_h @ S_h``, so
        each block enters a Linear weight as ``S_h^T``. Folding ``S_h`` itself is right only
        for symmetric blocks.
        """
        return torch.block_diag(*self.weight.transpose(-1, -2))

    def extra_repr(self) -> str:
        return f"num_heads={self.num_heads}, d_head={self.d_head}"

    @torch.no_grad()
    def warm_init_from_residual(
        self,
        teacher_weight: Tensor,
        absorbed_weight: Tensor,
        *,
        layout: str = "linear",
    ) -> None:
        """Set each block to the matching diagonal block of ``teacher_weight - absorbed_weight``.

        Both are ``(out, in)`` Linear weights, ``num_heads * d_head`` square, in the
        coordinates this correction acts in; afterwards ``x @ dense().T`` applies the
        residual's head-diagonal blocks. That is useful in the teacher's coordinates:
        :class:`~substill.compression.factored_linear.FactoredLinear` with ``W_T`` and its
        ``effective_weight()`` before the correction, ``V_out V_out^T W_T V_in V_in^T``.
        In the student's coordinates it gives zero: the student-space view of ``W_T`` is
        ``V_out^T W_T V_in``, the absorbed weight itself (see the module docstring).

        Raises ``ValueError`` when the shapes differ or are not ``num_heads * d_head``
        square, or for a ``layout`` other than ``"linear"``.
        """
        width = self.num_heads * self.d_head
        if layout != "linear":
            raise ValueError(f"only layout='linear' weights are supported, got {layout!r}")
        if teacher_weight.shape != (width, width) or absorbed_weight.shape != (width, width):
            raise ValueError(
                f"expected two ({width}, {width}) weights, got {tuple(teacher_weight.shape)} "
                f"and {tuple(absorbed_weight.shape)}"
            )
        r = (teacher_weight - absorbed_weight).view(
            self.num_heads, self.d_head, self.num_heads, self.d_head
        )
        # Diagonal blocks r[h, :, h, :] are (out, in); S_h acts as x @ S_h, i.e. (in, out).
        for h in range(self.num_heads):
            self.weight[h].copy_(r[h, :, h, :].T)

    def num_extra_params(self) -> int:
        return int(self.weight.numel())


class CorrectedLinear(nn.Module):
    """A drop-in replacement for ``nn.Linear`` that adds a block-diagonal correction.

    ``y = x @ W^T + b + BlockDiag-correction(x)``

    This is what a square student linear (``in == out``) becomes after the
    block-diagonal correction is applied. The base linear's weight is the
    absorbed-init projection; the correction, in the student's coordinates, is trained in
    addition and adds capacity inside the retained subspace only (see the module docstring).

    Construct with the same args as ``nn.Linear``, plus the head structure.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        num_heads: int,
        d_head: int,
        bias: bool = True,
        correction_init: str = "zero",
    ):
        super().__init__()
        if num_heads * d_head != in_features:
            raise ValueError(
                f"num_heads * d_head = {num_heads * d_head} must equal in_features = {in_features}"
            )
        if num_heads * d_head != out_features:
            raise ValueError(
                f"num_heads * d_head = {num_heads * d_head} must equal "
                f"out_features = {out_features} "
                f"(use a separate correction module for non-square linears)"
            )
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.correction = BlockDiagonalCorrection(num_heads, d_head, init=correction_init)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear(x) + self.correction(x)


__all__ = ["BlockDiagonalCorrection", "CorrectedLinear"]

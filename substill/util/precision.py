"""Float32 master weights, for training a bf16 or fp16 model with a stock optimizer."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import Tensor

HALF = (torch.float16, torch.bfloat16)


class Float32Masters:
    """Float32 copies of a model's half-precision parameters, for an optimizer to step.

    At a fine-tuning learning rate an AdamW update is below bfloat16's resolution for many
    weights (at 5e-5, for every norm gain near 1 and about half of weights near 0.02), so a
    half-precision weight updated in place barely moves or never does. The model keeps its
    dtype and runs its forward and backward in it; the optimizer steps the float32 copies.
    Build the optimizer on :meth:`params`, call :meth:`take_grads` after ``backward`` and
    :meth:`write_back` after ``step``. The copies take 4 bytes per half-precision weight and
    AdamW's state on them 8 more. Other parameters pass through unchanged.
    """

    def __init__(self, params: Iterable[Tensor]):
        self._pairs = {
            p: p.detach().float().requires_grad_(True) for p in params if p.dtype in HALF
        }

    def params(self, params: Iterable[Tensor]) -> list[Tensor]:
        """``params`` with each half-precision one replaced by its float32 copy."""
        return [self._pairs.get(p, p) for p in params]

    def take_grads(self) -> None:
        """Move each half-precision gradient onto its copy, in float32."""
        for p, master in self._pairs.items():
            master.grad = None if p.grad is None else p.grad.float()
            p.grad = None

    @torch.no_grad()
    def write_back(self) -> None:
        """Round the stepped copies into the model's weights."""
        for p, master in self._pairs.items():
            p.copy_(master)

    @torch.no_grad()
    def reload(self) -> list[Tensor]:
        """Take weights edited in place since :meth:`write_back`; return their copies.

        Each returned copy now holds its weight's new value; an optimizer state kept for the
        old value (AdamW's moments) is the caller's to reset.
        """
        changed = []
        for p, master in self._pairs.items():
            if not torch.equal(p, master.to(p.dtype)):
                master.copy_(p)
                changed.append(master)
        return changed


__all__ = ["Float32Masters"]

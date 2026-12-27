"""Prune while training: cut each layer a little at a time, by the activity its weights carry.

Pruning once and then training (prune-then-distill) asks the survivors to recover from the
whole cut at once. :class:`GradualPruner` cuts during training instead: start from a model
pruned part of the way with :func:`~substill.compression.weight_prune.prune_weights`, then
call :meth:`GradualPruner.step` after every optimizer step. Every ``every`` steps during the
first ``ramp`` of training, each row of each layer loses its least active weights, until the
layer reaches its target on Zhu and Gupta's (2017) cubic schedule: large cuts early, small
ones late, so the last cuts land on a model that has already adapted.

A weight's activity is ``|W_ij| sqrt(E[x_j^2])``, with ``E[x_j^2]`` measured on the training
batches since the previous cut: the signal it carried lately, not what it carried before
training began. Within a layer, every row keeps the same share. Cut weights stay at zero:
their gradients are masked and the optimizer's per-weight state for them is cleared.

Measured (3,000 steps of forward-KL distillation to 70% of every decoder linear layer's
weights removed, from 50%; the user guide has the setup): against pruning to 70% once and then
distilling with the same steps, quality kept rose from 58.1-59.1% to 62.3-67.2% on
Qwen2.5-0.5B and from 56.1-56.2% to 57.4-58.9% on Llama-3.2-1B (two runs against ten, and
two against seven), with lower WikiText-2 perplexity on both. Giving each layer its own target
from :func:`~substill.compression.allocation.layer_sparsities` (each layer starting 20 points
below its own target) raised the mean from 65.0% to 67.0% on Qwen2.5-0.5B and from 58.1% to
60.9% on Llama-3.2-1B (three orders of the training data), with lower perplexity than every
run with equal targets (24.3-24.5 against 26.6-27.6, and 23.6-23.7 against 25.2-25.4).

Example::

    pruner = GradualPruner(linears, sparsity=0.7, steps=3000)  # or one target per layer
    for batch in loader:
        loss(model, batch).backward()
        optimizer.step()
        optimizer.zero_grad()
        pruner.step(optimizer)
    pruner.remove()
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn


def cubic_sparsity(step: int, ramp: int, start: float, target: float) -> float:
    """Zhu and Gupta's schedule: ``start`` at step 0, ``target`` from step ``ramp`` on."""
    return target + (start - target) * (1 - min(1.0, step / ramp)) ** 3


def keep_most_active(mask: Tensor, activity: Tensor, keep: int) -> Tensor:
    """The new mask: each row keeps its ``keep`` most active weights among those in ``mask``."""
    act = activity.masked_fill(~mask, -math.inf)
    return torch.zeros_like(mask).scatter_(1, act.topk(keep, dim=1).indices, True)


class GradualPruner:
    """Holds each layer's mask and cuts on a cubic schedule during training.

    Args:
        linears: The layers to prune, already pruned to their starting sparsity (their zero
            weights are the starting mask).
        sparsity: Each layer's final share of zero weights: one value for all, or one per
            layer (for example from :func:`~substill.compression.allocation.layer_sparsities`).
        steps: Optimizer steps in the whole run.
        ramp: Share of ``steps`` spent pruning; the masks are fixed after it.
        every: Steps between cuts.
        start: Each layer's starting sparsity on the schedule. Default: the share of its
            weights that are zero now.

    Raises:
        ValueError: If a target is outside [0, 1), below its layer's start, or ``sparsity``
            does not have one value per layer.
    """

    def __init__(
        self,
        linears: Sequence[nn.Linear],
        sparsity: float | Sequence[float],
        steps: int,
        *,
        ramp: float = 0.6,
        every: int = 100,
        start: float | Sequence[float] | None = None,
    ):
        self.linears = list(linears)
        n = len(self.linears)
        self.targets = self._per_layer(sparsity, n, "sparsity")
        self.masks = [lin.weight != 0 for lin in self.linears]
        if start is None:
            self.starts = [1 - m.float().mean().item() for m in self.masks]
        else:
            self.starts = self._per_layer(start, n, "start")
        for t, s in zip(self.targets, self.starts, strict=True):
            if not 0 <= t < 1 or t < s - 1e-6:
                raise ValueError(f"each target must be in [start, 1), got {t} from {s}")
        self.ramp = max(1, round(ramp * steps))
        self.every = every
        self.t = 0
        self.log: list[dict] = []
        self.energy = [
            torch.zeros(lin.in_features, device=lin.weight.device) for lin in self.linears
        ]
        self._handles = []
        for i, lin in enumerate(self.linears):
            self._handles.append(lin.register_forward_pre_hook(self._record(i)))
            self._handles.append(lin.weight.register_hook(self._mask_grad(i)))

    @staticmethod
    def _per_layer(value, n: int, name: str) -> list[float]:
        if isinstance(value, (int, float)):
            return [float(value)] * n
        value = [float(v) for v in value]
        if len(value) != n:
            raise ValueError(f"{name} needs one value per layer: {n}, got {len(value)}")
        return value

    def _record(self, i: int):
        def hook(module, args):
            if module.training:
                x = args[0].detach()
                self.energy[i] += x.float().square().reshape(-1, x.shape[-1]).sum(0)

        return hook

    def _mask_grad(self, i: int):
        return lambda g: g.masked_fill(~self.masks[i], 0)

    @torch.no_grad()
    def step(self, optimizer: torch.optim.Optimizer | None = None) -> None:
        """Count one optimizer step, and cut if one is due. Call it after ``optimizer.step()``.

        Pass the optimizer so that its per-weight state (Adam's moments) for cut weights is
        cleared; without it a cut weight's momentum could move it off zero.
        """
        self.t += 1
        if self.t % self.every or self.t > self.ramp:
            return
        kept = total = 0
        for i, lin in enumerate(self.linears):
            w = lin.weight
            sparsity = cubic_sparsity(self.t, self.ramp, self.starts[i], self.targets[i])
            keep = max(1, round((1 - sparsity) * lin.in_features))
            new = keep_most_active(self.masks[i], w.abs() * self.energy[i].sqrt(), keep)
            w.mul_(new)
            if optimizer is not None:
                for buf in optimizer.state.get(w, {}).values():
                    if torch.is_tensor(buf) and buf.shape == w.shape:
                        buf.mul_(new)
            self.masks[i] = new
            self.energy[i].zero_()
            kept += int(new.sum())
            total += new.numel()
        self.log.append({"step": self.t, "sparsity": 1 - kept / total})

    def remove(self) -> None:
        """Remove the hooks; the weights keep their zeros."""
        for h in self._handles:
            h.remove()
        self._handles = []


__all__ = ["GradualPruner", "cubic_sparsity", "keep_most_active"]

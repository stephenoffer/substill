"""Prune while training: cut each layer a little at a time, by the activity its weights carry.

Pruning once and then training (prune-then-distill) asks the survivors to recover from the
whole cut at once. :class:`GradualPruner` cuts during training instead: start from a model
pruned part of the way with :func:`~substill.compression.weight_prune.prune_weights`, then
call :meth:`GradualPruner.step` after every optimizer step. Every ``every`` steps during the
first ``ramp`` of training, and once more at the end of it, each row of each layer loses its
least active weights, until the layer reaches its target on Zhu and Gupta's (2017) cubic
schedule: large cuts early, small ones late, so the last cuts land on a model that has
already adapted.

A weight's activity is ``|W_ij| sqrt(E[x_j^2])``, with ``E[x_j^2]`` measured on the training
batches since the previous cut (on their real tokens, when :attr:`GradualPruner.mask` is set):
the signal it carried lately, not what it carried before training began. Within a layer,
every row keeps the same share (a row with fewer live weights keeps them all, and the other
rows hold the difference). Cut weights stay at zero: their
gradients are masked, they are set back to zero after every step, and the optimizer's
per-weight state for them is cleared.

Any layer :mod:`~substill.compression.matrices` describes can be pruned this way: a
convolution's rows are its output channels and its inputs are patches, an attention module's
projections and a recurrent layer's gates are pruned like linear layers (the recurrent layer
then trains through a slower step-by-step forward, see :class:`~.matrices.watch`).

Measured (3,000 steps of forward-KL distillation to 70% of every decoder linear layer's
weights removed, from 50%; the user guide has the setup): against pruning to 70% once and then
distilling with the same steps, quality kept rose from 58.1-59.1% to 62.3-67.2% on
Qwen2.5-0.5B and from 56.1-56.2% to 57.4-58.9% on Llama-3.2-1B (two runs against ten, and
two against seven), with lower WikiText-2 perplexity on both. Giving each layer its own target
from :func:`~substill.compression.allocation.layer_sparsities` (each layer starting 20 points
below its own target) raised the mean from 65.0% to 67.0% on Qwen2.5-0.5B and from 58.1% to
60.8% on Llama-3.2-1B (three orders of the training data), with lower perplexity than every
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

from substill.compression.matrices import Matrix, _real_rows, as_matrices, watch
from substill.compression.weight_prune import kept_per_row


def cubic_sparsity(step: int, ramp: int, start: float, target: float) -> float:
    """Zhu and Gupta's schedule: ``start`` at step 0, ``target`` from step ``ramp`` on."""
    return target + (start - target) * (1 - min(1.0, step / ramp)) ** 3


def keep_most_active(mask: Tensor, activity: Tensor, keep: int) -> Tensor:
    """The new mask: each row keeps its ``keep`` most active weights among those in ``mask``.

    Never revives a weight outside ``mask``. A row with fewer than ``keep`` live weights keeps
    them all, and the survivors it cannot hold go to the rows that can, as evenly as their live
    weights allow (earlier rows first on a tie), so the layer keeps ``keep`` per row in total
    whenever it has that many live weights.
    """
    live = mask.sum(1)
    act = activity.masked_fill(~mask, -math.inf)
    if int(live.min()) >= keep:
        return torch.zeros_like(mask).scatter_(1, act.topk(keep, dim=1).indices, True)
    total = min(keep * len(mask), int(live.sum()))
    # The largest per-row cap whose capped counts still fit in `total` (at least `keep`)...
    lo, hi = keep, int(live.max())
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if int(live.clamp_max(mid).sum()) <= total else (lo, mid - 1)
    quota = live.clamp_max(lo)
    # ...then one more survivor for each of the first rows that can take it, until they add up.
    room = live > lo
    quota += room & (room.cumsum(0) <= total - int(quota.sum()))
    order = act.argsort(dim=1, descending=True, stable=True)
    ranks = torch.arange(mask.shape[1], device=mask.device)
    return torch.zeros_like(mask).scatter_(1, order, ranks[None, :] < quota[:, None])


class GradualPruner:
    """Holds each layer's mask and cuts on a cubic schedule during training.

    Args:
        linears: The layers to prune, already pruned to their starting sparsity (their zero
            weights are the starting mask): modules, whose weight matrices
            :func:`~substill.compression.matrices.find` gives (one for a linear layer or a
            convolution, several for attention or a recurrent layer), or
            :class:`~substill.compression.matrices.Matrix` objects.
        sparsity: Each matrix's final share of zero weights: one value for all, or one per
            matrix (for example from :func:`~substill.compression.allocation.layer_sparsities`).
        steps: Optimizer steps in the whole run.
        ramp: Share of ``steps`` spent pruning; the masks are fixed after it.
        every: Steps between cuts.
        start: Each layer's starting sparsity on the schedule. Default: the share of its
            weights that are zero now.

    Attributes:
        mask: ``None`` (the default), or the current training batch's ``(batch, seq)``
            attention mask, set before its forward pass, to leave padding out of the activity.
            It applies where a layer's rows line up with it, as in
            :class:`~substill.compression.allocation.OutputSensitivity`.
            :func:`~substill.prune_while_distilling` sets it from each batch.

    Raises:
        ValueError: If a target is outside [0, 1), below its layer's start, or ``sparsity``
            does not have one value per layer; if ``steps`` or ``every`` is below 1 or ``ramp``
            outside (0, 1]; or if a weight is frozen or appears twice. No hook is left behind.

    Also a context manager that calls :meth:`remove` on exit.
    """

    def __init__(
        self,
        linears: Sequence[nn.Module | Matrix],
        sparsity: float | Sequence[float],
        steps: int,
        *,
        ramp: float = 0.6,
        every: int = 100,
        start: float | Sequence[float] | None = None,
    ):
        self.matrices = as_matrices(linears)
        n = len(self.matrices)
        if not n:
            raise ValueError("no layers to prune")
        if steps < 1 or every < 1 or not 0 < ramp <= 1:
            raise ValueError(
                f"need steps >= 1, every >= 1, 0 < ramp <= 1; got {steps}, {every}, {ramp}"
            )
        if len({id(m.param) for m in self.matrices}) != n:
            raise ValueError("a weight appears twice among the layers; prune each weight once")
        frozen = [i for i, m in enumerate(self.matrices) if not m.param.requires_grad]
        if frozen:
            raise ValueError(
                f"layer {frozen[0]}'s weight does not require grad; a frozen weight cannot be "
                f"trained while it is pruned"
            )
        self.targets = self._per_layer(sparsity, n, "sparsity")
        self.masks = [m.param != 0 for m in self.matrices]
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
        self.energy = [  # E[x^2] per block and input, summed since the last cut
            torch.zeros(m.groups, m.cols, device=m.param.device) for m in self.matrices
        ]
        self.mask: Tensor | None = None
        self._optimizer = None  # the last optimizer whose state for cut weights was cleared
        self._handles = []
        try:
            self._handles.append(watch(self.matrices, self._record))
            for i, m in enumerate(self.matrices):
                self._handles.append(m.param.register_hook(self._mask_grad(i)))
        except BaseException:
            self.remove()
            raise

    def __enter__(self) -> GradualPruner:
        return self

    def __exit__(self, *exc) -> None:
        self.remove()

    @staticmethod
    def _per_layer(value, n: int, name: str) -> list[float]:
        if isinstance(value, (int, float)):
            return [float(value)] * n
        value = [float(v) for v in value]
        if len(value) != n:
            raise ValueError(f"{name} needs one value per layer: {n}, got {len(value)}")
        return value

    def _record(self, i: int, g0: int, x: Tensor, _y, _rows_of) -> None:
        if self.matrices[i].module.training:
            x = x.detach().float()
            keep = _real_rows(self.matrices[i], x, self.mask)
            x = x if keep is None else x[:, keep]
            e = x[0].square().sum(0)[None] if len(x) == 1 else x.square().sum(1)
            self.energy[i][g0 : g0 + len(e)] += e

    def _mask_grad(self, i: int):
        return lambda g: g.masked_fill(~self.masks[i], 0)

    @torch.no_grad()
    def step(self, optimizer: torch.optim.Optimizer | None = None) -> None:
        """Count one optimizer step, and cut if one is due. Call it after ``optimizer.step()``.

        Cuts fall on every ``every``-th step before the end of the ramp and on its last step,
        so the targets are reached even when ``every`` does not divide the ramp. After every
        step the cut weights are set back to zero. Pass the optimizer so that its per-weight
        state (Adam's moments) for cut weights is cleared as well, the first time it is seen
        and at every cut; without that, stale momentum keeps pushing them, and only the reset
        after each step holds them at zero.
        """
        self.t += 1
        cut = self.t == self.ramp or (self.t < self.ramp and self.t % self.every == 0)
        clear = optimizer is not None and (cut or optimizer is not self._optimizer)
        kept = total = 0
        for i, mat in enumerate(self.matrices):
            w = mat.param
            if cut:
                sparsity = cubic_sparsity(self.t, self.ramp, self.starts[i], self.targets[i])
                keep = kept_per_row(sparsity, mat.cols)
                rows = mat.groups * mat.rows  # every block row is a row
                scale = self.energy[i].sqrt()  # a block no input reached: by magnitude
                scale = torch.where(scale.sum(-1, keepdim=True) > 0, scale, 1.0)
                act = mat.view(w.abs()) * scale[:, None, :]
                mask = keep_most_active(
                    mat.view(self.masks[i]).reshape(rows, -1), act.reshape(rows, -1), keep
                )
                self.masks[i] = mat.unview(mask.reshape(mat.groups, mat.rows, -1))
                self.energy[i].zero_()
                kept += int(self.masks[i].sum())
                total += self.masks[i].numel()
            w.masked_fill_(~self.masks[i], 0)
            if clear:
                for buf in optimizer.state.get(w, {}).values():
                    if torch.is_tensor(buf) and buf.shape == w.shape:
                        buf.masked_fill_(~self.masks[i], 0)
        if clear:
            self._optimizer = optimizer
        if cut:
            self.log.append({"step": self.t, "sparsity": 1 - kept / total})

    def remove(self) -> None:
        """Remove the hooks; the weights keep their zeros."""
        for h in reversed(self._handles):
            h.remove()
        self._handles = []


__all__ = ["GradualPruner", "cubic_sparsity", "keep_most_active"]

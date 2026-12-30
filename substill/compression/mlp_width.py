"""Narrow a transformer MLP by output energy and refit its down-projection.

An MLP writes ``y = W a`` where ``a`` is the intermediate activation (``act(gate x) * up x``
for gated MLPs, ``act(fc1 x)`` for plain ones) and ``W`` is the down-projection. Everything
needed to narrow it follows from one calibration statistic, the Gram matrix ``A = E[a a^T]``:

* Unit ``j``'s share of the output is ``A_jj * ||W[:, j]||^2``; keep the largest.
* With kept units ``S``, the down-projection minimizing ``E||W' a_S - W a||^2`` plus a ridge
  ``lam * ||W' - W[:, S]||^2`` toward the kept columns is
  ``W'^T = (A_SS + lam I)^-1 (A_S: W^T + lam W[:, S]^T)``.

Pruning without the refit keeps ``W[:, S]`` and throws away the dropped units' contribution;
the refit lets the kept units absorb what they can of it. On SmolVLA, halving every MLP this way
gave 12x lower action error to the full policy than keeping the columns, before any training.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Iterator, Sequence

import torch
from torch import Tensor, nn

from ..util.device import accum_device


@contextlib.contextmanager
def _full_precision(device: torch.device) -> Iterator[None]:
    """Run float32 products in full float32: no autocast, no TF32.

    Calibration often runs under autocast or with TF32 on for speed, which would compute a
    Gram's ``a.T @ a`` with 8- or 10-bit mantissas.
    """
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        with contextlib.ExitStack() as stack:
            # torch < 2.5 on an Apple GPU raises even when autocast is disabled.
            with contextlib.suppress(RuntimeError):
                stack.enter_context(torch.autocast(device_type=device.type, enabled=False))
            yield
    finally:
        torch.set_float32_matmul_precision(precision)


def _gram(a: Tensor) -> Tensor:
    """``a^T a`` over the last two dimensions, computed in at least float32 at full precision.

    The result is float64, where float64 statistics live (on the CPU for an Apple GPU).
    """
    a = a if a.dtype == torch.float64 else a.float()
    with _full_precision(a.device):
        return (a.mT @ a).to(accum_device(a.device), torch.float64)


class GramRecorder:
    """Accumulate ``sum a a^T`` over the inputs of each given down-projection.

    Use as a context manager around calibration forward passes. ``select`` maps a recorded
    input of shape ``(..., n)`` to the rows that count, e.g. dropping padded positions;
    by default every position counts.

    Args:
        writers: The down-projections to record, one per MLP.
        select: Optional ``select(module, activation)`` returning the rows to count.

    Attributes:
        gram: One ``(n, n)`` float64 matrix per writer, or ``None`` before it has run.
        count: Rows summed per writer.
    """

    def __init__(
        self,
        writers: Sequence[nn.Linear],
        select: Callable[[nn.Linear, Tensor], Tensor] | None = None,
    ):
        self.writers = list(writers)
        self.select = select
        self.gram: list[Tensor | None] = [None] * len(self.writers)
        self.count = [0] * len(self.writers)
        self._handles = []

    def _hook(self, i: int):
        def hook(module, args):
            a = args[0].detach()  # calibration may run with grad enabled; keep no graph
            a = a if self.select is None else self.select(module, a)
            a = a.reshape(-1, a.shape[-1])
            g = _gram(a)
            self.gram[i] = g if self.gram[i] is None else self.gram[i] + g
            self.count[i] += len(a)

        return hook

    def __enter__(self) -> GramRecorder:
        if self._handles:
            raise RuntimeError("this GramRecorder is already recording")
        try:
            for i, w in enumerate(self.writers):
                self._handles.append(w.register_forward_pre_hook(self._hook(i)))
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []


@torch.no_grad()
def energy_units(gram: Tensor, writer: Tensor, keep: int) -> Tensor:
    """Indices, ascending, of the ``keep`` units writing the most output energy.

    Args:
        gram: The ``(n, n)`` Gram matrix of the writer's input, from :class:`GramRecorder`.
        writer: The down-projection weight, ``(out, n)``.
        keep: How many units to keep.

    Returns:
        A ``(keep,)`` tensor of unit indices.

    Raises:
        ValueError: If ``keep`` is out of range or ``gram`` doesn't match ``writer``.
    """
    _check_writer(writer)
    if (
        type(keep) is not int
        or not 0 < keep <= writer.shape[1]
        or gram.shape != (writer.shape[1],) * 2
    ):
        raise ValueError("keep must be in [1, width] and gram must be width x width")
    device = accum_device(gram.device)
    diag = gram.diagonal().to(device, torch.float64)
    score = diag * writer.to(device, torch.float64).square().sum(0)
    if not score.isfinite().all() or (diag < 0).any():
        raise ValueError("expected finite scores and a nonnegative Gram diagonal")
    return score.topk(keep).indices.sort().values.to(gram.device)


@torch.no_grad()
def refit_writer(gram: Tensor, writer: Tensor, units: Tensor, ridge: float = 0.01) -> Tensor:
    """Down-projection for the kept ``units``: least squares to the full output, ridge to W[:, S].

    Args:
        gram: The ``(n, n)`` Gram matrix of the writer's input, from :class:`GramRecorder`.
        writer: The original down-projection weight, ``(out, n)``.
        units: Indices of the kept units, from :func:`energy_units`.
        ridge: Pull toward the kept columns, relative to the mean diagonal of the kept
            units' Gram block. Zero uses the minimum-change least-squares solution,
            including for duplicate activations.

    Returns:
        An ``(out, len(units))`` weight in the writer's dtype and device. When the kept units
        never fired in calibration (their Gram block is zero) no fit can change the output, so
        the kept columns ``W[:, S]`` are returned as they are.

    Raises:
        ValueError: If ``ridge`` is negative, ``units`` is not a valid selection, or ``gram``
            does not match ``writer`` or is not finite.
    """
    if not math.isfinite(ridge) or ridge < 0:
        raise ValueError("ridge must be non-negative and finite")
    _check_writer(writer)
    n = writer.shape[1]
    if gram.shape != (n, n):
        raise ValueError(f"gram must be {(n, n)} to match the writer, got {tuple(gram.shape)}")
    _check_units(units, n)
    g = gram.to(accum_device(gram.device), torch.float64)
    if not torch.isfinite(g).all():
        raise ValueError("gram must be finite")
    S = units.to(g.device, torch.long)
    W = writer.to(g.device, torch.float64)
    G = g[S][:, S]
    if not G.diagonal().any():  # no kept unit ever fired: the prior is the only answer
        return writer[:, S.to(writer.device)].detach().clone()
    lam = ridge * G.diagonal().mean()
    target = g[S] @ W.T
    prior = W[:, S].T
    if ridge == 0:
        # Preserve the prior on the null space. Using pinv on the target alone
        # would erase unobserved directions even when keeping every unit.
        solution = prior + torch.linalg.pinv(G, hermitian=True) @ (target - G @ prior)
    else:
        G.diagonal().add_(lam)
        solution = torch.linalg.solve(G, target + lam * prior)
    result = solution.T.to(writer)
    if not result.isfinite().all():
        raise ValueError("nonfinite fit at writer precision")
    return result


def _check_writer(writer: Tensor) -> None:
    if writer.ndim != 2 or not writer.numel() or not writer.is_floating_point():
        raise ValueError("writer must be a nonempty floating point matrix")
    if not writer.isfinite().all():
        raise ValueError("writer must be finite")


def _check_units(units: Tensor, width: int) -> None:
    """Raise unless ``units`` is a nonempty 1-D integer tensor of distinct indices in range."""
    if (
        units.dim() != 1
        or not units.numel()
        or units.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64)
    ):
        raise ValueError(f"units must be a nonempty 1-D integer tensor, got {tuple(units.shape)}")
    if int(units.min()) < 0 or int(units.max()) >= width:
        raise ValueError(
            f"units must lie in [0, {width}), got [{int(units.min())}, {int(units.max())}]"
        )
    if units.unique().numel() != units.numel():
        raise ValueError("units must not repeat an index")


def _like(old: nn.Linear, in_features: int, out_features: int) -> nn.Linear:
    """An empty ``nn.Linear`` matching ``old``'s dtype, device, mode and trainability."""
    new = nn.Linear(
        in_features,
        out_features,
        bias=old.bias is not None,
        device=old.weight.device,
        dtype=old.weight.dtype,
    )
    new.train(old.training)
    new.weight.requires_grad_(old.weight.requires_grad)
    if old.bias is not None:
        new.bias.requires_grad_(old.bias.requires_grad)
    return new


@torch.no_grad()
def narrow_mlp(mlp: nn.Module, units: Tensor, writer_weight: Tensor | None = None) -> nn.Module:
    """Keep ``units`` of an MLP in place, for gated, fused gated or plain layouts.

    The layouts are gate/up/down, gate_up/down (Phi-3 and Phi-4, whose ``gate_up_proj`` stacks
    every gate row above every up row) and fc1/fc2.

    Biases on the input side are sliced; the output bias is kept. The new layers keep the old
    ones' dtype, device, training mode and ``requires_grad`` flags. An optimizer that holds the
    old parameters does not see the new ones: build it after narrowing.

    A Hugging Face model also stores the MLP width in ``model.config.intermediate_size``. Set
    it to the new width after narrowing every layer, or ``from_pretrained`` will reject the
    saved weights. HF configs hold one width for all layers, so narrow them uniformly when the
    model is to be saved that way.

    Args:
        mlp: The module to narrow. It is modified in place.
        units: Indices of the units to keep, from :func:`energy_units`.
        writer_weight: New ``(out, len(units))`` down-projection weight, usually from
            :func:`refit_writer`. By default the kept columns are used as they are.

    Returns:
        The same ``mlp``.

    Raises:
        ValueError: If the layout isn't recognized, ``units`` is not a nonempty set of distinct
            indices within the width, the layers disagree on the width, or ``writer_weight``
            has the wrong shape. The module is left unchanged.
    """
    if all(hasattr(mlp, n) for n in ("gate_proj", "up_proj", "down_proj")):
        inputs, out_name = ("gate_proj", "up_proj"), "down_proj"
    elif all(hasattr(mlp, n) for n in ("gate_up_proj", "down_proj")):
        inputs, out_name = ("gate_up_proj",), "down_proj"
    elif all(hasattr(mlp, n) for n in ("fc1", "fc2")):
        inputs, out_name = ("fc1",), "fc2"
    else:
        raise ValueError("expected gate_proj/up_proj/down_proj, gate_up_proj/down_proj or fc1/fc2")
    old = getattr(mlp, out_name)
    width = old.in_features
    _check_units(units, width)
    ix = units.to(old.weight.device, torch.long)
    if writer_weight is not None and writer_weight.shape != (old.out_features, len(ix)):
        raise ValueError(
            f"writer_weight must be {(old.out_features, len(ix))}, got {tuple(writer_weight.shape)}"
        )
    for name in inputs:
        lin = getattr(mlp, name)
        want = 2 * width if name == "gate_up_proj" else width
        if lin.out_features != want:
            raise ValueError(
                f"{name} has {lin.out_features} outputs but {out_name} reads {width} units"
                + (" (gate_up_proj stacks two blocks of them)" if name == "gate_up_proj" else "")
            )
    # Build every replacement before swapping any in, so a failure leaves the module as it was.
    new = {}
    for name in inputs:
        lin = getattr(mlp, name)
        rows = torch.cat([ix, ix + width]) if name == "gate_up_proj" else ix
        rows = rows.to(lin.weight.device)
        new[name] = _like(lin, lin.in_features, len(rows))
        new[name].weight.copy_(lin.weight[rows])
        if lin.bias is not None:
            new[name].bias.copy_(lin.bias[rows])
    out = new[out_name] = _like(old, len(ix), old.out_features)
    out.weight.copy_(old.weight[:, ix] if writer_weight is None else writer_weight)
    if old.bias is not None:
        out.bias.copy_(old.bias)
    for name, module in new.items():
        setattr(mlp, name, module)
    if isinstance(getattr(mlp, "intermediate_size", None), int):
        mlp.intermediate_size = len(ix)  # HF MLPs record their width; keep it truthful
    return mlp

"""Refit narrowed MLP writers on what the narrowed network feeds them.

The energy refit (:func:`~.mlp_width.refit_writer`) fits every down-projection on the original
model's activations, each layer on its own. Once earlier layers are narrowed, a kept unit sees
different inputs. The paired refit keeps the same units but fits each writer block by block on
the narrowed prefix's own activations ``a``, toward

    0.75 * y_local + 0.25 * y_teacher + 0.125 * (r_teacher - r_student) - bias,

where ``y_local`` is the original MLP's write on the narrowed prefix, ``y_teacher`` its write on
the original prefix and ``r`` the residual stream entering the MLP: part imitation, part repair
of the drift the block receives. From an outside review ("Substill paired study"); measured in
``experiments/paired`` on Qwen2.5-0.5B, Llama-3.2-1B, Qwen2.5-1.5B and SmolLM2-1.7B at 75% and
50% of every MLP, no training: 7 of 8 pairs lower WikiText-2 perplexity than the energy refit,
3.5% lower on geometric mean and 5.5-8.3% lower at half width on three of the four. Refitting on
the narrowed prefix toward ``y_local`` alone lost to the energy refit in 6 of the 8. After the
same distillation (a third of Llama-3.2-1B and Qwen2.5-1.5B removed, 6,000 steps) the two starts
ended level, so the gain holds only for a model used without training.

Use it through ``shrink_mlps(..., refit="paired")``; :func:`refit_paired_writer` is the solver.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import torch
from torch import Tensor, nn

from ..util.device import accum_device
from .mlp_width import _check_writer, _full_precision, narrow_mlp

BETA, ALPHA = 0.25, 0.125  # the measured target: teacher-write share, drift repair


@torch.no_grad()
def refit_paired_writer(
    writer: Tensor,
    pairs: Iterable[tuple[Tensor, Tensor]],
    *,
    ridge: float = 0.01,
) -> Tensor:
    """Refit a linear weight on the inputs it actually receives, anchored to its old values.

    Minimizes ``sum ||Z U^T - Y||^2 + lam ||U - writer||^2`` over a stream of pairs ``(Z, Y)``
    whose rows describe the same examples in the same order, with ``lam`` = ``ridge`` times the
    mean diagonal of the summed input Gram (as :func:`~.mlp_width.refit_writer`). Subtract any
    fixed output bias from ``Y`` first. To weight rows, scale both ``Z`` and ``Y`` by the root
    of the weight.

    Args:
        writer: Finite floating point prior, ``(out, in)``.
        pairs: Floating point tensors shaped ``(..., in)`` and ``(..., out)`` with matching
            leading dimensions.
        ridge: Positive pull toward ``writer``.

    Returns:
        A new weight in the writer's dtype and device: the prior unchanged when every input is
        zero, or when rounding to the writer's dtype would raise the accumulated objective.

    Raises:
        ValueError: For no rows, misaligned or nonfinite data, or an ill-conditioned fit.
    """
    _check_writer(writer)
    if not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be finite and positive")
    out, width = writer.shape
    device = accum_device(writer.device)
    prior = writer.to(device, torch.float64).T
    gram = prior.new_zeros(width, width)
    cross = torch.zeros_like(prior)
    count = 0
    for z, y in pairs:
        if (
            z.ndim < 1
            or z.shape[-1] != width
            or y.shape != (*z.shape[:-1], out)
            or not z.is_floating_point()
            or not y.is_floating_point()
        ):
            raise ValueError("expected aligned floating point (..., in) and (..., out) pairs")
        # Products in at least float32 on the input's device, summed in float64.
        dtype = torch.float64 if torch.float64 in (z.dtype, y.dtype) else torch.float32
        z = z.reshape(-1, width).to(dtype)
        y = y.reshape(-1, out).to(z)
        with _full_precision(z.device):
            gram.add_((z.T @ z).to(device, torch.float64))
            cross.add_((z.T @ y).to(device, torch.float64))
        count += len(z)
    if not count:
        raise ValueError("expected at least one paired row")
    if not gram.isfinite().all() or not cross.isfinite().all():
        raise ValueError("nonfinite paired statistics")
    lam = ridge * gram.diagonal().mean()
    if lam == 0:
        return writer.detach().clone()
    if not lam.isfinite():
        raise ValueError("nonfinite penalty")
    gram = (gram + gram.T) * 0.5
    residual = cross - gram @ prior
    gram.diagonal().add_(lam)
    chol, info = torch.linalg.cholesky_ex(gram)
    if info.item():
        raise ValueError("ill-conditioned paired statistics, increase ridge or use double inputs")
    fit = (prior + torch.cholesky_solve(residual, chol)).T.to(writer)
    if not fit.isfinite().all():
        raise ValueError("nonfinite paired fit at writer precision")
    delta = fit.to(prior).T - prior
    gain = (delta * (2 * residual - gram @ delta)).sum()
    if not gain.isfinite():
        raise ValueError("nonfinite paired objective change")
    return fit if gain > 0 else writer.detach().clone()


def _call(block: nn.Module, x: Tensor, kwargs: dict) -> Tensor:
    y = block(x, **kwargs)
    return y[0] if isinstance(y, tuple) else y


def _trace(block: nn.Module, x: Tensor, kwargs: dict) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """One block's output, the residual before its MLP, the writer's input and its write."""
    residual, inputs, writes = [], [], []
    down = block.mlp.down_proj
    handles = [
        block.post_attention_layernorm.register_forward_pre_hook(
            lambda m, args: residual.append(args[0])
        ),
        down.register_forward_pre_hook(lambda m, args: inputs.append(args[0])),
        down.register_forward_hook(lambda m, args, y: writes.append(y)),
    ]
    try:
        y = _call(block, x, kwargs)
    finally:
        for h in handles:
            h.remove()
    if len(residual) != 1 or len(inputs) != 1 or len(writes) != 1:
        raise ValueError("refit='paired' needs blocks that call their MLP once")
    if not torch.equal(y, residual[0] + writes[0]):
        raise ValueError(
            "refit='paired' needs blocks that add the MLP's write to the residual stream "
            "unscaled and unnormalized, as Llama and Qwen2 do"
        )
    return y, residual[0], inputs[0], writes[0]


@torch.no_grad()
def check_replay(blocks: Sequence[nn.Module], x: Tensor, kwargs: Sequence[dict], seen) -> None:
    """Raise unless calling ``blocks`` in turn on ``x`` reproduces what the model computed.

    ``seen`` holds each block's input as the model passed it, then the last block's output.
    """
    for block, kw, expected in zip(blocks, kwargs, seen[1:], strict=True):
        x = _trace(block, x, kw)[0]
        if not torch.equal(x, expected):
            raise ValueError(
                "refit='paired' needs a model that feeds each block's output straight to the "
                "next block; replaying the blocks did not reproduce its forward pass"
            )


def _pairs(block, teacher, student, kwargs, masks, kept, following):
    """Writer inputs on the narrowed prefix and their targets, batch by batch."""
    down = block.mlp.down_proj
    bias = None if down.bias is None else down.bias.float()
    for t, s, kw, mask in zip(teacher, student, kwargs, masks, strict=True):
        out, rt, _, yt = _trace(block, t, kw)
        following.append(out)
        _, rs, a, ys = _trace(block, s, kw)
        target = (1 - BETA) * ys.float() + BETA * yt.float() + ALPHA * (rt.float() - rs.float())
        if bias is not None:
            target -= bias
        z = a.index_select(-1, kept)
        if mask is not None:
            mask = mask.to(z.device)
            z, target = z[mask], target[mask]
        yield z, target


@torch.no_grad()
def narrow_blocks(
    blocks: Sequence[nn.Module],
    inputs: Sequence[Tensor],
    kwargs: Sequence[Sequence[dict]],
    masks: Sequence[Tensor | None],
    units: Sequence[Tensor | None],
    *,
    ridge: float,
) -> None:
    """Narrow each block's MLP in call order, fitting its writer on the narrowed prefix.

    Args:
        blocks: Decoder blocks, each with ``post_attention_layernorm`` and ``mlp.down_proj``,
            in the order the model calls them.
        inputs: Per calibration batch, the hidden state entering ``blocks[0]``.
        kwargs: Per batch, each block's keyword arguments (caching off).
        masks: Per batch, booleans over ``inputs``' leading dimensions marking real tokens, or
            ``None`` when every position counts.
        units: Per block, the units to keep, or ``None`` to leave its MLP as it is.
        ridge: Pull toward the kept columns (:func:`refit_paired_writer`).
    """
    teacher, student = list(inputs), list(inputs)
    for i, (block, kept) in enumerate(zip(blocks, units, strict=True)):
        kws = [kw[i] for kw in kwargs]
        if kept is None:
            teacher = [_call(block, t, kw) for t, kw in zip(teacher, kws, strict=True)]
            student = [_call(block, s, kw) for s, kw in zip(student, kws, strict=True)]
            continue
        down = block.mlp.down_proj
        kept = kept.to(down.weight.device, torch.long)
        following = []
        batches = _pairs(block, teacher, student, kws, masks, kept, following)
        fit = refit_paired_writer(down.weight[:, kept], batches, ridge=ridge)
        narrow_mlp(block.mlp, kept, writer_weight=fit)
        teacher = following
        student = [_call(block, s, kw) for s, kw in zip(student, kws, strict=True)]


__all__ = ["refit_paired_writer"]

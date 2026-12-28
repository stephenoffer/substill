"""Refit a narrowed MLP's writer on what the narrowed network feeds it.

From an outside review ("Substill paired study", d5811280): ``refit_paired_writer`` is its
solver unchanged; ``trace``, ``narrow_layer`` and ``narrow_decoder`` follow its
``examples/paired_refit.py``, batched over many calibration windows. The units are fixed in
advance (the energy ranking on the original model's Gram), so only the writer's fit changes.

For a pre-norm block ``out = r + W a`` with kept units ``S``, the writer is fitted on the
narrowed prefix's activations ``a_S[:, S]`` toward

    (1 - beta) * y_local + beta * y_teacher + alpha * (r_teacher - r_student) - bias,

``y_local`` being the dense MLP's write on the narrowed prefix and ``y_teacher`` its write on
the original prefix, anchored to ``W[:, S]`` with a ridge.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
from torch import Tensor

from substill.compression.mlp_width import _check_writer, narrow_mlp
from substill.util.device import accum_device


@torch.no_grad()
def refit_paired_writer(
    writer: Tensor,
    pairs: Iterable[tuple[Tensor, Tensor]],
    *,
    ridge: float = 0.01,
) -> Tensor:
    """Refit a linear weight on the actual inputs it receives after compression.

    For each pair (Z, Y), rows must describe the same examples in the same order.
    Minimize sum ||Z U.T - Y||² + lambda ||U - writer||². Only the weight changes.
    Subtract any fixed output bias from Y first. To fit a residual block, Y can be
    the desired block output minus the student's incoming residual and fixed bias.
    To weight examples, multiply both rows by the square root of the weight.

    Args:
        writer: Finite floating point prior of shape (out, in).
        pairs: Nonempty stream of floating point tensors shaped (..., in) and
            (..., out). Leading dimensions must match exactly within each pair.
        ridge: Positive penalty relative to the mean diagonal of the summed input
            Gram. Use a separate development split to choose it.

    Returns:
        A new weight with the same device and dtype. Keeps the prior when all
        inputs are zero or rounding would increase the accumulated objective.
        This check only covers the supplied pairs. Re-evaluate the full student.

    Raises:
        ValueError: For invalid data, nonfinite statistics or an unrepresentable fit.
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
        # Accumulate small batches in double, keeping the large products on the input
        # device. Disable autocast so the products run in at least float32.
        dtype = torch.float64 if torch.float64 in (z.dtype, y.dtype) else torch.float32
        z = z.reshape(-1, width).to(dtype)
        y = y.reshape(-1, out).to(z)
        with torch.autocast(device_type=z.device.type, enabled=False):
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


def _run(block, x, kwargs):
    y = block(x, **kwargs)
    return y[0] if isinstance(y, tuple) else y


def trace(block, x, kwargs):
    """One block's output, the residual before its MLP, the writer's input and its write."""
    residual, inputs, writes, handles = [], [], [], []
    down = block.mlp.down_proj
    try:
        handles.append(
            block.post_attention_layernorm.register_forward_pre_hook(
                lambda m, args: residual.append(args[0])
            )
        )
        handles.append(down.register_forward_pre_hook(lambda m, args: inputs.append(args[0])))
        handles.append(down.register_forward_hook(lambda m, args, y: writes.append(y)))
        y = _run(block, x, kwargs)
    finally:
        for h in handles:
            h.remove()
    if len(residual) != 1 or len(inputs) != 1 or len(writes) != 1:
        raise ValueError("expected one MLP call per block")
    if not torch.equal(y, residual[0] + writes[0]):
        raise ValueError("expected an unscaled additive MLP write, as in Llama and Qwen2")
    return y, residual[0], inputs[0], writes[0]


@torch.no_grad()
def narrow_layer(block, teacher, student, units, kwargs, *, ridge, beta, alpha):
    """Fit one block's writer on paired batches, narrow the block, return both next states.

    ``teacher`` and ``student`` are lists of hidden-state batches entering the block: the
    teacher's through the original blocks, the student's through the blocks already narrowed.
    """
    down = block.mlp.down_proj
    bias = None if down.bias is None else down.bias.float()
    teacher_next = []

    def pairs():
        for t, s in zip(teacher, student, strict=True):
            out, rt, _, yt = trace(block, t, kwargs)
            teacher_next.append(out)
            _, rs, a, ys = trace(block, s, kwargs)
            target = (1 - beta) * ys.float() + beta * yt.float() + alpha * (rt.float() - rs.float())
            if bias is not None:
                target -= bias
            yield a.index_select(-1, units), target

    fit = refit_paired_writer(down.weight[:, units], pairs(), ridge=ridge)
    narrow_mlp(block.mlp, units, writer_weight=fit)
    return teacher_next, [_run(block, s, kwargs) for s in student]


def layer_arguments(decoder, ids):
    """Each block's keyword arguments in a forward of ``ids``, caching off."""
    arguments = []

    def remember(module, args, kwargs):
        if len(args) > 1:
            raise ValueError("expected attention arguments by keyword")
        arguments.append({k: v for k, v in kwargs.items() if k != "hidden_states"})

    hooks = [b.register_forward_pre_hook(remember, with_kwargs=True) for b in decoder.layers]
    try:
        decoder(ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    if len(arguments) != len(decoder.layers):
        raise ValueError("expected each block to run once")
    return arguments


@torch.no_grad()
def narrow_decoder(model, batches, units, *, ridge, beta, alpha):
    """Narrow every MLP of a Llama or Qwen2 model in place, block by block.

    ``batches`` are equal-shape, unpadded token batches; ``units`` one index tensor per block.
    Returns the final teacher and student hidden states of the first batch, normed, so the
    caller can check both replays against ordinary forwards.
    """
    if model.training or model.config.model_type not in ("llama", "qwen2"):
        raise ValueError("expected an eval-mode Llama or Qwen2 model")
    if len({tuple(b.shape) for b in batches}) != 1:
        raise ValueError("expected equal-shape batches (the block arguments are shared)")
    decoder = model.model
    kwargs = layer_arguments(decoder, batches[0])
    teacher = [decoder.embed_tokens(b) for b in batches]
    student = list(teacher)
    for block, kw, u in zip(decoder.layers, kwargs, units, strict=True):
        teacher, student = narrow_layer(
            block, teacher, student, u, kw, ridge=ridge, beta=beta, alpha=alpha
        )
    return decoder.norm(teacher[0]), decoder.norm(student[0])

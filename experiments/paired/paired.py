"""Refit a narrowed MLP's writer on what the narrowed network feeds it.

From an outside review ("Substill paired study", d5811280). Its solver is now
``substill.refit_paired_writer``; ``trace``, ``narrow_layer`` and ``narrow_decoder`` follow its
``examples/paired_refit.py``, batched over many calibration windows. The units are fixed in
advance (the energy ranking on the original model's Gram), so only the writer's fit changes.

For a pre-norm block ``out = r + W a`` with kept units ``S``, the writer is fitted on the
narrowed prefix's activations ``a_S[:, S]`` toward

    (1 - beta) * y_local + beta * y_teacher + alpha * (r_teacher - r_student) - bias,

``y_local`` being the dense MLP's write on the narrowed prefix and ``y_teacher`` its write on
the original prefix, anchored to ``W[:, S]`` with a ridge.
"""

from __future__ import annotations

import torch

from substill.compression.mlp_width import narrow_mlp
from substill.compression.paired import refit_paired_writer  # the solver these runs used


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

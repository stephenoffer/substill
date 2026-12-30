"""Gamma-fold pre-pass for rotation-equivariant normalization.

Pre-norm transformer blocks compute ``y = W · LN(x) + b`` where
``LN(x) = γ ⊙ (x - μ̄·1)/σ + β`` (LayerNorm) or
``γ ⊙ x / √(mean(x²) + ε)`` (RMSNorm).

Both expand as::

    y = W · diag(γ) · norm0(x) + (W · β + b)

where ``norm0`` is the parameter-free part (centering + RMS, or just RMS).
We **fold** ``diag(γ)`` into ``W`` and (for LayerNorm) ``β`` into the bias::

    W' = W · diag(γ)
    b' = b + W · β
    γ ← 1
    β ← 0

After folding, the norm becomes parameter-free, which is rotation-equivariant
under any orthonormal basis change of the residual stream (subject to
centering/RMS dropping that we handle in the RR-Norm module). PCA on the
post-norm activation is then a clean rotation problem with no γ-induced
anisotropy — exactly the structure absorbed initialization needs.

Why fold *before* profiling: the folded weight ``W' = W diag(γ)`` is what
the student must reproduce. Running streaming PCA on the folded teacher's
post-norm activations (which equal ``norm0(x)``) gives the right covariance
basis for absorbed init.

Every function here changes the model it is given in place. To profile a folded teacher
while the original computes the true forward pass during distillation, fold a
``copy.deepcopy`` of it.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


@torch.no_grad()
def fold_pair(norm: nn.Module, linear: nn.Module) -> None:
    """Fold ``norm.weight`` and (if present) ``norm.bias`` into ``linear``.

    After folding:
      - ``linear.weight`` has been right-multiplied by ``diag(γ)`` (or for
        Conv1D layout, equivalently scaled along the input channel axis).
      - ``linear.bias`` (if present) has been incremented by ``W · β`` (only
        for LayerNorm; RMSNorm has no β).
      - ``norm.weight`` is set to ones; ``norm.bias`` (if present) is set to zero.

    Operates in-place on the supplied modules. Caller must guarantee ``norm``
    feeds *directly* into ``linear`` without a residual or other gating in
    between (this is the standard pre-norm pattern: LN → linear inside attn/FFN).

    Raises ValueError if shapes are incompatible.
    """
    gamma = getattr(norm, "weight", None)
    beta = getattr(norm, "bias", None)
    if gamma is None:
        return  # nothing to fold
    _require_weight_scaled(norm, type(norm).__name__)

    W = linear.weight  # shape depends on layout
    layout = _infer_linear_layout(linear)
    d_in = _linear_in_features(linear, layout)
    if int(gamma.numel()) != d_in:
        raise ValueError(f"gamma has {gamma.numel()} elements; linear expects in_features={d_in}")

    g = gamma.detach().to(device=W.device, dtype=W.dtype)

    # Compute β-contribution to bias FIRST, using the *original* (unscaled) W.
    # b' = b + W · β  (linear),  b' = b + β @ W  (Conv1D where y = x @ W + b)
    delta_b: Tensor | None = None
    if beta is not None:
        bv = beta.detach().to(device=W.device, dtype=W.dtype)
        delta_b = W.detach() @ bv if layout == "linear" else bv @ W.detach()

    # Now scale W in place.
    if layout == "linear":
        # nn.Linear: W shape (out, in). Right-multiply by diag(g) ↔ scale columns.
        W.mul_(g.view(1, -1))
    elif layout == "conv1d_gpt2":
        # HF GPT-2 Conv1D: W shape (in, out). Scale rows.
        W.mul_(g.view(-1, 1))
    else:
        raise ValueError(f"unsupported linear layout: {layout!r}")

    # Apply the captured β-contribution.
    if delta_b is not None:
        b = getattr(linear, "bias", None)
        if b is None:
            linear.bias = nn.Parameter(delta_b.detach().clone())
        else:
            b.data.add_(delta_b)

    # Reset norm to identity.
    gamma.data.fill_(1.0)
    if beta is not None:
        beta.data.zero_()


@torch.no_grad()
def _require_weight_scaled(norm: nn.Module, where: str) -> None:
    """Raise unless ``norm`` computes ``weight * norm0(x) (+ bias)``, the form a fold assumes.

    The probe: with the weight set to zero, such a norm outputs its bias (or zeros) for any
    input. Gemma's RMSNorm, and others like it (Qwen3-Next's, for one), scale by
    ``(1 + weight)`` instead and output ``norm0(x)``. The weight is restored either way.
    """
    w = norm.weight
    saved = w.detach().clone()
    x = torch.linspace(-1.0, 2.0, w.numel(), device=w.device, dtype=w.dtype).view(1, -1)
    try:
        w.zero_()
        out = norm(x)
    finally:
        w.copy_(saved)
    beta = getattr(norm, "bias", None)
    expected = torch.zeros_like(out) if beta is None else beta.detach().to(out).expand_as(out)
    if not torch.equal(out, expected):
        raise NotImplementedError(
            f"{where}: {type(norm).__name__} does not compute weight * norm(x) (Gemma's "
            f"RMSNorm, for one, scales by 1 + weight), so folding its weight would change the "
            f"model; this norm is not supported"
        )


def _infer_linear_layout(linear: nn.Module) -> str:
    name = type(linear).__name__
    if isinstance(linear, nn.Linear):
        return "linear"
    if name == "Conv1D":
        return "conv1d_gpt2"
    raise TypeError(f"unrecognized linear-like module: {type(linear).__name__}")


def _linear_in_features(linear: nn.Module, layout: str) -> int:
    if layout == "linear":
        return int(linear.in_features)
    if layout == "conv1d_gpt2":
        # HF GPT-2 Conv1D: weight shape (in, out); .nf is out. Use weight shape.
        return int(linear.weight.shape[0])
    raise ValueError(f"unknown layout: {layout!r}")


# ---------------------------------------------------------------------------
# Architecture-specific edge inventories.
# ---------------------------------------------------------------------------


@torch.no_grad()
def fold_shared_norm(model: nn.Module, norm_path: str, linear_paths: list[str]) -> None:
    """Fold a single norm's γ/β into MULTIPLE downstream linears.

    The pre-norm pattern in Llama-style models has one RMSNorm feeding three
    linears (q_proj, k_proj, v_proj). We need γ folded into *each* of them
    while resetting γ only once (after all consumers are done).

    Implementation: capture γ/β snapshots, fold them into every consumer
    using the captured values, then reset γ=1, β=0 once. Operates in-place on ``model``.
    """
    norm = model.get_submodule(norm_path)
    gamma = getattr(norm, "weight", None)
    beta = getattr(norm, "bias", None)
    if gamma is None:
        return
    _require_weight_scaled(norm, norm_path)
    g_snapshot = gamma.detach().clone()
    b_snapshot = beta.detach().clone() if beta is not None else None

    for lp in linear_paths:
        linear = model.get_submodule(lp)
        layout = _infer_linear_layout(linear)
        d_in = _linear_in_features(linear, layout)
        if int(g_snapshot.numel()) != d_in:
            raise ValueError(
                f"shared-norm fold: γ has {g_snapshot.numel()} elements; "
                f"linear {lp} expects in_features={d_in}"
            )
        W = linear.weight
        g = g_snapshot.to(device=W.device, dtype=W.dtype)

        # β-contribution computed against the ORIGINAL (unscaled) W.
        delta_b: Tensor | None = None
        if b_snapshot is not None:
            bv = b_snapshot.to(device=W.device, dtype=W.dtype)
            delta_b = W.detach() @ bv if layout == "linear" else bv @ W.detach()

        if layout == "linear":
            W.mul_(g.view(1, -1))
        else:
            W.mul_(g.view(-1, 1))

        if delta_b is not None:
            b = getattr(linear, "bias", None)
            if b is None:
                linear.bias = nn.Parameter(delta_b.detach().clone())
            else:
                b.data.add_(delta_b)

    gamma.data.fill_(1.0)
    if beta is not None:
        beta.data.zero_()


def fold_llama(model: nn.Module) -> None:
    """Fold all RMSNorm γ values in a Llama-style model into their downstream linears.

    Llama-style here means each layer's ``input_layernorm`` feeds ``q_proj``/``k_proj``/
    ``v_proj`` and its ``post_attention_layernorm`` feeds ``gate_proj``/``up_proj``, and both
    norms compute ``weight * norm0(x)``. Gemma-family models fail both conditions and raise
    ``NotImplementedError``: their RMSNorm scales by ``(1 + weight)``, and from Gemma2 on,
    a ``pre_feedforward_layernorm`` feeds the MLP while ``post_attention_layernorm`` normalizes
    the attention output. Any model whose norms or layers fail these checks raises too, before
    anything is changed.

    Operates in-place; deep-copy the model first if you need to keep the original.
    """
    layers = model.model.layers
    for i, layer in enumerate(layers):
        if hasattr(layer, "pre_feedforward_layernorm"):
            raise NotImplementedError(
                f"model.layers.{i} has a pre_feedforward_layernorm, so its "
                f"post_attention_layernorm normalizes the attention output rather than feeding "
                f"the MLP; fold_llama does not support this layout"
            )
        for norm in (layer.input_layernorm, layer.post_attention_layernorm):
            _require_weight_scaled(norm, f"model.layers.{i}")
    for i in range(len(layers)):
        prefix = f"model.layers.{i}"
        fold_shared_norm(
            model,
            f"{prefix}.input_layernorm",
            [
                f"{prefix}.self_attn.q_proj",
                f"{prefix}.self_attn.k_proj",
                f"{prefix}.self_attn.v_proj",
            ],
        )
        fold_shared_norm(
            model,
            f"{prefix}.post_attention_layernorm",
            [
                f"{prefix}.mlp.gate_proj",
                f"{prefix}.mlp.up_proj",
            ],
        )


def fold_gpt2(model: nn.Module) -> None:
    """Fold all LN γ/β values in a HF GPT-2 model into their downstream linears.

    Skips ``ln_f`` (would couple to the tied LM head / embedding table).
    Operates in-place; deep-copy the model first if you need to keep the original.
    """
    h = model.transformer.h
    for i in range(len(h)):
        # GPT-2's ln_1 feeds only c_attn (QKV-fused), and ln_2 feeds only c_fc.
        # No shared-norm complication.
        fold_pair(
            model.get_submodule(f"transformer.h.{i}.ln_1"),
            model.get_submodule(f"transformer.h.{i}.attn.c_attn"),
        )
        fold_pair(
            model.get_submodule(f"transformer.h.{i}.ln_2"),
            model.get_submodule(f"transformer.h.{i}.mlp.c_fc"),
        )


__all__ = [
    "fold_pair",
    "fold_shared_norm",
    "fold_gpt2",
    "fold_llama",
]

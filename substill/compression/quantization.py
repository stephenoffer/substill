"""AWQ-flavored post-training quantization + QAD fine-tune.

This is a reference implementation: correctness first, performance
second. No custom kernels and no integer storage: ``QuantizedLinear`` keeps
fp32 master weights and applies per-group fake quantization on every forward,
with a straight-through estimator, so the student trains against the error it
will have once exported to a real low-bit kernel.

The quantization pipeline:

1. Walk student linears.
2. Per-group min-max quantize the weights to ``bits`` bits (``scheme="minmax"``, the default).
3. Replace the module in place.

``scheme="awq"`` is accepted but protects nothing yet, so it quantizes exactly like
``"minmax"`` and warns when protection was requested. AWQ keeps the weight columns of the
*input* channels with the largest activations in full precision. A :class:`BranchProfile`
records a module's *output* (and the teacher's, at the teacher's width), so it cannot supply
that signal: ranking its channels and using them as input columns protected the wrong axis.

The QAD fine-tune keeps weights quantized during forward but runs the
quantization op with a straight-through estimator so gradients flow.
Teacher logits are used as the supervisory signal via skew KL — the
unquantized teacher and quantized student should have close outputs.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import functional as F

from ..losses.generative_kd import skew_kl
from ..util.batches import attention_mask_of, logits_of, run, to_device
from ..util.device import resolve_device
from ..util.validation import check_choice

if TYPE_CHECKING:  # needed only for annotations
    from ..api import TeacherProfile

Scheme = Literal["awq", "minmax"]


# -- helpers -----------------------------------------------------------


def check_bits(bits: int) -> None:
    """Raise unless ``bits`` is a supported weight precision."""
    if not 2 <= bits <= 8:
        raise ValueError(f"bits must be in [2, 8], got {bits}")


def _group_fake_quant(W: Tensor, bits: int, group_size: int) -> Tensor:
    """Per-group symmetric fake-quantize with straight-through estimator.

    Forward returns the dequantized rounded weight; backward passes the
    gradient through unchanged (STE). The per-group scale is recomputed
    from the current ``W`` and detached from the graph, so gradients flow
    only through ``W`` itself — what QAD needs to actually update the
    weights. Without the STE, the quantized weights would be a frozen buffer
    and ``qad_finetune`` would only update bias / protected / LN, leaving the
    99% quantized bulk inert.
    """
    check_bits(bits)
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    qmax = (1 << (bits - 1)) - 1
    orig_shape = W.shape
    W2 = W.reshape(-1, orig_shape[-1])
    d_in = W2.shape[1]
    if d_in % group_size == 0:
        # Every group at once, as a (rows, n_groups, group_size) view: the same numbers as the
        # loop below, without a Python iteration per group on every QAD forward.
        groups = W2.reshape(W2.shape[0], d_in // group_size, group_size)
        return _fake_quant_last_dim(groups, qmax).reshape(orig_shape)
    out = torch.empty_like(W2)
    for a in range(0, d_in, group_size):
        out[:, a : a + group_size] = _fake_quant_last_dim(W2[:, a : a + group_size], qmax)
    return out.reshape(orig_shape)


def _fake_quant_last_dim(block: Tensor, qmax: int) -> Tensor:
    """Symmetric fake-quantize with one scale per slice along the last dim (STE)."""
    with torch.no_grad():
        scale = block.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
    q = block / scale
    # Standard STE: forward gets the rounded q, backward gets identity through q.
    q_ste = q + (q.round().clamp(-qmax, qmax) - q).detach()
    return q_ste * scale


# -- quantized linear --------------------------------------------------


class QuantizedLinear(nn.Module):
    """AWQ-style linear with an fp32 master weight + per-forward fake-quant (STE).

    Stores ``fp_weight`` as a trainable ``nn.Parameter``. On every forward, the
    weight is fake-quantized per-group with straight-through round; the
    quantized tensor is what flows into ``F.linear``, but the gradient lands on
    ``fp_weight`` so QAD can actually update it. Salient input channels are
    held in full precision via ``protected_weight`` and patched in after
    fake-quant.

    An int8 ``q_weight`` stored as a frozen buffer with no STE would let QAD
    move only bias / protected / LN parameters, making 4-bit quantization a
    steep PPL tax over the unquantized weight.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bits: int,
        group_size: int,
        bias: bool,
        protected_idx: Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.group_size = group_size
        self.fp_weight = nn.Parameter(torch.zeros(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        if protected_idx is not None and protected_idx.numel() > 0:
            self.register_buffer("protected_idx", protected_idx.long())
            self.protected_weight = nn.Parameter(
                torch.zeros(out_features, protected_idx.numel()), requires_grad=True
            )
        else:
            self.register_buffer("protected_idx", torch.zeros(0, dtype=torch.long))
            self.protected_weight = nn.Parameter(torch.zeros(out_features, 0), requires_grad=False)

    def quantized_weight(self) -> Tensor:
        """Apply per-group fake-quant (STE) to ``fp_weight``, then patch protected cols."""
        W = _group_fake_quant(self.fp_weight, self.bits, self.group_size)
        if self.protected_idx.numel() > 0:
            W = W.clone()
            W[:, self.protected_idx] = self.protected_weight.to(W.dtype)
        return W

    def forward(self, x: Tensor) -> Tensor:
        W = self.quantized_weight().to(x.dtype)
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return F.linear(x, W, bias)


# -- QuantizedConv1D (GPT-2) ------------------------------------------


class QuantizedConv1D(QuantizedLinear):
    """Quantized variant of HF GPT-2 ``Conv1D`` (weight stored as ``(d_in, d_out)``).

    HF GPT-2 ``Conv1D`` stores weight as ``(d_in, d_out)`` and applies
    ``x @ W + b``. This subclass transposes on forward to match that
    convention. Inherits the fp32-master-weight + STE fake-quant scheme.
    """

    def forward(self, x: Tensor) -> Tensor:
        W = self.quantized_weight().to(x.dtype)  # (out, in)
        out = x @ W.T
        if self.bias is not None:
            out = out + self.bias.to(x.dtype)
        return out


# -- public API --------------------------------------------------------


@dataclass
class QuantizationReport:
    """Summary of a quantize_student pass."""

    replaced: int = 0
    skipped: list[str] = field(default_factory=list)


def quantize_student(
    student: nn.Module,
    profile: TeacherProfile | None = None,
    *,
    scheme: Scheme = "minmax",
    bits: int = 4,
    group_size: int = 128,
    protect_fraction: float = 0.05,
    skip_names: Iterable[str] = (),
) -> QuantizationReport:
    """Replace linear modules in ``student`` with quantized versions.

    Returns a :class:`QuantizationReport` summarizing what was done. Linears it leaves alone
    are listed in ``report.skipped``: the head and embeddings, the linears inside an
    ``nn.MultiheadAttention`` or ``nn.TransformerEncoderLayer`` (whose forward reads their
    ``.weight``, which a quantized layer does not have), and any layer whose weight cannot be
    copied (an uninitialized lazy layer, a packed low-bit weight), which also warns.

    ``scheme="awq"`` quantizes exactly like ``"minmax"``: see the module docstring.

    Raises:
        ValueError: If ``student`` is itself a linear layer: it cannot be replaced in place,
            so wrap it in a container (``nn.Sequential(layer)``) and quantize that.
    """
    check_choice("scheme", scheme, Scheme)
    if isinstance(student, nn.Linear) or (hasattr(student, "nf") and hasattr(student, "weight")):
        raise ValueError(
            f"student is itself a {type(student).__name__}, which cannot be replaced in place; "
            f"wrap it (nn.Sequential(layer)) and quantize the wrapper"
        )
    if scheme == "awq" and protect_fraction > 0.0:
        warnings.warn(
            "AWQ channel protection needs input-channel activation statistics, which a "
            "TeacherProfile does not record; quantizing without protected channels",
            RuntimeWarning,
            stacklevel=2,
        )
    check_bits(bits)
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    if not 0.0 <= protect_fraction <= 1.0:
        raise ValueError(f"protect_fraction must be in [0, 1], got {protect_fraction}")
    skip_set = set(skip_names)
    report = QuantizationReport()
    readers = {
        n: type(m).__name__ for n, m in student.named_modules() if isinstance(m, _READS_WEIGHT)
    }

    # Snapshot the (name, module) list up front because we mutate in-place.
    targets: list[tuple[str, nn.Module]] = []
    for name, module in student.named_modules():
        if name in skip_set:
            continue
        # Identify linears worth quantizing. Embeddings and lm_head are
        # intentionally skipped; users can opt in by unlisting them.
        if isinstance(module, nn.Linear):
            targets.append((name, module))
        elif (
            hasattr(module, "nf")
            and hasattr(module, "weight")
            and not isinstance(module, nn.Linear)
        ):
            # GPT-2 Conv1D
            targets.append((name, module))

    for name, module in targets:
        if "lm_head" in name or "embed" in name.lower():
            report.skipped.append(name)
            continue
        parent = name.rpartition(".")[0]
        if parent in readers:
            report.skipped.append(f"{name} ({readers[parent]} reads its .weight directly)")
            continue
        try:
            _replace_linear(student, name, module, bits, group_size)
        except (ValueError, RuntimeError) as e:
            # ValueError: an uninitialized lazy parameter. RuntimeError: a weight that does not
            # copy into an (out, in) fp32 master, such as a packed low-bit one.
            reason = f"{name} ({type(e).__name__}: {e})"
            warnings.warn(
                f"quantize_student left {reason} unquantized", RuntimeWarning, stacklevel=2
            )
            report.skipped.append(reason)
            continue
        report.replaced += 1
    return report


# Modules whose forward reads a child linear's ``.weight`` itself: nn.MultiheadAttention passes
# ``out_proj.weight`` to the attention kernel, and nn.TransformerEncoderLayer's inference fast
# path reads ``linear1.weight``/``linear2.weight``. Their linears are left unquantized.
_READS_WEIGHT = (nn.MultiheadAttention, nn.TransformerEncoderLayer)


def _replace_linear(
    root: nn.Module, name: str, module: nn.Module, bits: int, group_size: int
) -> None:
    is_conv1d = hasattr(module, "nf") and not isinstance(module, nn.Linear)
    if is_conv1d:
        W = module.weight.detach().T.contiguous()  # (d_out, d_in)
        in_features = W.shape[1]
        out_features = W.shape[0]
    else:
        W = module.weight.detach()
        in_features = module.in_features
        out_features = module.out_features
    bias = getattr(module, "bias", None)
    new_cls = QuantizedConv1D if is_conv1d else QuantizedLinear
    new_module = new_cls(
        in_features=in_features,
        out_features=out_features,
        bits=bits,
        group_size=group_size,
        bias=bias is not None,
    ).to(W.device)  # fp32 master weights, on the replaced layer's device
    new_module.fp_weight.data.copy_(W)
    if bias is not None:
        new_module.bias.data.copy_(bias.detach())

    _set_submodule(root, name, new_module)


def _set_submodule(root: nn.Module, path: str, new_module: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


# -- QAD fine-tune -----------------------------------------------------


def qad_finetune(
    student: nn.Module,
    teacher: nn.Module,
    loader: Iterable,
    *,
    steps: int = 500,
    lr: float = 5e-6,
    skew_alpha: float = 0.1,
    device: str | torch.device | None = None,
) -> dict[str, float]:
    """Quantization-aware fine-tune with STE through the quant op.

    With ``QuantizedLinear`` keeping an fp32 ``fp_weight`` Parameter and
    fake-quantizing on every forward, gradients land on ``fp_weight``
    directly — so this loop transparently updates the bulk of the quantized
    weights along with bias / protected_weight / embeddings / LN.
    """
    trainable = [p for p in student.parameters() if p.requires_grad]
    if not trainable:
        return {"final_loss": float("nan")}
    opt = torch.optim.AdamW(trainable, lr=lr)
    device = resolve_device(teacher, device)  # None: where the teacher already is
    resolve_device(student, device)
    teacher.eval()
    student.train()
    last: float = float("nan")
    seen = 0
    for batch in loader:
        if seen >= steps:
            break
        seen += 1
        batch = to_device(batch, device)
        with torch.no_grad():
            t_logits = logits_of(run(teacher, batch))
        s_logits = logits_of(run(student, batch))
        # KL(p_s || a p_t + (1-a) p_s) at every real position; padding does not count.
        loss = skew_kl(s_logits, t_logits, alpha=skew_alpha, mask=attention_mask_of(batch))
        opt.zero_grad()
        loss.backward()
        opt.step()
        last = float(loss.detach().item())
    return {"final_loss": last, "steps": seen}


__all__ = [
    "QuantizationReport",
    "QuantizedConv1D",
    "QuantizedLinear",
    "qad_finetune",
    "quantize_student",
]

"""RR-Norm: a normalization for the student that commutes with rotations unless it centers.

After γ-fold (see [substill/profiling/gamma_fold.py](../profiling/gamma_fold.py)),
the teacher's normalization layers are parameter-free: γ → 1, β → 0. The
student mirrors this, so a basis change V_r passes through the norm up to one
scalar. For an RMSNorm teacher, ``norm0(V_r^T h) = (rms(h) / rms(V_r^T h)) V_r^T norm0(h)``:
exact when ``V_r`` is square, and otherwise approximated by the calibrated scale ``c``,
which holds the per-token ratio's average rather than each token's value. A LayerNorm
teacher also centers; RR-Norm drops the centering by default (``center=False``), so
its norm boundary is approximate even with a square ``V_r``.

We implement RR-Norm as **isotropic RMSNorm** (no γ, no β, no centering)
plus two optional knobs:

1. **Learnable scalar ``c``** — a single scaling factor per layer that
   absorbs the RMS energy ratio between teacher (full d_T) and student
   (compressed d_S < d_T). Initialised from a calibration pass; rarely needs
   to drift far from this.

2. **Learnable orthogonal correction ``Q ∈ O(d_S)``** — a Stiefel-trainable
   matrix initialised to the identity. After absorption, the student's
   activations ``x_S = V_r^T x_T`` are approximately the right inputs for
   the absorbed weights, but residual γ-fold artefacts (from approximate
   commutativity of centering and projection) leave a small basis
   misalignment that ``Q`` is free to correct. ``Q`` lives "inside" the
   basis frame: ``y = (Q · norm(x))`` then feeds the absorbed linear.

   ``Q`` is just an ``nn.Parameter`` of shape ``(d_S, d_S)`` initialised to
   ``I``. The Stiefel optimizer ([substill/training/stiefel_optim.py](../training/stiefel_optim.py))
   keeps ``Q^T Q = I`` during training. Outside of FSD's optimizer, it
   behaves like an ordinary parameter — no harm.

A drop-in replacement for ``LayerNorm`` / ``RMSNorm`` in the student.
"""

from __future__ import annotations

import warnings

import torch
import torch.nn as nn
from torch import Tensor


class RRNorm(nn.Module):
    """Isotropic RMS normalization with optional scale and Stiefel correction.

    With ``center=False`` the normalization commutes with any orthogonal ``R``:
    ``norm0(x R) = norm0(x) R``. Centering subtracts the mean along the all-ones direction,
    which a rotation moves, so with ``center=True`` it does not.

    ``forward(x)`` computes::

        y = c * norm0(x) @ Q     if Q is enabled
        y = c * norm0(x)         otherwise

    where ``norm0`` is parameter-free isotropic RMS::

        norm0(x) = x * rsqrt(mean(x², dim=-1, keepdim=True) + eps)

    Optionally with mean-subtraction (``center=True``) for LayerNorm-trained teachers::

        norm0(x) = (x - x.mean(-1, keepdim=True)) * rsqrt(var(x) + eps)

    ``norm0`` is computed in float32 and cast back to the input's dtype before ``c`` and ``Q``
    apply, so a float16 input with a large RMS does not overflow.

    Parameters
    ----------
    d : int
        Hidden dimension of the residual stream in student coordinates (d_S).
    eps : float
        Numerical stabiliser, default 1e-6.
    use_scale : bool
        Whether to add the learnable per-layer scalar ``c``. Default True.
    use_q : bool
        Whether to add the learnable Stiefel correction ``Q``. Default True.
    center : bool
        Whether to subtract the mean before scaling (LayerNorm-style). Default
        False (RMSNorm-style). Set to True if the teacher used LayerNorm and
        the student's input is *not* mean-zero.
    init_scale : float
        Initial value for ``c`` (calibration sets this to RMS_S/RMS_T; default 1.0).
    """

    def __init__(
        self,
        d: int,
        eps: float = 1e-6,
        *,
        use_scale: bool = True,
        use_q: bool = True,
        center: bool = False,
        init_scale: float = 1.0,
    ):
        super().__init__()
        self.d = d
        self.eps = eps
        self.center = center
        self.use_scale = use_scale
        self.use_q = use_q

        if use_scale:
            self.scale = nn.Parameter(torch.tensor(float(init_scale)))
        else:
            self.register_parameter("scale", None)

        if use_q:
            # Q ∈ O(d_S). Initialised to I; trained by the Stiefel optimizer.
            self.q = nn.Parameter(torch.eye(d))
        else:
            self.register_parameter("q", None)

    def forward(self, x: Tensor) -> Tensor:
        # In float32 and cast back, as Hugging Face's RMSNorm does: x.pow(2) overflows float16
        # once the RMS passes about 256, and the output would be all zeros.
        dtype = x.dtype
        x = x.float()
        if self.center:
            x = x - x.mean(dim=-1, keepdim=True)
        n2 = x.pow(2).mean(dim=-1, keepdim=True)
        y = (x * torch.rsqrt(n2 + self.eps)).to(dtype)
        if self.scale is not None:
            y = y * self.scale
        if self.q is not None:
            # y has shape (..., d). Right-multiply by Q.
            y = y @ self.q
        return y

    def extra_repr(self) -> str:
        return (
            f"d={self.d}, eps={self.eps}, center={self.center}, "
            f"use_scale={self.use_scale}, use_q={self.use_q}"
        )

    @torch.no_grad()
    def calibrate_scale(self, rms_t: float, rms_s: float) -> None:
        """Set ``c`` so the student's norm output matches the teacher's, seen through ``V``.

        Pass the calibration RMS in teacher (full d_T) and student (V_r-projected d_S)
        coordinates. The folded weights expect ``V^T h / rms_t``; the student computes
        ``c * V^T h / rms_s`` (``V^T h`` is its input), so ``c = rms_s / rms_t``, the gain
        :func:`substill.compression.llama_absorb.rms_gain` also returns.
        """
        if self.scale is None:
            return
        ratio = float(rms_s) / max(float(rms_t), 1e-8)
        self.scale.data.fill_(ratio)

    def stiefel_parameters(self) -> list[nn.Parameter]:
        """Yield parameters that should be optimized on the Stiefel manifold."""
        if self.q is not None:
            return [self.q]
        return []


def replace_layernorm_with_rrnorm(
    module: nn.Module,
    *,
    d_model: int,
    use_q: bool = True,
    use_scale: bool = True,
    center_for_layernorm: bool = False,
    eps: float = 1e-6,
    skip_unfoldable: bool = True,
    skip_paths: list[str] | None = None,
) -> int:
    """Replace every ``nn.LayerNorm`` / RMSNorm-like submodule with an ``RRNorm``.

    Walks ``module``'s tree and swaps any matching norm layer of dim ``d_model``
    in place. Returns the number of replacements.

    ``center_for_layernorm``: if True, set ``RRNorm.center=True`` for
    replaced ``nn.LayerNorm`` layers (preserving centering); otherwise drop
    centering (treats LayerNorm-trained teachers as RMS-trainable students).

    ``skip_unfoldable``: if True (default), refuse to replace any norm whose
    γ deviates from 1.0 or β deviates from 0.0 by more than a small tolerance.
    Such norms haven't had their γ/β folded into adjacent linears, and naive
    replacement would silently drop those parameters — typically catastrophic
    (a catastrophic init blow-up). The user must run γ-fold *first* (see
    :mod:`substill.profiling.gamma_fold`); norms that cannot be folded (e.g. GPT-2's
    ``ln_f`` — tied to ``lm_head``) are left as plain ``nn.LayerNorm``.

    ``skip_paths``: optional list of dotted module paths to skip explicitly.

    Warns when ``skip_unfoldable`` left any norm in place: a pretrained teacher's norms all
    carry gains, so without the fold every one of them is skipped and nothing is replaced.
    """
    skip_set = set(skip_paths or [])
    n_replaced = n_unfolded = 0
    for parent_name, parent in list(module.named_modules()):
        for child_name, child in list(parent.named_children()):
            full_path = f"{parent_name}.{child_name}" if parent_name else child_name
            if full_path in skip_set:
                continue

            ref_param = next(child.parameters(), None)
            device = ref_param.device if ref_param is not None else torch.device("cpu")
            dtype = ref_param.dtype if ref_param is not None else torch.float32

            if isinstance(child, nn.LayerNorm):
                if int(child.normalized_shape[0]) != d_model:
                    continue
                if skip_unfoldable and not _looks_unit_affine(child):
                    # γ/β not folded — dropping them would corrupt the model.
                    n_unfolded += 1
                    continue
                new = RRNorm(
                    d_model,
                    eps=child.eps if hasattr(child, "eps") else eps,
                    use_scale=use_scale,
                    use_q=use_q,
                    center=center_for_layernorm,
                ).to(device=device, dtype=dtype)
                setattr(parent, child_name, new)
                n_replaced += 1
            elif _looks_like_rmsnorm(child) and _rmsnorm_dim(child) == d_model:
                if skip_unfoldable and not _looks_unit_affine(child):
                    n_unfolded += 1
                    continue
                new = RRNorm(
                    d_model,
                    eps=getattr(child, "eps", None) or getattr(child, "variance_epsilon", eps),
                    use_scale=use_scale,
                    use_q=use_q,
                    center=False,
                ).to(device=device, dtype=dtype)
                setattr(parent, child_name, new)
                n_replaced += 1
    if n_unfolded:
        warnings.warn(
            f"replace_layernorm_with_rrnorm left {n_unfolded} norm(s) of width {d_model} in "
            f"place because their gains are not 1 (or biases not 0); replacing them would drop "
            f"those parameters. Fold the gains into the adjacent linears first "
            f"(substill.profiling.gamma_fold). Replaced {n_replaced}.",
            RuntimeWarning,
            stacklevel=2,
        )
    return n_replaced


def _looks_unit_affine(mod: nn.Module, tol: float = 1e-4) -> bool:
    """Detect whether γ ≈ 1.0 and β ≈ 0.0 (i.e. the norm has been γ-folded)."""
    w = getattr(mod, "weight", None)
    if w is None:
        return True
    if (w - 1.0).abs().max().item() > tol:
        return False
    b = getattr(mod, "bias", None)
    return not (b is not None and b.abs().max().item() > tol)


def _looks_like_rmsnorm(mod: nn.Module) -> bool:
    """Detect HF / Llama-style RMSNorm without importing it."""
    if isinstance(mod, nn.LayerNorm):
        return False
    name = type(mod).__name__
    if "RMSNorm" in name:
        return True
    # Has γ (weight), no β.
    return (
        hasattr(mod, "weight")
        and (hasattr(mod, "variance_epsilon") or hasattr(mod, "eps"))
        and mod.weight is not None
        and mod.weight.dim() == 1
        and getattr(mod, "bias", None) is None
    )


def _rmsnorm_dim(mod: nn.Module) -> int | None:
    if hasattr(mod, "weight") and mod.weight is not None and mod.weight.dim() == 1:
        return int(mod.weight.shape[0])
    return None


__all__ = ["RRNorm", "replace_layernorm_with_rrnorm"]

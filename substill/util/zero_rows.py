"""Keep all-zero embedding rows at zero during training.

Some checkpoints ship tokens whose input embedding is exactly zero; ``JackFram/llama-160m``'s
BOS is one, and every student restricted from it inherits the zero row. A zero hidden state
is harmless in the forward pass -- it gives a uniform prediction -- but it sits where every
RMSNorm's Jacobian is ``1/sqrt(eps)``. Through ``L`` residual layers the gradient reaching
that embedding row grows roughly like ``(1/sqrt(eps))^L``: about 1e34 for a 12-layer model
at ``eps = 1e-6``. That overflows the float32 gradient norm, so clipping zeroes the whole
step, or a strict loop stops. The teacher's row is zero, so the faithful student row stays
zero: drop its gradient.
"""

from __future__ import annotations

import warnings

from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle


def zero_rows(weight: Tensor) -> Tensor:
    """Indices of the rows of a 2-D ``weight`` that are exactly zero."""
    return (weight.detach() == 0).all(dim=1).nonzero().flatten()


def freeze_rows(param: Tensor, rows: Tensor) -> RemovableHandle:
    """Zero the gradient of ``param`` at ``rows`` on every backward pass."""
    rows = rows.to(param.device)
    return param.register_hook(lambda g: g.index_fill(0, rows, 0.0))


def freeze_zero_embedding_rows(model: nn.Module) -> RemovableHandle | None:
    """Apply `freeze_rows` to the input embedding's all-zero rows, warning when there are any.

    Returns the hook handle, or ``None`` when the model has no trainable 2-D input embedding
    or no zero rows.
    """
    get = getattr(model, "get_input_embeddings", None)
    emb = get() if callable(get) else None
    weight = getattr(emb, "weight", None)
    if weight is None or weight.ndim != 2 or not weight.requires_grad:
        return None
    rows = zero_rows(weight)
    if not len(rows):
        return None
    warnings.warn(
        f"{len(rows)} input embedding row(s) are exactly zero (first: token {int(rows[0])}); "
        "keeping them at zero so their gradient cannot overflow the step",
        RuntimeWarning,
        stacklevel=2,
    )
    return freeze_rows(weight, rows)

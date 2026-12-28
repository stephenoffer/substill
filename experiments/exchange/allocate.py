"""Per-layer MLP widths from an additive score, for the ``alloc+`` arms of ``run.py``.

From the outside review's patch. It failed this experiment's allocation rule (see README), so
it lives here rather than in the library.
"""

from __future__ import annotations

import torch
from torch import Tensor


@torch.no_grad()
def allocate_neurons(
    scores: Tensor,
    keep: int,
    *,
    spread: float = 0.1,
    alignment: int = 1,
) -> list[int]:
    """Split a fixed neuron budget across equal-cost, equal-width MLPs.

    Args:
        scores: Nonnegative per-neuron benefits, one layer per row. For example,
            use input second moments times the sensitivity-weighted squared
            norms of writer columns. Use the same normalization across layers.
        keep: Desired mean retained width, a multiple of alignment.
        spread: Maximum deviation in units of the original width, rounded down
            to a whole block. Every layer retains at least one block.
        alignment: Number of neurons per block. Must divide the original width.

    Returns:
        Per-layer widths maximizing the additive score under these constraints.
        This initial allocation ignores interactions and assumes a common cost
        per unit. Nonuniform widths need explicit reconstruction on load.
    """
    if scores.ndim != 2 or not scores.numel() or not scores.is_floating_point():
        raise ValueError("scores must be a nonempty floating point matrix")
    if not scores.isfinite().all() or (scores < 0).any():
        raise ValueError("scores must be finite and nonnegative")
    layers, width = scores.shape
    if type(alignment) is not int or alignment < 1 or width % alignment:
        raise ValueError("alignment must be a positive divisor of width")
    if type(keep) is not int or not 1 <= keep <= width or keep % alignment:
        raise ValueError("keep must be an aligned positive width")
    if not 0 <= spread <= 1:
        raise ValueError("spread must be in [0, 1]")
    radius = int(width * spread / alignment) * alignment
    low, high = max(alignment, keep - radius), min(width, keep + radius)
    if low == keep or high == keep:
        return [keep] * layers
    sorted_scores = scores.detach().to("cpu", torch.float64).sort(1, descending=True).values
    gains = sorted_scores[:, low:high].reshape(layers, -1, alignment).sum(2)
    # Marginal gains are nonincreasing. Block-major stable sorting resolves ties
    # in favor of earlier blocks, giving a uniform allocation on a constant matrix.
    order = gains.T.flatten().argsort(descending=True, stable=True)
    extra = (keep - low) * layers // alignment
    counts = torch.bincount(order[:extra] % layers, minlength=layers)
    return (low + alignment * counts).tolist()

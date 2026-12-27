"""How much to prune each layer: one threshold on the estimated loss, shared by every layer.

:func:`~substill.compression.weight_prune.prune_weights` removes the same share of every row,
so every layer loses the same share. But layers differ in how much the model's loss depends
on them. Measure that with backward passes of the original model (:class:`OutputSensitivity`
records ``E[(dL/dy_i)^2]`` for every output ``i`` of every layer, and the input energy
``E[x_j^2]``), estimate what zeroing each weight alone would cost (:func:`loss_saliency`,
``s_i E[x_j^2] W_ij^2 / 2``), and set one threshold on that estimate for the whole model
(:func:`layer_sparsities`). Each layer's sparsity is the share of its weights below the
threshold, kept within ``spread`` of the overall target; ``prune_weights`` then prunes each
layer to its own sparsity, with the same per-row refit as before.

Measured (no training, every decoder linear layer, against
``prune_weights`` at one sparsity everywhere, ``spread=0.1``): quality kept rose at 50%, 60%
and 70% removed on Qwen2.5-0.5B (+1.0, +3.9, +14.5 points; at 70% perplexity 163 to 82),
Llama-3.2-1B (+3.3, +4.7, +4.6), Llama-3.1-8B (+3.1, +2.0, +6.1) and Gemma-3-1B (+0.5,
+3.1, +3.8; at 70% perplexity 65.0 to 61.1). It lost on Qwen2.5-7B at
70% (-3.3 points, perplexity 20.6 to 23.3) after gaining at 50% and 60% (+0.4, +2.8), and on
Llama-3.2-1B at 80% (-0.6, though perplexity fell from 484 to 286). Weighting by input
energy alone, without the loss gradient, loses: the gradient is what carries the information.

The per-layer targets help most as the targets of
:class:`~substill.compression.gradual.GradualPruner`: pruned gradually during 3,000 steps of
distillation to 70% overall, Qwen2.5-0.5B kept 67.0% of its quality and Llama-3.2-1B 60.9%
(means over three orders of the training data), against 65.0% and 58.1% with every layer at
70% (ten and seven runs), with lower perplexity in every run. At 50% and 60% removed it beat
equal targets by 2.7 to 5.4 points in each of four single runs on the two models, with lower
perplexity in each. Letting layers move further (``spread=0.25``) did not help further (+1.7
and -1.6 points, one run each).

Example::

    with OutputSensitivity(linears) as rec:
        for ids in calib:  # one sequence per backward pass
            model(ids, labels=ids).loss.backward()
    sal = [loss_saliency(lin.weight, rec.sensitivity(i), rec.input_energy(i))
           for i, lin in enumerate(linears)]
    sparsity = layer_sparsities(sal, target=0.6)
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from substill.util.device import accum_device


class OutputSensitivity:
    """Records ``E[(dL/dy)^2]`` per output and ``E[x^2]`` per input of each given layer.

    Use as a context manager around forward and backward passes of the original model, with
    the loss whose sensitivity you want (the next-token loss for an LLM). Each output gradient
    is squared and summed over every position, then averaged; gradients are only seen if the
    layer's output requires grad, so enable grad on the input embeddings when the weights are
    frozen.

    By default every position counts. To leave out padding, set :attr:`mask` to the batch's
    ``(batch, seq)`` attention mask before its forward pass: both statistics then count the
    same positions. A zero gradient is not evidence of padding (a real token can have one), so
    nothing is inferred from it.
    """

    def __init__(self, linears: Sequence[nn.Linear]):
        self.linears = list(linears)
        n = len(self.linears)
        self.total: list[Tensor | None] = [None] * n
        self.count = [0] * n
        self.energy: list[Tensor | None] = [None] * n
        self.rows = [0] * n
        self.mask: Tensor | None = None
        self._handles = []

    def _hook(self, i: int):
        def on_grad(g: Tensor, keep: Tensor | None) -> None:
            g = g.detach().reshape(-1, g.shape[-1]).float()
            g = g if keep is None else g[keep]
            s = g.square().sum(0).to(accum_device(g.device), torch.float64)
            self.total[i] = s if self.total[i] is None else self.total[i] + s
            self.count[i] += len(g)

        def hook(module, args, out):
            x = args[0].detach().reshape(-1, args[0].shape[-1]).float()
            keep = None
            if self.mask is not None:  # bound now: the backward runs after the mask moves on
                keep = self.mask.reshape(-1).to(x.device).bool()
                if len(keep) != len(x):
                    raise ValueError(
                        f"mask covers {len(keep)} positions but layer {i} saw {len(x)} rows"
                    )
                x = x[keep]
            e = x.square().sum(0).to(accum_device(x.device), torch.float64)
            self.energy[i] = e if self.energy[i] is None else self.energy[i] + e
            self.rows[i] += len(x)
            if out.requires_grad:
                out.register_hook(lambda g: on_grad(g, keep))

        return hook

    def __enter__(self) -> OutputSensitivity:
        self._handles = [m.register_forward_hook(self._hook(i)) for i, m in enumerate(self.linears)]
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def sensitivity(self, i: int) -> Tensor:
        """``E[(dL/dy)^2]`` per output of layer ``i``.

        Raises:
            ValueError: If no backward pass reached layer ``i``.
        """
        if self.total[i] is None or not self.count[i]:
            raise ValueError(f"no gradient reached layer {i}: did the loss go backward?")
        return self.total[i] / self.count[i]

    def input_energy(self, i: int) -> Tensor:
        """``E[x^2]`` per input of layer ``i``.

        Raises:
            ValueError: If no forward pass reached layer ``i``.
        """
        if self.energy[i] is None or not self.rows[i]:
            raise ValueError(f"no input reached layer {i}")
        return self.energy[i] / self.rows[i]


def loss_saliency(weight: Tensor, sensitivity: Tensor, energy: Tensor) -> Tensor:
    """Estimated loss increase from zeroing each weight alone, ``s_i E[x_j^2] W_ij^2 / 2``.

    The diagonal (Fisher) estimate: the loss gradient at output ``i`` times what weight ``ij``
    wrote there, squared, with the two treated as independent. Shaped like ``weight``.
    """
    dev = weight.device
    s, e = sensitivity.to(dev, torch.float32), energy.to(dev, torch.float32)
    return 0.5 * s[:, None] * e[None, :] * weight.float().square()


@torch.no_grad()
def layer_sparsities(
    saliencies: Sequence[Tensor],
    target: float,
    *,
    spread: float = 0.1,
    sample: int = 1 << 18,
    seed: int = 0,
) -> list[float]:
    """Each layer's sparsity from one threshold on a saliency shared by every layer.

    Each layer's sparsity is the share of its saliencies below the threshold, clipped to
    ``target +- spread`` and to ``1 - 1/columns`` (every row keeps a weight, as
    :class:`~substill.compression.gradual.GradualPruner` requires); the threshold is set so
    that the weights removed over all layers are exactly ``target`` of the total. Where many
    saliencies tie at the threshold (a constant or all-zero layer), the layers share out
    only the part of the tie the target still needs. Large layers are estimated from a random
    sample of ``sample`` saliencies.

    Args:
        saliencies: One tensor per layer, for example from :func:`loss_saliency`.
        target: The share of all their weights to remove.
        spread: How far a layer's sparsity may move from ``target``. ``0`` gives every layer
            ``target``.
        sample: Saliencies sampled per layer.
        seed: For the sampling.

    Raises:
        ValueError: If ``target`` is outside [0, 1), ``spread`` is negative, a saliency is
            empty or not finite, or the layers cannot remove ``target`` of their weights within
            ``spread`` while every row keeps a weight.
    """
    if not 0 <= target < 1:
        raise ValueError(f"target must be in [0, 1), got {target}")
    if spread < 0:
        raise ValueError(f"spread must be >= 0, got {spread}")
    if not saliencies or sample < 1:
        raise ValueError("need at least one saliency and sample >= 1")
    g = torch.Generator().manual_seed(seed)
    srt, sizes, lo, hi = [], [], [], []
    for s in saliencies:
        if not s.numel():
            raise ValueError("every saliency must hold at least one weight")
        flat = s.detach().flatten()
        if flat.numel() > sample:
            flat = flat[torch.randint(flat.numel(), (sample,), generator=g).to(flat.device)]
        flat = flat.float().cpu()
        if not torch.isfinite(flat).all():
            raise ValueError("saliencies must be finite")
        srt.append(flat.sort().values)
        sizes.append(s.numel())
        cap = 1 - 1 / s.shape[-1]  # the most a pruner removes while every row keeps a weight
        lo.append(min(max(0.0, target - spread), cap))
        hi.append(min(target + spread, cap))
    total = sum(sizes)

    def share(fractions: list[float]) -> float:
        return sum(n * f for n, f in zip(sizes, fractions, strict=True)) / total

    if share(hi) < target - 1e-12:
        raise ValueError(
            f"cannot remove {target} of the weights: with spread={spread} and one weight kept "
            f"per row, the layers can remove at most {share(hi):.6f}"
        )

    def at(t: Tensor, right: bool) -> list[float]:
        """Each layer's share of saliencies below ``t`` (``right``: at or below), clipped."""
        return [
            min(h, max(lo_, torch.searchsorted(v, t, right=right).item() / len(v)))
            for v, lo_, h in zip(srt, lo, hi, strict=True)
        ]

    # The smallest sampled score whose removal, with everything below it, meets the target...
    scores = torch.cat(srt).sort().values
    a, b = 0, len(scores) - 1
    while a < b:
        mid = (a + b) // 2
        a, b = (mid + 1, b) if share(at(scores[mid], right=True)) < target else (a, mid)
    # ...of which only the part of its jump (one sample, or every saliency tied at it) that the
    # target still needs is taken, in proportion across the layers holding it.
    below, through = at(scores[a], right=False), at(scores[a], right=True)
    s0, s1 = share(below), share(through)
    part = 0.0 if s1 <= s0 else min(1.0, max(0.0, (target - s0) / (s1 - s0)))
    return [x + part * (y - x) for x, y in zip(below, through, strict=True)]


__all__ = ["OutputSensitivity", "layer_sparsities", "loss_saliency"]

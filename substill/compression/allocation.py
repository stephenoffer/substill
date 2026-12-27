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
Llama-3.2-1B (+3.3, +4.7, +4.6) and Llama-3.1-8B (+3.1, +2.0, +6.1), and a little on
Gemma-3-1B (+0.8, +0.6, +2.3, with perplexity 70.0 to 71.2 at 70%). It lost on Qwen2.5-7B at
70% (-3.3 points, perplexity 20.6 to 23.3) after gaining at 50% and 60% (+0.4, +2.8), and on
Llama-3.2-1B at 80% (-0.6, though perplexity fell from 484 to 286). Weighting by input
energy alone, without the loss gradient, loses: the gradient is what carries the information.

The per-layer targets help most as the targets of
:class:`~substill.compression.gradual.GradualPruner`: pruned gradually during 3,000 steps of
distillation to 70% overall, Qwen2.5-0.5B kept 67.0% of its quality and Llama-3.2-1B 60.9%
(means over three orders of the training data), against 65.0% and 58.1% with every layer at
70% (ten and seven runs), with lower perplexity in every run. Letting layers move further
(``spread=0.25``) did not help further (+1.7 and -1.6 points, one run each).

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
    """

    def __init__(self, linears: Sequence[nn.Linear]):
        self.linears = list(linears)
        n = len(self.linears)
        self.total: list[Tensor | None] = [None] * n
        self.count = [0] * n
        self.energy: list[Tensor | None] = [None] * n
        self.rows = [0] * n
        self._handles = []

    def _hook(self, i: int):
        def on_grad(g: Tensor) -> None:
            g = g.detach().reshape(-1, g.shape[-1]).float()
            s = g.square().sum(0).to(accum_device(g.device), torch.float64)
            self.total[i] = s if self.total[i] is None else self.total[i] + s
            self.count[i] += len(g)

        def hook(module, args, out):
            x = args[0].detach().reshape(-1, args[0].shape[-1]).float()
            e = x.square().sum(0).to(accum_device(x.device), torch.float64)
            self.energy[i] = e if self.energy[i] is None else self.energy[i] + e
            self.rows[i] += len(x)
            if out.requires_grad:
                out.register_hook(on_grad)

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
        if self.total[i] is None:
            raise ValueError(f"no gradient reached layer {i}: did the loss go backward?")
        return self.total[i] / self.count[i]

    def input_energy(self, i: int) -> Tensor:
        """``E[x^2]`` per input of layer ``i``.

        Raises:
            ValueError: If no forward pass reached layer ``i``.
        """
        if self.energy[i] is None:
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
    ``target +- spread``; the threshold is set so that the weights removed over all layers
    are ``target`` of the total (to within the sampling). Large layers are estimated from a
    random sample of ``sample`` saliencies.

    Args:
        saliencies: One tensor per layer, for example from :func:`loss_saliency`.
        target: The share of all their weights to remove.
        spread: How far a layer's sparsity may move from ``target``. ``0`` gives every layer
            ``target``.
        sample: Saliencies sampled per layer.
        seed: For the sampling.

    Raises:
        ValueError: If ``target`` is outside [0, 1) or ``spread`` is negative.
    """
    if not 0 <= target < 1:
        raise ValueError(f"target must be in [0, 1), got {target}")
    if spread < 0:
        raise ValueError(f"spread must be >= 0, got {spread}")
    g = torch.Generator().manual_seed(seed)
    srt, sizes = [], []
    for s in saliencies:
        flat = s.detach().flatten()
        if flat.numel() > sample:
            flat = flat[torch.randint(flat.numel(), (sample,), generator=g).to(flat.device)]
        srt.append(flat.float().cpu().sort().values)
        sizes.append(s.numel())
    total = sum(sizes)
    lo_s, hi_s = max(0.0, target - spread), min(1.0, target + spread)

    def at(t: float) -> list[float]:
        return [
            min(hi_s, max(lo_s, torch.searchsorted(v, torch.tensor(t)).item() / len(v)))
            for v in srt
        ]

    every = torch.cat(srt)
    lo, hi = every.min().item(), every.max().item()
    for _ in range(100):  # the removed share rises with the threshold
        mid = (lo + hi) / 2
        share = sum(n * f for n, f in zip(sizes, at(mid), strict=True)) / total
        lo, hi = (mid, hi) if share < target else (lo, mid)
    return at(hi)


__all__ = ["OutputSensitivity", "layer_sparsities", "loss_saliency"]

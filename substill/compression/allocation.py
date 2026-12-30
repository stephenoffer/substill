"""How much to prune each layer: one threshold on the estimated loss, shared by every layer.

:func:`~substill.compression.weight_prune.prune_weights` removes the same share of every row,
so every layer loses the same share. But layers differ in how much the model's loss depends
on them. Measure that with backward passes of the original model (:class:`OutputSensitivity`
records ``E[(dL/dy_i)^2]`` for every output ``i`` of every layer, and the input energy
``E[x_j^2]``), score what zeroing each weight alone would cost (:func:`loss_saliency`,
``s_i E[x_j^2] W_ij^2 / 2``, a score whose ranking is what counts), and set one threshold on
that score for the whole model (:func:`layer_sparsities`). Each layer's sparsity is the share
of its weights below the threshold, kept within ``spread`` of the overall target;
``prune_weights`` then prunes each layer to its own sparsity, with the same per-row refit as
before.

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
distillation to 70% overall, Qwen2.5-0.5B kept 67.0% of its quality and Llama-3.2-1B 60.8%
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

from collections.abc import Iterable, Sequence

import torch
from torch import Tensor, nn

from substill.compression.matrices import Matrix, _real_rows, as_matrices, watch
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
    nothing is inferred from it. The mask applies where a layer's rows line up with it: a layer
    a module hook reads (a linear layer, GPT-2's ``Conv1D``, a convolution) that sees exactly as
    many rows as the mask has entries. Every row of any other layer counts, padding included:
    an attention module's projections, a recurrent layer, a stack of experts, and a layer that
    sees another number of rows (a pooled classifier head). Rows are matched by count alone, so
    in an encoder-decoder model whose decoder sequence is as long as the encoder's, the
    encoder's mask applies to the decoder's layers too.

    Any layer :mod:`~substill.compression.matrices` describes can be measured: pass modules
    (each stands for the matrices :func:`~substill.compression.matrices.find` gives it, one
    for a linear layer or a convolution) or :class:`~substill.compression.matrices.Matrix`
    objects. For a matrix of several blocks (a grouped convolution's groups, packed attention
    projections) the statistics come per block, ``(groups, rows)`` and ``(groups, cols)``; for a
    single block they are vectors.
    """

    def __init__(self, linears: Sequence[nn.Module | Matrix]):
        self.matrices = as_matrices(linears)
        self.total = [torch.zeros(m.groups, m.rows, dtype=torch.float64) for m in self.matrices]
        self.count = [torch.zeros(m.groups, dtype=torch.int64) for m in self.matrices]
        self.energy = [torch.zeros(m.groups, m.cols, dtype=torch.float64) for m in self.matrices]
        self.rows = [torch.zeros(m.groups, dtype=torch.int64) for m in self.matrices]
        self.mask: Tensor | None = None
        self._watch = None

    def _call(self, i: int, g0: int, x: Tensor, out: Tensor | None, rows_of) -> None:
        x = x.detach().float()
        # bound now: the backward runs after the mask moves on
        keep = _real_rows(self.matrices[i], x, self.mask)
        if keep is not None:
            x = x[:, keep]
        self._add(self.energy, self.rows, i, g0, x)
        if out is not None and out.requires_grad:
            rows = slice(None) if keep is None else keep
            out.register_hook(
                lambda g: self._add(
                    self.total, self.count, i, g0, rows_of(g.detach()).float()[:, rows]
                )
            )

    @staticmethod
    def _add(sums: list[Tensor], counts: list[Tensor], i: int, g0: int, v: Tensor) -> None:
        """Add ``v``'s squares, ``(blocks, n, size)``, to blocks ``g0, ...`` of entry ``i``."""
        s = v.square().sum(1).to(accum_device(v.device), torch.float64)
        if sums[i].device != s.device:
            sums[i] = sums[i].to(s.device)
        sums[i][g0 : g0 + len(s)] += s
        counts[i][g0 : g0 + len(s)] += v.shape[1]

    def __enter__(self) -> OutputSensitivity:
        self._watch = watch(self.matrices, self._call)
        return self

    def __exit__(self, *exc) -> None:
        if self._watch is not None:
            self._watch.remove()
            self._watch = None

    def _mean(self, sums: list[Tensor], counts: list[Tensor], i: int, what: str) -> Tensor:
        if not counts[i].any():
            raise ValueError(what)
        mean = sums[i] / counts[i].clamp(min=1).to(sums[i].device)[:, None]
        return mean[0] if len(mean) == 1 else mean

    def sensitivity(self, i: int) -> Tensor:
        """``E[(dL/dy)^2]`` per output of layer ``i``; zero in a block no pass reached.

        Raises:
            ValueError: If no backward pass reached layer ``i``.
        """
        return self._mean(
            self.total, self.count, i, f"no gradient reached layer {i}: did the loss go backward?"
        )

    def input_energy(self, i: int) -> Tensor:
        """``E[x^2]`` per input of layer ``i``; zero in a block no pass reached.

        Raises:
            ValueError: If no forward pass reached layer ``i``.
        """
        return self._mean(self.energy, self.rows, i, f"no input reached layer {i}")

    def saliency(self, i: int) -> Tensor:
        """:func:`loss_saliency` of matrix ``i``, shaped ``(groups, rows, cols)``."""
        mat = self.matrices[i]
        s, e = self.sensitivity(i), self.input_energy(i)
        if mat.groups == 1:
            s, e = s[None], e[None]
        return loss_saliency(mat.weight(), s, e)


def loss_saliency(weight: Tensor, sensitivity: Tensor, energy: Tensor) -> Tensor:
    """Score what zeroing each weight alone would cost the loss: ``s_i E[x_j^2] W_ij^2 / 2``.

    The diagonal (Fisher) form: the loss gradient at output ``i`` times what weight ``ij``
    wrote there, squared, with the two treated as independent. Only its ranking means
    anything. With ``s`` from :class:`OutputSensitivity` and a loss averaged over the ``N``
    positions of each backward pass, each position's gradient carries a factor ``1/N``, so the
    value is the Fisher estimate of the loss increase divided by ``N^2``, and backward passes
    over fewer positions weigh more per position. ``N`` is not known here (a loss may leave
    positions out), so nothing is rescaled. Shaped like ``weight``, which may be a stack of
    blocks ``(..., rows, cols)`` with statistics ``(..., rows)`` and ``(..., cols)``.
    """
    dev = weight.device
    s, e = sensitivity.to(dev, torch.float32), energy.to(dev, torch.float32)
    return 0.5 * s[..., :, None] * e[..., None, :] * weight.float().square()


@torch.no_grad()
def layer_sparsities(
    saliencies: Iterable[Tensor],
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
    that the planned shares, weighted by layer size, come to exactly ``target``. Where many
    saliencies tie at the threshold (a constant or all-zero layer), the layers share out
    only the part of the tie the target still needs. Large layers are estimated from a random
    sample of ``sample`` saliencies, so a layer's share is an estimate of the share below the
    threshold. What a pruner then removes can differ from the plan: it rounds each row's
    count with :func:`~substill.compression.weight_prune.kept_per_row` (a 9-input row at 0.5
    keeps 5, so 44% is removed).

    Args:
        saliencies: One tensor per layer, for example from :func:`loss_saliency`, read once:
            a generator keeps only one layer's saliencies in memory at a time.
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
    if sample < 1:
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
    if not sizes:
        raise ValueError("need at least one saliency and sample >= 1")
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

"""Pruning criteria for the topology experiment, beside substill's ``prune_refit`` baseline.

Substill zeroes the weights of each row with the lowest ``W_ij^2 / [A^-1]_jj`` and refits the
rest of the row for the error, where ``A = E[x x^T]`` is the input's Gram matrix. Two things
it does not use:

* **Inputs that barely change.** A weight on an input that is close to constant writes close
  to a constant, ``W_ij E[x_j]``, which a bias can carry for free. With a bias allowed to
  absorb the error, ``min E||(W - W') x - b||^2`` has ``b* = (W - W') mu`` and leaves
  ``tr((W - W') C (W - W')^T)`` with ``C = E[x x^T] - mu mu^T``, the covariance. So the same
  OBS refit run on ``C`` instead of ``A``, plus a bias update, is optimal over a strictly larger
  family: it can never do worse on the layer's own output, and a weight is judged by how much
  its input *varies*, not by how large it is. (:func:`prune_centered`.)
* **What happens downstream.** Substill weighs every output of a layer equally and prunes every
  row by the same fraction. Some outputs feed computations the final prediction barely depends
  on. ``s_i = E[(dL/dy_i)^2]``, measured once by backpropagating the language-model loss of the
  dense model, says how much the prediction reacts to output ``i`` through all later layers;
  :func:`prune_weighted` lets rows compete for the layer's sparsity budget by
  ``s_i W_ij^2 / [A^-1]_jj``. With ``s = 1`` this is SparseGPT's original block-wide choice,
  which the experiment runs as a control so the allocation freedom and the downstream signal
  are measured separately.
* **Errors from the layers above.** Layers are pruned in order, each from the inputs ``x~``
  the already-pruned layers produce, and substill fits each one to its own output on those
  inputs, ``W x~``, so upstream damage is never repaired. Fitting the dense model's output
  instead, ``min E||W x - W' x~||^2`` with ``x`` the dense model's input, lets every layer
  correct what the layers above it broke. It is the same OBS problem on ``x~`` for the weight
  ``W_c = W E[x x~^T] E[x~ x~^T]^-1``, the best map from ``x~`` to the dense output
  (:func:`dense_target`).
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from substill.compression.mlp_width import accum_device
from substill.compression.weight_prune import _inverse_cholesky


def _add(acc: Tensor | None, x: Tensor) -> Tensor:
    x = x.to(accum_device(x.device), torch.float64)
    return x if acc is None else acc + x


class MomentRecorder:
    """Accumulate ``sum x`` and ``sum x x^T`` over the inputs of each given linear layer.

    For the dense-target refit, set ``capture = True`` and run a batch through the dense model's
    layer: its inputs are held, not counted. The next forward pass (``capture = False``), on the
    same positions of the pruned model, also accumulates ``sum x x~^T`` and ``sum x`` of the
    held dense inputs.
    """

    def __init__(self, layers: list[nn.Linear]):
        self.layers = layers
        n = len(layers)
        self.total: list[Tensor | None] = [None] * n
        self.gram: list[Tensor | None] = [None] * n
        self.cross: list[Tensor | None] = [None] * n
        self.dense_total: list[Tensor | None] = [None] * n
        self.count = [0] * n
        self.capture = False
        self._held: list[Tensor | None] = [None] * n
        self._handles = []

    def _hook(self, i: int):
        def hook(module, args):
            a = args[0].detach()
            a = a.reshape(-1, a.shape[-1]).float()
            if self.capture:
                self._held[i] = a
                return
            self.gram[i] = _add(self.gram[i], a.T @ a)
            self.total[i] = _add(self.total[i], a.sum(0))
            self.count[i] += len(a)
            if self._held[i] is not None:
                d, self._held[i] = self._held[i], None
                self.cross[i] = _add(self.cross[i], d.T @ a)
                self.dense_total[i] = _add(self.dense_total[i], d.sum(0))

        return hook

    def __enter__(self) -> MomentRecorder:
        self._handles = [
            m.register_forward_pre_hook(self._hook(i)) for i, m in enumerate(self.layers)
        ]
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def moments(self, i: int) -> tuple[Tensor, Tensor] | None:
        """``(E[x x^T], E[x])`` for layer ``i``, or ``None`` if it never ran."""
        if self.gram[i] is None:
            return None
        n = self.count[i]
        return self.gram[i] / n, self.total[i] / n

    def dense_moments(self, i: int) -> tuple[Tensor, Tensor]:
        """``(E[x x~^T], E[x])``: dense inputs against pruned ones, and the dense mean."""
        n = self.count[i]
        return self.cross[i] / n, self.dense_total[i] / n


def covariance(second: Tensor, mean: Tensor) -> Tensor:
    """``E[x x^T] - mu mu^T``, symmetrised and clamped so rounding cannot make it indefinite."""
    c = second - torch.outer(mean, mean)
    c = (c + c.T) / 2
    d = c.diagonal().clamp_(min=0)
    c.diagonal().copy_(d)
    return c


def _row_mask(score: Tensor, sparsity: float) -> Tensor:
    k = int(sparsity * score.shape[1])
    mask = torch.zeros_like(score, dtype=torch.bool)
    return mask if k == 0 else mask.scatter_(1, score.topk(k, dim=1, largest=False).indices, True)


def _block_mask(score: Tensor, sparsity: float) -> Tensor:
    k = int(sparsity * score.numel())
    mask = torch.zeros(score.numel(), dtype=torch.bool, device=score.device)
    if k:
        mask[score.flatten().topk(k, largest=False).indices] = True
    return mask.view_as(score)


@torch.no_grad()
def prune_weighted(
    weight: Tensor,
    hessian: Tensor,
    sparsity: float,
    row_weight: Tensor | None = None,
    *,
    per_row: bool = False,
    n: int = 0,
    m: int = 0,
    block: int = 128,
    damp: float = 0.01,
) -> Tensor:
    """OBS-prune ``weight`` against ``hessian``, a Gram or covariance matrix; same dtype back.

    Columns go in SparseGPT's order.

    ``per_row`` gives every row the same ``sparsity`` (substill's rule); otherwise rows compete
    within each block of ``block`` columns by ``row_weight[i] * W_ij^2 / [H^-1]_jj``, so the
    layer meets ``sparsity`` while rows that matter downstream keep more. ``n:m`` sparsity is
    chosen within each row's groups, where row weights cannot matter.
    """
    dev = weight.device
    W = weight.detach().to(dev, torch.float32).clone()
    rows, cols = W.shape
    rw = torch.ones(rows, device=dev) if row_weight is None else row_weight.to(dev).float()
    H = hessian.to(dev, torch.float32).clone()
    dead = H.diagonal() <= 0  # inputs that never vary (or never fire) write nothing to refit
    H[dead, dead] = 1
    W[:, dead] = 0
    Hinv = _inverse_cholesky(H, damp)
    for i1 in range(0, cols, block):
        i2 = min(i1 + block, cols)
        W1, Hinv1 = W[:, i1:i2].clone(), Hinv[i1:i2, i1:i2]
        err = torch.zeros_like(W1)
        d = Hinv1.diagonal()
        score = W1.square() / d.square() * rw[:, None]
        if m:
            groups = score.reshape(rows, -1, m)
            drop = groups.topk(m - n, dim=-1, largest=False).indices
            mask = torch.zeros_like(groups, dtype=torch.bool).scatter_(-1, drop, True).view_as(W1)
        else:
            mask = _row_mask(score, sparsity) if per_row else _block_mask(score, sparsity)
        for i in range(i2 - i1):
            w = W1[:, i]
            q = w.masked_fill(mask[:, i], 0)
            e = (w - q) / d[i]
            W1[:, i:] -= e[:, None] * Hinv1[i, i:][None, :]
            W1[:, i] = q
            err[:, i] = e
        W[:, i1:i2] = W1
        W[:, i2:] -= err @ Hinv[i1:i2, i2:]
    W[:, dead] = 0
    return W.to(weight.dtype)


@torch.no_grad()
def prune_centered(
    weight: Tensor,
    second: Tensor,
    mean: Tensor,
    sparsity: float,
    row_weight: Tensor | None = None,
    **kw,
) -> tuple[Tensor, Tensor]:
    """Prune against the input covariance and return ``(new weight, bias change)``.

    The bias change ``(W - W') mu`` carries the mean of everything the pruned and refitted
    weights wrote, so a weight on a near-constant input goes and its contribution stays.
    Keywords are :func:`prune_weighted`'s.
    """
    cov = covariance(second.double(), mean.double())
    new = prune_weighted(weight, cov, sparsity, row_weight, **kw)
    mu = mean.to(weight.device, torch.float32)
    delta = (weight.float() - new.float()) @ mu
    return new, delta


def dense_target(
    weight: Tensor,
    second: Tensor,
    mean: Tensor,
    cross: Tensor,
    dense_mean: Tensor,
    *,
    centered: bool,
    damp: float = 0.01,
) -> tuple[Tensor, Tensor]:
    """The weight whose output on the pruned model's inputs best matches the dense output.

    Returns ``(W_c, hessian)``: prune ``W_c`` against ``hessian``, then, if ``centered``, add
    :func:`dense_bias` to the layer's bias. The solve is a ridge toward ``W``, so with no
    upstream damage (``x~ = x``) ``W_c`` is ``W`` exactly. ``second`` and ``mean`` are the
    pruned inputs' moments; ``cross`` and ``dense_mean`` come from
    :meth:`MomentRecorder.dense_moments`.
    """
    W = weight.double().to(second.device)
    if centered:
        H = covariance(second.double(), mean.double())
        X = cross.double() - torch.outer(dense_mean.double(), mean.double())
    else:
        H, X = second.double(), cross.double()
    lam = damp * H.diagonal().mean()
    eye = torch.eye(len(H), dtype=H.dtype, device=H.device)
    Wc = torch.linalg.solve(H + lam * eye, (W @ X + lam * W).T).T
    return Wc.to(weight.device, torch.float32), H


def dense_bias(weight: Tensor, new: Tensor, mean: Tensor, dense_mean: Tensor) -> Tensor:
    """``W mu - W' mu~``: the bias change that matches the dense output's mean."""
    w, n = weight.float(), new.float()
    return w @ dense_mean.to(w.device, torch.float32) - n @ mean.to(w.device, torch.float32)


class OutputSensitivity:
    """``E[(dL/dy)^2]`` for the output ``y`` of each given linear layer, from backward passes.

    Use around forward and backward passes of the dense model: each layer's output gradient is
    squared and summed over every position, then divided by the number of positions. The
    input energy ``E[x_j^2]`` of each layer is recorded on the same passes.
    """

    def __init__(self, layers: list[nn.Linear]):
        self.layers = layers
        self.total: list[Tensor | None] = [None] * len(layers)
        self.count = [0] * len(layers)
        self.energy: list[Tensor | None] = [None] * len(layers)
        self.rows = [0] * len(layers)
        self._handles = []

    def _hook(self, i: int):
        def on_grad(g: Tensor) -> None:
            g = g.detach().reshape(-1, g.shape[-1]).float()
            s = g.square().sum(0).to(accum_device(g.device), torch.float64)
            self.total[i] = s if self.total[i] is None else self.total[i] + s
            self.count[i] += len(g)

        def hook(module, args, out):
            x = args[0].detach().reshape(-1, args[0].shape[-1]).float()
            self.energy[i] = _add(self.energy[i], x.square().sum(0))
            self.rows[i] += len(x)
            if out.requires_grad:
                out.register_hook(on_grad)

        return hook

    def __enter__(self) -> OutputSensitivity:
        self._handles = [m.register_forward_hook(self._hook(i)) for i, m in enumerate(self.layers)]
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def sensitivity(self, i: int) -> Tensor | None:
        """``E[(dL/dy)^2]`` per output of layer ``i``."""
        return None if self.total[i] is None else self.total[i] / self.count[i]

    def input_energy(self, i: int) -> Tensor | None:
        """``E[x_j^2]`` per input of layer ``i``."""
        return None if self.energy[i] is None else self.energy[i] / self.rows[i]


def loss_saliency(weight: Tensor, sensitivity: Tensor, energy: Tensor) -> Tensor:
    """Estimated loss increase from zeroing each weight alone, ``s_i E[x_j^2] W_ij^2 / 2``.

    The diagonal (Fisher) estimate: the loss gradient at output ``i`` times what weight ``ij``
    wrote there, squared, with the two treated as independent.
    """
    dev = weight.device
    s, e = sensitivity.to(dev, torch.float32), energy.to(dev, torch.float32)
    return 0.5 * s[:, None] * e[None, :] * weight.float().square()


def layer_sparsities(
    samples: dict[str, Tensor], sizes: dict[str, int], target: float, spread: float = 0.1
) -> dict[str, float]:
    """Sparsity per layer from one threshold on a saliency shared by every layer.

    ``samples[name]`` is a random sample of a layer's saliencies and ``sizes[name]`` its weight
    count. Each layer's sparsity is the share of its saliencies below the threshold, clipped to
    ``target +- spread``; the threshold is set so that the weights removed over all layers are
    ``target`` of the total.
    """
    names = list(samples)
    srt = {n: samples[n].float().flatten().sort().values for n in names}
    total = sum(sizes[n] for n in names)
    lo_s, hi_s = max(0.0, target - spread), min(1.0, target + spread)

    def at(t: float) -> dict[str, float]:
        out = {}
        for n in names:
            frac = torch.searchsorted(srt[n], torch.tensor(t)).item() / len(srt[n])
            out[n] = min(hi_s, max(lo_s, frac))
        return out

    every = torch.cat(list(srt.values()))
    lo, hi = every.min().item(), every.max().item()
    for _ in range(100):  # removed share rises with the threshold
        mid = (lo + hi) / 2
        share = sum(sizes[n] * f for n, f in at(mid).items()) / total
        lo, hi = (mid, hi) if share < target else (lo, mid)
    return at(hi)

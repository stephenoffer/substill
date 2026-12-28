"""Prune any network by the signal its weights carry, then prune further while distilling.

The recipe measured on language models, in one call each, for any network whose weight
matrices :mod:`.matrices` describes (linear layers, convolutions, attention, recurrent layers):

1. **Budget.** With a ``loss``, backward passes of the original model estimate what removing
   each weight would cost, and one threshold on that estimate gives each matrix its share of
   the cut (:mod:`.allocation`). Without one, every matrix gets the same share.
2. **Cut and refit.** Matrices are pruned in the order the forward pass reaches them, each
   measured on inputs that come through the matrices already pruned: each row keeps the
   weights that write the most signal and the rest are refitted by least squares to keep its
   output (:func:`~.weight_prune.prune_weights`). This is :func:`prune`.
3. **Prune while distilling.** :func:`prune_while_distilling` cuts a copy part of the way, then
   trains it to match the original while :class:`~.gradual.GradualPruner` removes the rest on a
   cubic schedule, so the last cuts land on a model that has already adapted.

By default the matrices left dense are the output head (the last matrix the forward pass
reaches) and an input stem (the first one, when it is a convolution reading the raw data);
matrices the calibration data never reaches are left alone and reported. Pass ``layers`` to
choose. Matrices are measured a block at a time (a block is a member of an ``nn.ModuleList``,
or of an ``nn.Sequential`` of one module type, such as a transformer layer or a residual
block), each pass stopping once the forward pass leaves the block; when a weight is used more
than once in a forward pass, every pass runs to the end.

:func:`prune_while_distilling` picks its learning rate and starting gap by the model's kind
(:func:`substill.kinds.model_kind`), from the runs measured on that kind; any value passed
explicitly wins.

Example::

    report = substill.prune(model, calib, sparsity=0.5)  # one shot, refitted
    result = substill.prune_while_distilling(
        model, calib, train, sparsity=0.7, steps=3000,  # lr 1e-5: a language model
        loss=lambda m, ids: m(ids, labels=ids).loss,  # per-matrix budget (optional)
    )
    student = result.student
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import math
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor, nn

from substill.compression.allocation import OutputSensitivity, layer_sparsities
from substill.compression.gradual import GradualPruner
from substill.compression.matrices import (
    Matrix,
    as_matrices,
    find,
    slow_attention,
    uncovered,
    watch,
)
from substill.compression.weight_prune import prune_weights
from substill.kinds import KINDS, Kind, model_kind
from substill.losses.generative_kd import forward_kl
from substill.util.batches import logits_of, run, to_device
from substill.util.device import accum_device, eval_mode, resolve_device

Forward = Callable[[nn.Module, Any], Any]
Loss = Callable[[nn.Module, Any], Tensor]


@dataclass
class Pruned:
    """What :func:`prune` did.

    Attributes:
        matrices: The matrices pruned, in the order the forward pass reaches them.
        targets: Each one's planned share of zero weights.
        sparsity: Each one's share of zero weights now.
        dense: Names of the matrices left dense by default (input stem, output head).
        unseen: Names of the matrices the calibration data never reached, left alone.
        uncovered: Parameters with two or more dimensions in no supported module, with their
            sizes: weights the recipe cannot see (see :func:`~.matrices.register`).
    """

    matrices: list[Matrix]
    targets: list[float]
    sparsity: list[float] = field(default_factory=list)
    dense: list[str] = field(default_factory=list)
    unseen: list[str] = field(default_factory=list)
    uncovered: list[tuple[str, int]] = field(default_factory=list)

    @property
    def overall(self) -> float:
        """The share of zero weights over every pruned matrix."""
        sizes = [m.param.numel() for m in self.matrices]
        return sum(s * n for s, n in zip(self.sparsity, sizes, strict=True)) / sum(sizes)

    def measure(self) -> Pruned:
        """Recount :attr:`sparsity` from the weights; returns ``self``."""
        self.sparsity = [float((m.param == 0).float().mean()) for m in self.matrices]
        return self


@dataclass
class Distilled:
    """What :func:`prune_while_distilling` returns.

    Attributes:
        student: The pruned, distilled copy, in eval mode; the original is unchanged.
        pruned: Its matrices, targets and final sparsity.
        losses: The distillation loss at every step.
        cuts: When the pruner cut, and the sparsity after each cut.
        kind: The model's kind, as given or as :func:`~substill.kinds.model_kind` guessed it.
        lr: The peak learning rate used.
        start_gap: The starting gap used.
    """

    student: nn.Module
    pruned: Pruned
    losses: list[float]
    cuts: list[dict]
    kind: Kind | None
    lr: float
    start_gap: float


# prune_while_distilling's defaults by kind; a kind not listed gets START_GAP and must pass lr.
# The rates are those of the measured runs (experiments/refine and experiments/anynet). A
# vision model starts at its target: cutting during training lost there to a one-shot start
# with the same distillation (ViT-B/16 and ResNet-50, 70% removed in 3,000 steps).
LEARNING_RATES: dict[str, float] = {"language": 1e-5, "vision": 1e-4}
START_GAPS: dict[str, float] = {"vision": 0.0}
START_GAP = 0.2


class _StopError(Exception):
    """Raised inside a forward pass once it has gone past the matrices being measured."""


def _plan(model, calib, forward, dev, layers):
    """Trace the forward pass: what to prune, in order, and what to leave.

    Returns the matrices to prune in the order the forward pass reaches them, the names of
    those left dense and of those never reached, and whether a matrix runs more than once in
    a forward pass.
    """
    candidates = find(model) if layers is None else as_matrices(layers)
    if not candidates:
        raise ValueError(f"{type(model).__name__} has no weight matrix substill can prune")
    order: list[int] = []
    repeated = False
    for batch in calib:
        calls: list[int] = []
        with watch(candidates, lambda i, *_, calls=calls: calls.append(i)):
            forward(model, to_device(batch, dev))
        repeated |= len(calls) != len(set(calls))
        last = None
        for i in calls:  # a matrix first seen in this batch goes after the one run before it
            if i not in order:
                order.insert(0 if last is None else order.index(last) + 1, i)
            last = i
    if not order:
        raise ValueError("the calibration data reached none of the weight matrices")
    unseen = [c.name for i, c in enumerate(candidates) if i not in order]
    dense = []
    if layers is None:
        if len(order) > 1 and isinstance(candidates[order[0]].module, nn.modules.conv._ConvNd):
            dense.append(order.pop(0))
        if len(order) > 1:
            dense.append(order.pop())
    return [candidates[i] for i in order], [candidates[i].name for i in dense], unseen, repeated


def _budget(model, mats, calib, loss, sparsity, spread, dev, batches) -> list[float]:
    """Each matrix's sparsity from one threshold on the estimated loss of zeroing each weight.

    A matrix, or a block of one (an expert no token went to), that no gradient reaches does not
    affect the loss, so its weights score zero.
    """
    params = list(model.parameters())
    flags = [p.requires_grad for p in params]
    pruned = {id(m.param) for m in mats}
    # only the outputs' gradients are wanted: each weight's is dropped as soon as it is made
    drop = [m.param.register_post_accumulate_grad_hook(_drop_grad) for m in mats]
    try:
        for p in params:
            p.requires_grad_(id(p) in pruned)
        with (
            eval_mode(model),
            torch.enable_grad(),
            slow_attention(model),
            OutputSensitivity(mats) as rec,
        ):
            for k, batch in enumerate(calib):
                if batches is not None and k >= batches:
                    break
                loss(model, to_device(batch, dev)).backward()
    finally:
        for h in drop:
            h.remove()
        for p, f in zip(params, flags, strict=True):
            p.requires_grad_(f)
    if not any(bool(c.any()) for c in rec.count):
        raise ValueError("the loss's backward pass reached none of the weight matrices")
    saliency = (  # one matrix at a time: all at once is a float32 copy of every weight
        rec.saliency(i) if rec.count[i].any() else torch.zeros(m.groups, m.rows, m.cols)
        for i, m in enumerate(mats)
    )
    return layer_sparsities(saliency, sparsity, spread=spread)


def _drop_grad(param: Tensor) -> None:
    param.grad = None


def _stages(model: nn.Module, mats: list[Matrix]) -> list[list[int]]:
    """Consecutive matrices in the same block form one stage, measured in one pass."""
    owner: dict[int, nn.Module] = {}
    for m in model.modules():  # parents come before their children: the outermost wins
        kids = list(m.children())
        blocks = len(kids) > 1 and (
            isinstance(m, nn.ModuleList)
            or (isinstance(m, nn.Sequential) and len({type(k) for k in kids}) == 1)
        )
        for kid in kids if blocks else ():
            for sub in kid.modules():
                owner.setdefault(id(sub), kid)
    stages, prev = [], None
    for i, mat in enumerate(mats):
        key = id(owner.get(id(mat.module), mat.module))
        if key != prev:
            stages.append([])
        stages[-1].append(i)
        prev = key
    return stages


@torch.no_grad()
def _cut(model, mats, targets, calib, forward, dev, early: bool, n: int, m: int) -> None:
    """Prune each stage in turn on inputs from the stages already pruned, refitting.

    A matrix, or a block of one, that no input reached in its stage's pass is pruned by
    magnitude.
    """
    stages = _stages(model, mats)
    for s, stage in enumerate(stages):
        after = [i for st in stages[s + 1 :] for i in st] if early else []
        idx, size, grams = stage + after, len(stage), {}

        def on_call(k, g0, x, _y, _rows_of, idx=idx, size=size, grams=grams):
            if k >= size:
                raise _StopError
            x = x.detach()
            x = x if x.dtype == torch.float64 else x.float()
            g = (x.transpose(1, 2) @ x).to(accum_device(x.device), torch.float64)
            mat = mats[idx[k]]
            if idx[k] not in grams:
                grams[idx[k]] = g.new_zeros(mat.groups, mat.cols, mat.cols)
            grams[idx[k]][g0 : g0 + len(g)] += g

        with watch([mats[i] for i in idx], on_call):
            for batch in calib:
                with contextlib.suppress(_StopError):
                    forward(model, to_device(batch, dev))
        for i in stage:
            w, gram = mats[i].weight(), grams.get(i)
            new = prune_weights(w, None, targets[i], n=n, m=m, how="magnitude")
            if gram is not None:
                reached = gram.diagonal(dim1=-2, dim2=-1).sum(-1) > 0
                refit = prune_weights(w, gram, targets[i], n=n, m=m, how="refit")
                new = torch.where(reached[:, None, None], refit, new)
            mats[i].assign(new)


def _prepare(model, calib, sparsity, loss, spread, layers, n, m, forward, dev, budget_batches):
    """Plan the cut: matrices in forward order, their targets, and what was left out."""
    if iter(calib) is calib:
        raise ValueError(
            "calib is read several times: pass a list or a DataLoader, not an iterator"
        )
    with eval_mode(model), torch.no_grad(), slow_attention(model):
        mats, dense, unseen, repeated = _plan(model, calib, forward, dev, layers)
    if m:
        bad = [mat.name for mat in mats if mat.cols % m]
        if bad or not 0 < n < m:
            raise ValueError(f"n:m needs 0 < n < m and m dividing every matrix's inputs: {bad}")
        targets = [1 - n / m] * len(mats)
    elif loss is None or spread == 0:
        targets = [float(sparsity)] * len(mats)
    else:
        targets = _budget(model, mats, calib, loss, sparsity, spread, dev, budget_batches)
    return mats, targets, dense, unseen, repeated


def prune(
    model: nn.Module,
    calib: Iterable,
    sparsity: float = 0.5,
    *,
    loss: Loss | None = None,
    spread: float = 0.1,
    layers: Iterable[nn.Module | Matrix] | None = None,
    n: int = 0,
    m: int = 0,
    forward: Forward | None = None,
    budget_batches: int | None = None,
    device: str | torch.device | None = None,
) -> Pruned:
    """Prune ``model``'s weight matrices in place, refitting each as it goes.

    Args:
        model: Any network; :mod:`~substill.compression.matrices` says which layers count.
        calib: Calibration batches, re-iterable (a list or a ``DataLoader``: it is read several
            times). Each is moved to the model's device and passed as
            :func:`substill.util.batches.run` does (a dict by name, a tensor alone, a tuple as
            ``(input, mask, ...)``), or by ``forward``.
        sparsity: The share of the pruned matrices' weights to remove, over all of them.
        loss: ``loss(model, batch)``, a scalar to backpropagate (a language model's next-token
            loss, a classifier's cross-entropy). With it, each matrix's share comes from the
            loss each weight's removal would cost; without it, every matrix gets ``sparsity``.
        spread: How far a matrix's share may move from ``sparsity`` (with ``loss``).
        layers: The modules or matrices to prune. Default: every matrix the forward pass
            reaches but the output head and a convolutional input stem.
        n: With ``m``, the most weights kept in every ``m`` consecutive inputs.
        m: Prune to the ``n:m`` pattern instead (2:4 is the pattern GPUs run faster);
            ``sparsity`` and ``loss`` are then unused.
        forward: ``forward(model, batch)`` for a model called some other way.
        budget_batches: Batches of ``calib`` for the budget's backward passes (default all).
        device: Where the model runs (default: where it is).

    Returns:
        A :class:`Pruned` report.

    Raises:
        ValueError: If ``calib`` is an iterator, no matrix can be pruned, the calibration data
            reaches none, an ``n:m`` pattern does not fit, or the budget cannot meet
            ``sparsity``.
    """
    forward = forward or run
    dev = resolve_device(model, device)
    with _eager_experts(model):
        mats, targets, dense, unseen, repeated = _prepare(
            model, calib, sparsity, loss, spread, layers, n, m, forward, dev, budget_batches
        )
        with eval_mode(model), slow_attention(model):
            _cut(model, mats, targets, calib, forward, dev, not repeated, n, m)
    return Pruned(mats, targets, dense=dense, unseen=unseen, uncovered=uncovered(model)).measure()


@contextlib.contextmanager
def _eager_experts(model: nn.Module) -> Iterator[None]:
    """Run a Hugging Face mixture-of-experts model's experts one by one, through ``F.linear``.

    Its batched expert kernels multiply all the experts at once, where :class:`watch` cannot
    see them; the previous choice is restored on the way out.
    """
    was = getattr(getattr(model, "config", None), "_experts_implementation", None)
    if was in (None, "eager") or not hasattr(model, "set_experts_implementation"):
        yield
        return
    model.set_experts_implementation("eager")
    try:
        yield
    finally:
        model.set_experts_implementation(was)


def _cycle(loader: Iterable) -> Iterator:
    while True:
        empty = True
        for batch in loader:
            empty = False
            yield batch
        if empty:
            raise ValueError("the training data ran out: pass a re-iterable, such as a DataLoader")


def prune_while_distilling(
    model: nn.Module,
    calib: Iterable,
    train: Iterable,
    sparsity: float,
    steps: int,
    lr: float | None = None,
    *,
    kind: Kind | None = None,
    loss: Loss | None = None,
    kd: Callable[[Any, Any, Any], Tensor] | None = None,
    spread: float = 0.1,
    start_gap: float | None = None,
    ramp: float = 0.6,
    every: int = 100,
    layers: Iterable[nn.Module | Matrix] | None = None,
    forward: Forward | None = None,
    budget_batches: int | None = None,
    grad_clip: float | None = 1.0,
    amp: torch.dtype | None = None,
    on_step: Callable[[int, float], None] | None = None,
    device: str | torch.device | None = None,
) -> Distilled:
    """A pruned copy of ``model``, distilled from it while the last cuts are made.

    Each matrix gets a target (from ``loss`` as in :func:`prune`, or ``sparsity``). A copy of
    ``model`` is pruned with refitting to ``start_gap`` below each target, then trained for
    ``steps`` to match ``model``'s outputs on ``train`` while
    :class:`~substill.compression.gradual.GradualPruner` cuts every ``every`` steps over the
    first ``ramp`` of training, until each matrix reaches its target. Optimizer and schedule
    are those of the measured runs: AdamW (betas 0.9 and 0.95, no weight decay), linear warmup
    over 2% of the steps, then cosine decay; the gradient norm is clipped at ``grad_clip``.
    ``lr`` and ``start_gap`` default by the model's kind; a value passed explicitly wins.

    Args:
        model: The original; it is not changed.
        calib: Calibration batches for the budget and the first cut, as in :func:`prune`.
        train: Training batches, cycled until ``steps`` steps have run.
        sparsity: The final share of the pruned matrices' weights to remove.
        steps: Optimizer steps.
        lr: Peak learning rate. Default: by kind, ``1e-5`` for a language model and ``1e-4``
            for a vision model, the rates of the measured runs; any other model must pass it.
        kind: ``"language"``, ``"vision"`` or ``"policy"``. Default: guessed by
            :func:`~substill.kinds.model_kind`.
        loss: As in :func:`prune`: gives each matrix its own target.
        kd: ``kd(student_out, teacher_out, batch)``, the distillation loss. Default: forward
            KL between the two outputs' logits (``.logits``, the tensor itself, or a tuple's
            first item), which suits classifiers and language models; pass another for outputs
            that are not logits.
        spread: As in :func:`prune`.
        start_gap: How far below its target each matrix starts. Default: by kind, ``0`` for
            a vision model (cut once, then distill) and ``0.2`` for any other.
        ramp: Share of ``steps`` spent pruning.
        every: Steps between cuts.
        layers: As in :func:`prune`, given as ``model``'s own modules or matrices.
        forward: As in :func:`prune`; also used for training.
        budget_batches: As in :func:`prune`.
        grad_clip: Gradient-norm clip (``None`` turns it off).
        amp: Run the forward passes under autocast in this dtype (``torch.bfloat16``).
        on_step: ``on_step(step, loss)`` after every step.
        device: As in :func:`prune`.

    Returns:
        A :class:`Distilled` result.

    Raises:
        ValueError: If ``kind`` is not one of :data:`~substill.kinds.KINDS`, or ``lr`` is not
            given for a model whose kind has no measured rate, or a schedule value is
            negative or nonfinite.
    """
    if kind is not None and kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS} or None, got {kind!r}")
    kind = model_kind(model) if kind is None else kind
    if lr is None:
        if kind not in LEARNING_RATES:
            raise ValueError(
                f"pass lr: substill has measured rates for {tuple(LEARNING_RATES)} models, and "
                f"this model's kind is {kind!r}"
            )
        lr = LEARNING_RATES[kind]
    if start_gap is None:
        start_gap = START_GAPS.get(kind, START_GAP)
    if not math.isfinite(lr) or lr < 0:
        raise ValueError("lr must be finite and nonnegative")
    if not math.isfinite(start_gap) or start_gap < 0:
        raise ValueError("start_gap must be finite and nonnegative")
    forward = forward or run
    memo: dict = {}
    student = copy.deepcopy(model, memo)
    if layers is not None:  # the copy's own modules and weights
        layers = [
            dataclasses.replace(x, module=memo[id(x.module)], param=memo[id(x.param)])
            if isinstance(x, Matrix)
            else memo[id(x)]
            for x in layers
        ]
    dev = resolve_device(student, device)
    with _eager_experts(student):
        mats, targets, dense, unseen, repeated = _prepare(
            student, calib, sparsity, loss, spread, layers, 0, 0, forward, dev, budget_batches
        )
        starts = [max(0.0, t - start_gap) for t in targets]
        with eval_mode(student), slow_attention(student):
            _cut(student, mats, starts, calib, forward, dev, not repeated, 0, 0)
        pruner = GradualPruner(mats, targets, steps, ramp=ramp, every=every, start=starts)
        try:
            losses = _distill(
                model, student, train, steps, lr, kd, forward, dev, grad_clip, amp, pruner, on_step
            )
        finally:
            pruner.remove()
    student.eval()
    report = Pruned(mats, targets, dense=dense, unseen=unseen, uncovered=uncovered(student))
    return Distilled(student, report.measure(), losses, pruner.log, kind, lr, start_gap)


def _distill(teacher, student, train, steps, lr, kd, forward, dev, clip, amp, pruner, on_step):
    """Train ``student`` to match ``teacher`` for ``steps``, calling ``pruner.step`` each time."""
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    warm = max(1, steps // 50)
    batches = _cycle(train)
    losses = []
    student.train()
    with eval_mode(teacher):
        for step in range(steps):
            scale = min(1.0, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * step / steps))
            for group in opt.param_groups:
                group["lr"] = lr * scale
            batch = to_device(next(batches), dev)
            with torch.autocast(dev.type, dtype=amp, enabled=amp is not None):
                with torch.no_grad():
                    t_out = forward(teacher, batch)
                s_out = forward(student, batch)
                if kd is None:
                    value = forward_kl(logits_of(s_out).float(), logits_of(t_out).float())
                else:
                    value = kd(s_out, t_out, batch)
            opt.zero_grad(set_to_none=True)
            value.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(params, clip)
            opt.step()
            pruner.step(opt)
            losses.append(float(value.detach()))
            if on_step is not None:
                on_step(step, losses[-1])
    return losses


__all__ = ["Distilled", "Pruned", "prune", "prune_while_distilling"]

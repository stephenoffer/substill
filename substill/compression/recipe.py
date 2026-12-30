"""Prune any network by the signal its weights carry, then prune further while distilling.

The recipe measured on language models, in one call each, for any network whose weight
matrices :mod:`.matrices` describes (linear layers, convolutions, attention, recurrent layers):

1. **Budget.** With a ``loss``, backward passes of the original model score each weight by a
   diagonal Fisher estimate of what removing it would cost, a score whose ranking is what
   counts, and one threshold on that score gives each matrix its share of the cut
   (:mod:`.allocation`). Without one, every matrix gets the same share.
2. **Cut and refit.** Matrices are pruned in the order the forward pass reaches them, each
   measured on inputs that come through the matrices already pruned. Each row keeps the
   weights SparseGPT's sequential score ranks highest, and the kept weights absorb the error
   of those cut, column by column: SparseGPT's approximation to a least-squares refit, not
   its solution. A row the refit leaves worse off than cutting alone is cut with nothing
   refitted (:func:`~.weight_prune.prune_refit`). This is :func:`prune`.
3. **Prune while distilling.** :func:`prune_while_distilling` cuts a copy part of the way, then
   trains it to match the original while :class:`~.gradual.GradualPruner` removes the rest on a
   cubic schedule, so the last cuts land on a model that has already adapted.

By default the output head (the last matrix the forward pass reaches) is left dense, and so is
an input stem (the first one, when it is a convolution reading the raw data) if another matrix
is left to prune; matrices the calibration data never reaches are left alone and reported.
Pass ``layers`` to choose. Matrices are measured a block at a time (a block is a member of an
``nn.ModuleList``, or of an ``nn.Sequential`` of one module type, such as a transformer layer
or a residual block; where such containers nest, as Swin's stages hold its blocks, the
innermost member), each pass stopping once the forward pass leaves the block; when a weight
is used more than once in a forward pass, every pass runs to the end. Experts kept in an
``nn.ModuleList`` are blocks too, so each takes a pass of its own.

:func:`prune_while_distilling` picks its learning rate and starting gap by the model's kind
(:func:`substill.kinds.model_kind`), from the runs measured on that kind; any value passed
explicitly wins.

Example, two alternatives for the same dense model::

    report = substill.prune(model, calib, sparsity=0.5)  # in place: one shot, refitted

    # or leave the model as it is and distill a pruned copy from it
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
    _real_rows,
    as_matrices,
    find,
    slow_attention,
    uncovered,
    watch,
)
from substill.compression.mlp_width import _gram
from substill.compression.weight_prune import prune_weights
from substill.kinds import KINDS, Kind, model_kind
from substill.losses.generative_kd import forward_kl
from substill.util.batches import attention_mask_of, logits_of, run, to_device
from substill.util.device import eval_mode, resolve_device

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
        student: The pruned, distilled copy, in eval mode; the original is unchanged. Float32
            when the original was held in float16 or bfloat16.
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
# with the same distillation (ViT-B/16 and ResNet-50, 70% removed in 3,000 steps). That rests
# on one run per model, lost by 0.7 points (ViT-B/16) and 1.2 points (ResNet-50).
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
    candidates = find(model) if layers is None else _named(model, layers)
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
    if layers is None and len(order) > 1:  # the head, then the stem if another matrix is left
        dense.append(order.pop())
        if len(order) > 1 and isinstance(candidates[order[0]].module, nn.modules.conv._ConvNd):
            dense.insert(0, order.pop(0))
    return [candidates[i] for i in order], [candidates[i].name for i in dense], unseen, repeated


def _named(model: nn.Module, layers: Iterable[nn.Module | Matrix]) -> list[Matrix]:
    """``layers``' matrices, a module's named as its weights are in ``model``.

    A :class:`Matrix` keeps the name it was given.
    """
    names = {id(p): n for n, p in model.named_parameters()}
    out = []
    for layer in layers:
        if isinstance(layer, Matrix):
            out.append(layer)
            continue
        for mat in as_matrices([layer]):
            mat.name = names.get(id(mat.param), mat.name)
            out.append(mat)
    return out


def _budget(model, mats, calib, loss, sparsity, spread, dev, batches) -> list[float]:
    """Each matrix's sparsity from one threshold on every weight's loss saliency.

    A matrix, or a block of one (an expert no token went to), that no gradient reaches does not
    affect the loss, so its weights score zero.
    """
    params = list(model.parameters())
    flags = [p.requires_grad for p in params]
    pruned = {id(m.param) for m in mats}
    drop = []
    try:
        for p in params:
            p.requires_grad_(id(p) in pruned)
        # only the outputs' gradients are wanted: each weight's is dropped as soon as it is made
        for mat in mats:  # a hook needs its weight to require grad, as it now does
            drop.append(mat.param.register_post_accumulate_grad_hook(_drop_grad))
        with (
            eval_mode(model),
            torch.enable_grad(),
            slow_attention(model),
            OutputSensitivity(mats) as rec,
        ):
            for k, batch in enumerate(calib):
                if batches is not None and k >= batches:
                    break
                batch = to_device(batch, dev)
                rec.mask = _padding(batch)
                loss(model, batch).backward()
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


def _padding(batch) -> Tensor | None:
    """The batch's ``(batch, seq)`` attention mask if it marks any position as padding.

    The statistics leave those positions out where a layer's rows line up with the mask
    (:func:`~.matrices._real_rows`); with no mask, or no padding, every row counts.
    """
    mask = attention_mask_of(batch)
    if mask is None or mask.dim() != 2 or bool(mask.all()):
        return None
    return mask


def _stages(model: nn.Module, mats: list[Matrix]) -> list[list[int]]:
    """Consecutive matrices in the same block form one stage, measured in one pass.

    Where blocks nest (Swin's stages hold its blocks), the innermost block is the one that
    counts, so each is measured after the blocks before it are pruned.
    """
    owner: dict[int, nn.Module] = {}
    for m in model.modules():  # parents come before their children: the innermost wins
        kids = list(m.children())
        blocks = len(kids) > 1 and (
            isinstance(m, nn.ModuleList)
            or (isinstance(m, nn.Sequential) and len({type(k) for k in kids}) == 1)
        )
        for kid in kids if blocks else ():
            for sub in kid.modules():
                owner[id(sub)] = kid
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
    padding = [None]  # the current batch's
    for s, stage in enumerate(stages):
        after = [i for st in stages[s + 1 :] for i in st] if early else []
        idx, size, grams = stage + after, len(stage), {}

        def on_call(k, g0, x, _y, _rows_of, idx=idx, size=size, grams=grams):
            if k >= size:
                raise _StopError
            mat = mats[idx[k]]
            keep = _real_rows(mat, x, padding[0])
            g = _gram(x.detach() if keep is None else x.detach()[:, keep])
            if idx[k] not in grams:
                grams[idx[k]] = g.new_zeros(mat.groups, mat.cols, mat.cols)
            grams[idx[k]][g0 : g0 + len(g)] += g

        with watch([mats[i] for i in idx], on_call):
            for batch in calib:
                batch = to_device(batch, dev)
                padding[0] = _padding(batch)
                with contextlib.suppress(_StopError):
                    forward(model, batch)
        for i in stage:
            w, gram = mats[i].weight(), grams.get(i)
            new = prune_weights(w, None, targets[i], n=n, m=m, how="magnitude")
            if gram is not None:
                reached = gram.diagonal(dim1=-2, dim2=-1).sum(-1) > 0
                refit = prune_weights(w, gram, targets[i], n=n, m=m, how="refit")
                # the Gram, and so `reached`, is on the CPU for a model on an Apple GPU
                new = torch.where(reached[:, None, None].to(new.device), refit, new)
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
            ``(input, mask, ...)``), or by ``forward``. Positions a ``(batch, seq)``
            ``attention_mask`` marks as padding are left out of the refit's Grams and the
            budget's statistics wherever a layer's rows line up with the mask (see
            :class:`~substill.compression.allocation.OutputSensitivity`); every row of the
            other layers counts.
        sparsity: The share of the pruned matrices' weights to remove, over all of them.
        loss: ``loss(model, batch)``, a scalar to backpropagate (a language model's next-token
            loss, a classifier's cross-entropy). With it, each matrix's share comes from a
            score that ranks what each weight's removal would cost the loss
            (:func:`~substill.compression.allocation.loss_saliency`); without it, every matrix
            gets ``sparsity``.
        spread: How far a matrix's share may move from ``sparsity`` (with ``loss``).
        layers: The modules or matrices to prune; a module's matrices are named as in
            ``model``. Default: every matrix the forward pass reaches but the output head and a
            convolutional input stem (see the module's description).
        n: With ``m``, the most weights kept in every ``m`` consecutive inputs.
        m: Prune to the ``n:m`` pattern instead; ``sparsity`` and ``loss`` are then unused. On
            a linear layer 2:4 is the pattern GPUs run faster. A convolution's inputs run over
            its input channels and kernel positions, ``(channel, kh, kw)`` flattened, and its
            groups of ``m`` follow that order.
        forward: ``forward(model, batch)`` for a model called some other way.
        budget_batches: Batches of ``calib`` for the budget's backward passes (default all).
        device: Where the model runs (default: where it is).

    Returns:
        A :class:`Pruned` report.

    Raises:
        ValueError: If ``sparsity`` is outside [0, 1), ``n`` is given without ``m``, ``calib``
            is an iterator, no matrix can be pruned, the calibration data reaches none, an
            ``n:m`` pattern does not fit, or the budget cannot meet ``sparsity``.
    """
    if n and not m:
        raise ValueError(f"n={n} needs m: pass both for an n:m pattern, such as n=2, m=4")
    if not m and not 0 <= sparsity < 1:
        raise ValueError(f"sparsity must be in [0, 1), got {sparsity}")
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
    Every parameter of the copy trains, as in those runs. ``lr`` and ``start_gap`` default by
    the model's kind; a value passed explicitly wins.

    A model held in float16 or bfloat16 is copied to float32, since AdamW's small steps round
    away in half precision, so the student returned is float32; floating-point inputs reach it
    in float32. A bfloat16 model's copy then runs under bfloat16 autocast on CUDA or the CPU,
    as in the measured runs, unless ``amp`` says otherwise.

    Args:
        model: The original; it is not changed, and keeps its device, dtype and frozen weights.
        calib: Calibration batches for the budget and the first cut, as in :func:`prune`.
        train: Training batches, cycled until ``steps`` steps have run. Padding is left out of
            the activity the cuts follow as it is out of ``calib``'s statistics.
        sparsity: The final share of the pruned matrices' weights to remove.
        steps: Optimizer steps.
        lr: Peak learning rate. Default: by kind, ``1e-5`` for a language model and ``1e-4``
            for a vision model, the rates of the measured runs; any other model must pass it.
        kind: ``"language"``, ``"vision"`` or ``"policy"``. Default: guessed by
            :func:`~substill.kinds.model_kind`.
        loss: As in :func:`prune`: gives each matrix its own target.
        kd: ``kd(student_out, teacher_out, batch)``, the distillation loss; ``teacher_out``
            is on ``model``'s device. Default: forward KL between the two outputs' logits
            (``.logits``, the tensor itself, or a tuple's first item), over the positions the
            batch's attention mask keeps when it has one shaped like those positions; this suits
            classifiers and language models. Pass another for outputs that are not logits.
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
            Default: none, but for a bfloat16 model (see above).
        on_step: ``on_step(step, loss)`` after every step.
        device: Where the copy runs (default: where ``model`` is). ``model`` stays where it
            is, gets each batch there, and its logits are moved to the copy's device.

    Returns:
        A :class:`Distilled` result.

    Raises:
        ValueError: If ``kind`` is not one of :data:`~substill.kinds.KINDS`, ``lr`` is not
            given for a model whose kind has no measured rate, ``sparsity`` is outside [0, 1),
            ``steps`` or ``every`` is below 1, ``ramp`` is outside (0, 1], or ``lr`` or
            ``start_gap`` is negative or nonfinite. All are checked before the copy is made.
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
    if not 0 <= sparsity < 1:
        raise ValueError(f"sparsity must be in [0, 1), got {sparsity}")
    if steps < 1 or every < 1 or not 0 < ramp <= 1:
        raise ValueError(
            f"need steps >= 1, every >= 1, 0 < ramp <= 1; got {steps}, {every}, {ramp}"
        )
    forward = forward or run
    memo: dict = {}
    student = copy.deepcopy(model, memo)
    half = {p.dtype for p in model.parameters()} & {torch.float16, torch.bfloat16}
    if half:  # in place: the copy's parameters stay the objects memo maps to
        student.float()
    student.requires_grad_(True)
    if layers is not None:  # the copy's own modules and weights
        layers = [
            dataclasses.replace(x, module=memo[id(x.module)], param=memo[id(x.param)])
            if isinstance(x, Matrix)
            else memo[id(x)]
            for x in layers
        ]
    dev = resolve_device(student, device)
    if amp is None and torch.bfloat16 in half and dev.type in ("cuda", "cpu"):
        amp = torch.bfloat16
    s_forward, s_loss = forward, loss
    if half:
        s_forward = _float32(forward, dev)
        s_loss = None if loss is None else _float32(loss, dev)
    with _eager_experts(student):
        mats, targets, dense, unseen, repeated = _prepare(
            student, calib, sparsity, s_loss, spread, layers, 0, 0, s_forward, dev, budget_batches
        )
        starts = [max(0.0, t - start_gap) for t in targets]
        with eval_mode(student), slow_attention(student):
            _cut(student, mats, starts, calib, s_forward, dev, not repeated, 0, 0)
        pruner = GradualPruner(mats, targets, steps, ramp=ramp, every=every, start=starts)
        try:
            losses = _distill(
                model,
                student,
                train,
                steps,
                lr,
                kd,
                (forward, s_forward),
                dev,
                grad_clip,
                amp,
                pruner,
                on_step,
            )
        finally:
            pruner.remove()
    student.eval()
    report = Pruned(mats, targets, dense=dense, unseen=unseen, uncovered=uncovered(student))
    return Distilled(student, report.measure(), losses, pruner.log, kind, lr, start_gap)


def _float32(fn: Callable[[nn.Module, Any], Any], dev: torch.device):
    """``fn(model, batch)`` given the batch's floating-point tensors in float32."""
    return lambda model, batch: fn(model, to_device(batch, dev, torch.float32))


def _autocast(device: torch.device, dtype: torch.dtype | None):
    """Autocast to ``dtype`` on ``device``, or no autocast context at all without a dtype.

    Before torch 2.5, entering ``torch.autocast("mps")`` raises even when it is disabled.
    """
    return contextlib.nullcontext() if dtype is None else torch.autocast(device.type, dtype=dtype)


def _kl(s_out, t_out, batch) -> Tensor:
    """Forward KL between the two outputs' logits, over the positions the attention mask keeps.

    The mask counts when it is shaped like the logits' positions; otherwise every one counts.
    """
    s = logits_of(s_out).float()
    t = logits_of(t_out).float().to(s.device)
    mask = attention_mask_of(batch)
    if mask is None or mask.shape != s.shape[:-1]:
        return forward_kl(s, t)
    return forward_kl(s, t, mask=(mask != 0).to(s.device))


def _distill(teacher, student, train, steps, lr, kd, forwards, dev, clip, amp, pruner, on_step):
    """Train ``student`` to match ``teacher`` for ``steps``, calling ``pruner.step`` each time.

    ``forwards`` holds the teacher's forward and the student's. The teacher gets each batch on
    its own device, wherever the student is.
    """
    t_forward, s_forward = forwards
    t_dev = resolve_device(teacher)  # where its inputs go; it is not moved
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
            raw = next(batches)
            batch = to_device(raw, dev)
            with torch.no_grad(), _autocast(t_dev, amp):
                t_out = t_forward(teacher, to_device(raw, t_dev))
            pruner.mask = _padding(batch)
            with _autocast(dev, amp):
                s_out = s_forward(student, batch)
                value = _kl(s_out, t_out, batch) if kd is None else kd(s_out, t_out, batch)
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

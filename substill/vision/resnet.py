"""Activation-subspace compression + distillation for ResNet-family CNNs.

This is the non-LLM arm of FASD: the same activation-subspace idea (keep the directions
a trained network actually uses; absorb the teacher's weights into them; distil) applied
to convolutional vision models instead of transformer decoders. The core machinery is
already architecture-agnostic — covariance/channel statistics, the conv2d absorbed-init
(``V_out^T W V_in`` lifted over the kernel, see
:func:`substill.compression.absorbed_init.absorbed_weight`), and the KD losses (which operate
on ``(B, num_classes)`` logits unchanged). This module supplies the CNN-specific glue.

**Compression target.** We narrow each ``Bottleneck`` block's *inner* channels
(``conv1``-out / ``conv2`` / ``conv3``-in) while keeping the block's input/output
(residual-stream) width fixed. This is the convolutional analogue of compressing a
transformer FFN's intermediate dimension: it needs no change to the downsample shortcut
or the residual add, so blocks compress independently with no cross-block coupling.

**Why channel *selection* (not PCA rotation).** A BN+ReLU sits between the convs, and
ReLU is element-wise — it does not commute with an arbitrary basis rotation. So we select
the inner channels with the most activation energy (one-hot bases), as the transformer path
does for the FFN intermediate dim. At full width the student reproduces the teacher
bit-for-bit.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..compression.absorbed_init import absorbed_linear_init
from ..losses.generative_kd import KDLoss, kd_loss
from ..util.device import eval_mode, resolve_device
from ..util.precision import Float32Masters

logger = logging.getLogger(__name__)


def _is_bottleneck(m: nn.Module) -> bool:
    """Duck-type a torchvision ``Bottleneck`` (avoid importing torchvision here)."""
    return all(hasattr(m, a) for a in ("conv1", "bn1", "conv2", "bn2", "conv3", "bn3"))


def _bottlenecks(model: nn.Module):
    """Yield ``(name, block)`` for every Bottleneck in the model."""
    for name, m in model.named_modules():
        if _is_bottleneck(m):
            yield name, m


def _onehot(idx: Tensor, n: int) -> Tensor:
    """``(n, k)`` one-hot channel-selection basis from sorted indices ``idx``."""
    E = torch.zeros(n, idx.numel())
    E[idx, torch.arange(idx.numel())] = 1.0
    return E


@torch.no_grad()
def channel_variance_scores(
    model: nn.Module,
    loader: Iterable,
    *,
    n_batches: int = 8,
    device: str | torch.device | None = None,
) -> dict[str, dict[str, Tensor]]:
    """Per-channel activation energy for each Bottleneck's ``conv1``/``conv2`` channels.

    A channel's score is the uncentered second moment ``E[a^2]`` of its activation ``a`` over
    batch and spatial positions, not its variance: a channel with a large constant output
    scores high. A channel is scored where the next conv reads it, ``relu(bn(conv(x)))``:
    BatchNorm renormalizes every channel, so the raw conv output's scale says nothing about
    what the next layer receives (a channel scaled up by ``c`` with its BN statistics scaled to
    match computes the same function but would score ``c^2`` higher before BN).

    Returns ``{block_name: {"conv1": scores(width,), "conv2": scores(width,)}}`` where a
    higher score means more activation energy (the importance signal the builder selects
    on). Cheap: a single forward over ``n_batches`` calibration batches.
    """
    device = resolve_device(model, device)
    blocks = list(_bottlenecks(model))
    acc: dict[str, dict[str, list]] = {
        name: {"conv1": [0.0, 0], "conv2": [0.0, 0]} for name, _ in blocks
    }
    caps: dict[str, dict[str, Tensor]] = {name: {} for name, _ in blocks}
    hooks = []
    for name, blk in blocks:
        hooks.append(
            blk.bn1.register_forward_hook(
                lambda m, i, o, n=name: caps[n].__setitem__("conv1", o.detach().relu())
            )
        )
        hooks.append(
            blk.bn2.register_forward_hook(
                lambda m, i, o, n=name: caps[n].__setitem__("conv2", o.detach().relu())
            )
        )
    try:
        with eval_mode(model):  # measuring only: the caller's model keeps its mode
            for bi, batch in enumerate(loader):
                if bi >= n_batches:
                    break
                x = batch[0] if isinstance(batch, (tuple, list)) else batch
                model(x.to(device))
                for name, _ in blocks:
                    for key in ("conv1", "conv2"):
                        a = caps[name].get(key)
                        if a is None:
                            continue
                        # sum of squares per channel over (B, H, W)
                        s = (a.float() ** 2).sum(dim=(0, 2, 3))
                        acc[name][key][0] = acc[name][key][0] + s
                        acc[name][key][1] += a.shape[0] * a.shape[2] * a.shape[3]
    finally:
        for h in hooks:
            h.remove()
    return {
        name: {k: (acc[name][k][0] / max(1, acc[name][k][1])) for k in ("conv1", "conv2")}
        for name, _ in blocks
    }


@torch.no_grad()
def _bn_like(src: nn.BatchNorm2d, width: int, like: dict) -> nn.BatchNorm2d:
    """An empty ``BatchNorm2d`` of ``width`` channels with ``src``'s options and mode."""
    bn = nn.BatchNorm2d(
        width,
        eps=src.eps,
        momentum=src.momentum,
        affine=src.affine,
        track_running_stats=src.track_running_stats,
        **like,
    )
    return bn.train(src.training)


def _copy_bn_slice(src: nn.Module, dst: nn.Module, idx: Tensor) -> None:
    """Slice a BatchNorm2d's per-channel buffers/params onto ``idx`` channels."""
    for attr in ("weight", "bias", "running_mean", "running_var"):
        s = getattr(src, attr, None)
        d = getattr(dst, attr, None)
        if s is not None and d is not None:
            d.data.copy_(s.detach()[idx].to(d.dtype))
    if getattr(src, "num_batches_tracked", None) is not None:
        dst.num_batches_tracked.data.copy_(src.num_batches_tracked.detach())


@torch.no_grad()
def build_resnet_student(
    teacher: nn.Module,
    scores: dict[str, dict[str, Tensor]],
    *,
    width_ratio: float = 0.5,
    absorbed_init: bool = True,
) -> tuple[nn.Module, dict]:
    """Build a channel-narrowed ResNet student of ``teacher`` and absorb its weights.

    Each Bottleneck's inner width ``w`` is reduced to ``round(w * width_ratio)`` by keeping
    the highest-scoring channels (per ``scores``); ``conv1/conv2/conv3`` and ``bn1/bn2`` are
    rebuilt at the narrowed width and initialized with the conv2d absorbed projection. The
    block input/output channels, downsample, and residual add are untouched. At
    ``width_ratio == 1.0`` the student equals the teacher exactly.

    Returns ``(student, info)`` where ``info`` records per-block original/new widths.
    """
    student = copy.deepcopy(teacher)
    info: dict[str, dict] = {}
    s_blocks = dict(_bottlenecks(student))
    for name, t_blk in _bottlenecks(teacher):
        s_blk = s_blocks[name]
        width = int(t_blk.conv1.out_channels)
        s_width = max(1, int(round(width * width_ratio)))
        info[name] = {"width": width, "s_width": s_width}
        if s_width == width:
            continue  # no compression for this block
        if int(getattr(t_blk.conv2, "groups", 1)) != 1:
            raise NotImplementedError(f"{name}: grouped conv2 (ResNeXt) not supported yet")

        sc = scores.get(name, {})
        idx1 = torch.argsort(sc.get("conv1", torch.ones(width)), descending=True)[:s_width]
        idx2 = torch.argsort(sc.get("conv2", torch.ones(width)), descending=True)[:s_width]
        idx1, idx2 = torch.sort(idx1).values, torch.sort(idx2).values

        c1, c2, c3 = t_blk.conv1, t_blk.conv2, t_blk.conv3
        like = {"device": c1.weight.device, "dtype": c1.weight.dtype}
        new_c1 = nn.Conv2d(
            c1.in_channels,
            s_width,
            c1.kernel_size,
            stride=c1.stride,
            padding=c1.padding,
            dilation=c1.dilation,
            bias=c1.bias is not None,
            **like,
        )
        new_bn1 = _bn_like(t_blk.bn1, s_width, like)
        new_c2 = nn.Conv2d(
            s_width,
            s_width,
            c2.kernel_size,
            stride=c2.stride,
            padding=c2.padding,
            dilation=c2.dilation,
            bias=c2.bias is not None,
            **like,
        )
        new_bn2 = _bn_like(t_blk.bn2, s_width, like)
        new_c3 = nn.Conv2d(
            s_width,
            c3.out_channels,
            c3.kernel_size,
            stride=c3.stride,
            padding=c3.padding,
            dilation=c3.dilation,
            bias=c3.bias is not None,
            **like,
        )

        if absorbed_init:
            E1, E2 = _onehot(idx1, width), _onehot(idx2, width)
            absorbed_linear_init(c1, new_c1, V_in=None, V_out=E1)
            _copy_bn_slice(t_blk.bn1, new_bn1, idx1)
            absorbed_linear_init(c2, new_c2, V_in=E1, V_out=E2)
            _copy_bn_slice(t_blk.bn2, new_bn2, idx2)
            absorbed_linear_init(c3, new_c3, V_in=E2, V_out=None)

        for old, new in ((c1, new_c1), (c2, new_c2), (c3, new_c3)):
            new.train(old.training)  # an eval-mode teacher gives an eval-mode student
        s_blk.conv1, s_blk.bn1 = new_c1, new_bn1
        s_blk.conv2, s_blk.bn2 = new_c2, new_bn2
        s_blk.conv3 = new_c3
    if not info:
        raise ValueError(
            f"{type(teacher).__name__} has no torchvision Bottleneck blocks (conv1-conv3 with "
            f"bn1-bn3), so there is nothing to narrow. ResNet-18/34 BasicBlocks and HF "
            f"ResNetForImageClassification are not supported."
        )
    # The student is fully trainable even if ``teacher`` was frozen (we deepcopy it).
    student.requires_grad_(True)
    return student, info


def _classifier_logits(out) -> Tensor:
    return out.logits if hasattr(out, "logits") else out


@torch.no_grad()
def top1_accuracy(
    model: nn.Module,
    loader: Iterable,
    *,
    device: str | torch.device | None = None,
    max_batches: int | None = None,
) -> float:
    """Compute top-1 classification accuracy of ``model`` over ``loader``."""
    device = resolve_device(model, device)
    correct = total = 0
    with eval_mode(model):
        for bi, batch in enumerate(loader):
            if max_batches is not None and bi >= max_batches:
                break
            x, y = batch[0].to(device), batch[1].to(device)
            pred = _classifier_logits(model(x)).argmax(dim=-1)
            correct += int((pred == y).sum().item())
            total += y.numel()
    return correct / max(1, total)


def distill_classifier(
    teacher: nn.Module,
    student: nn.Module,
    train_loader: Iterable,
    *,
    total_steps: int = 200,
    lr: float = 1e-3,
    temperature: float = 4.0,
    generative_kd: KDLoss = "forward_kl",
    ce_weight: float = 0.1,
    val_loader: Iterable | None = None,
    device: str | torch.device | None = None,
    log_every: int = 50,
) -> dict:
    """Distil a classifier student from a (frozen) teacher on class logits.

    The KD objective is :func:`forward_kl` / :func:`skew_kl` over ``(B, num_classes)``
    logits — the same losses the LLM path uses, no sequence dimension. An optional
    cross-entropy term on the labels (``ce_weight``) stabilizes early training. No
    on-policy/rollout stages (those are language-generation specific).

    ``device=None`` trains where the teacher is and moves the student there, as
    :func:`substill.distill` does; an explicit ``device`` moves both.
    """
    device = resolve_device(teacher, device)  # None: where the teacher already is
    resolve_device(student, device)
    teacher.eval()
    student.train()
    kd_fn = kd_loss(generative_kd)
    trainable = [p for p in student.parameters() if p.requires_grad]
    masters = Float32Masters(trainable)  # a half-precision student steps float32 copies
    params = masters.params(trainable)
    opt = torch.optim.AdamW(params, lr=lr)
    # Losses stay on the device until the loop ends: reading each one back is a sync per step.
    kd_seen: list[Tensor] = []
    ce_seen: list[Tensor] = []
    step = 0
    while step < total_steps:
        start = step
        for batch in train_loader:
            if step >= total_steps:
                break
            x = (batch[0] if isinstance(batch, (tuple, list)) else batch).to(device)
            y = batch[1].to(device) if isinstance(batch, (tuple, list)) and len(batch) > 1 else None
            with torch.no_grad():
                t_logits = _classifier_logits(teacher(x))
            s_logits = _classifier_logits(student(x))
            kd = kd_fn(s_logits, t_logits, temperature=temperature)
            ce = (
                F.cross_entropy(s_logits, y)
                if (y is not None and ce_weight > 0)
                else torch.zeros((), device=device)
            )
            loss = kd + ce_weight * ce
            opt.zero_grad()
            loss.backward()
            masters.take_grads()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            masters.write_back()
            kd_seen.append(kd.detach())
            ce_seen.append(ce.detach())
            if log_every and step % log_every == 0:
                logger.info("step %d/%d kd=%.4f", step, total_steps, float(kd_seen[-1]))
            step += 1
        if step == start:
            raise ValueError("train_loader yielded no batches")
    kd_vals = torch.stack(kd_seen).tolist() if kd_seen else []
    ce_vals = torch.stack(ce_seen).tolist() if ce_seen else []
    history = [
        {"step": i, "kd": k, "ce": c} for i, (k, c) in enumerate(zip(kd_vals, ce_vals, strict=True))
    ]
    out = {"history": history}
    if val_loader is not None:
        out["student_top1"] = top1_accuracy(student, val_loader, device=device)
        out["teacher_top1"] = top1_accuracy(teacher, val_loader, device=device)
    return out


__all__ = [
    "channel_variance_scores",
    "build_resnet_student",
    "distill_classifier",
    "top1_accuracy",
]

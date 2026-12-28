"""Shrink every MLP of a model in one call, choosing units the way measured for its kind.

:func:`shrink_mlps` records each MLP's Gram on calibration batches, picks the units to keep
(:func:`~.mlp_width.energy_units` or :func:`~.exchange.exchange_units`), refits the
down-projection and narrows the MLP (:func:`~.mlp_width.narrow_mlp`). Which units it picks
depends on the model's kind (:func:`substill.kinds.model_kind`) unless ``select`` is given.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import nn

from ..kinds import KINDS, Kind, model_kind
from ..util.batches import attention_mask_of, run, to_device
from ..util.device import eval_mode, resolve_device
from .exchange import exchange_units
from .mlp_width import GramRecorder, energy_units, narrow_mlp, refit_writer

Select = Literal["energy", "obs", "swaps"]
# From experiments/exchange (every MLP halved, no training): choosing units by the error after
# the refit, dropped a block at a time and then exchanged, beat the energy ranking on five vision
# models and SmolVLA, and lost on language models. Kinds not listed, and models of no known
# kind, get "energy".
SELECT: dict[Kind, Select] = {"language": "energy", "vision": "swaps", "policy": "swaps"}
LAYOUTS = (("gate_proj", "up_proj", "down_proj"), ("gate_up_proj", "down_proj"), ("fc1", "fc2"))
ROUND = 32  # kept widths are multiples of this, as fast kernels want


@dataclass(frozen=True)
class ShrunkMLPs:
    """What :func:`shrink_mlps` did.

    Attributes:
        kind: The model's kind, as given or as :func:`~substill.kinds.model_kind` guessed it.
        select: How units were chosen: ``"energy"``, ``"obs"`` or ``"swaps"``.
        widths: Each narrowed MLP's name and its width before and after.
        unseen: MLPs with no unmasked calibration rows, left as they were.
    """

    kind: Kind | None
    select: Select
    widths: dict[str, tuple[int, int]]
    unseen: tuple[str, ...]


def _writer(mlp: nn.Module) -> nn.Linear:
    return mlp.fc2 if hasattr(mlp, "fc2") else mlp.down_proj


@torch.no_grad()
def shrink_mlps(
    model: nn.Module,
    calib: Iterable,
    keep: float = 0.5,
    *,
    select: Select | None = None,
    ridge: float = 0.01,
    kind: Kind | None = None,
    forward: Callable[[nn.Module, Any], Any] | None = None,
    gram_gb: float = 8.0,
    device: str | torch.device | None = None,
) -> ShrunkMLPs:
    """Keep ``keep`` of every MLP's units, in place, refitting each down-projection.

    An MLP is any module with ``gate_proj``/``up_proj``/``down_proj``, ``gate_up_proj``/
    ``down_proj`` or ``fc1``/``fc2`` linear layers. Every MLP keeps the same share of its
    units, rounded to a multiple of 32 (at least 32), and all are measured on the unchanged
    model. A Hugging Face model's ``config.intermediate_size`` is set to the new width when
    every MLP ends up the same width, so ``save_pretrained`` output reloads.

    Args:
        model: The network, changed in place.
        calib: Calibration batches, re-iterable (a list or a ``DataLoader``), passed to the
            model as :func:`substill.util.batches.run` does, or by ``forward``. Positions an
            ``attention_mask`` marks as padding are left out of the Grams.
        keep: The share of each MLP's units to keep, in (0, 1].
        select: How to choose the units. ``"energy"`` ranks each unit by the output energy it
            writes alone (:func:`~.mlp_width.energy_units`, then
            :func:`~.mlp_width.refit_writer`). ``"obs"`` ranks it once by what deleting it
            costs with the others refitted. ``"swaps"`` drops units a block at a time by that
            cost, updating it after each block, then tries exchanges
            (:func:`~.exchange.exchange_units` with its defaults). Default: by kind,
            ``"swaps"`` for vision models and robot policies, ``"energy"`` for language models
            and anything else.
        ridge: The refit's ridge, relative to the units' energy (0.01 in every measured run).
        kind: ``"language"``, ``"vision"`` or ``"policy"``. Default: guessed by
            :func:`~substill.kinds.model_kind`.
        forward: ``forward(model, batch)`` for a model called some other way.
        gram_gb: The most float64 Gram memory to hold at once; more MLPs than fit take more
            passes over ``calib``.
        device: Where the model runs (default: where it is).

    Returns:
        A :class:`ShrunkMLPs` report, naming the kind and selection used.

    Raises:
        ValueError: If ``calib`` is an iterator, ``keep``, ``select``, ``kind`` or ``ridge`` is
            invalid, or the model has no MLP of a known layout.
    """
    if iter(calib) is calib:
        raise ValueError(
            "calib is read more than once: pass a list or a DataLoader, not an iterator"
        )
    if not 0 < keep <= 1:
        raise ValueError(f"keep must be in (0, 1], got {keep}")
    if kind is not None and kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS} or None, got {kind!r}")
    if not math.isfinite(ridge) or ridge <= 0:
        raise ValueError(f"ridge must be positive and finite, got {ridge}")
    if not math.isfinite(gram_gb) or gram_gb <= 0:
        raise ValueError("gram_gb must be positive and finite")
    kind = model_kind(model) if kind is None else kind
    if select is None:
        select = SELECT.get(kind, "energy")
    if select not in ("energy", "obs", "swaps"):
        raise ValueError(f"select must be 'energy', 'obs' or 'swaps', got {select!r}")
    mlps = {
        name: m
        for name, m in model.named_modules()
        if any(all(isinstance(getattr(m, n, None), nn.Linear) for n in lay) for lay in LAYOUTS)
    }
    if not mlps:
        raise ValueError("no MLP with gate_proj/up_proj/down_proj, gate_up_proj/down_proj, fc1/fc2")
    forward = forward or run
    dev = resolve_device(model, device)
    groups, size = [[]], 0.0
    for name, m in mlps.items():
        gb = _writer(m).in_features ** 2 * 8 / 1e9
        if groups[-1] and size + gb > gram_gb:
            groups.append([])
            size = 0.0
        groups[-1].append(name)
        size += gb
    mask = None

    def real(_, a):
        if mask is None:
            return a
        if a.shape[:-1] == mask.shape:
            return a[mask.to(a.device)]
        if a.ndim == 2 and mask.ndim == 2 and a.shape[0] == mask.numel():
            return a[mask.reshape(-1).to(a.device)]
        return a

    fits, unseen = {}, []
    for group in groups:
        with eval_mode(model), GramRecorder([_writer(mlps[n]) for n in group], real) as rec:
            for batch in calib:
                batch = to_device(batch, dev)
                m_ = attention_mask_of(batch)
                mask = None if m_ is None else m_.bool()
                forward(model, batch)
        for name, gram, rows in zip(group, rec.gram, rec.count, strict=True):
            w = _writer(mlps[name]).weight
            n = w.shape[1]
            k = n if keep == 1 else min(n, max(ROUND, round(keep * n / ROUND) * ROUND))
            if gram is None or not rows:
                unseen.append(name)
            elif k < n and select == "energy":
                units = energy_units(gram, w, k)
                fits[name] = units, refit_writer(gram, w, units, ridge)
            elif k < n:
                # "swaps" is exchange_units' measured defaults; "obs" is its one-shot ranking.
                one_shot = {"initial": "obs", "rounds": 0} if select == "obs" else {}
                fit = exchange_units(gram, w, k, ridge=ridge, **one_shot)
                fits[name] = fit.units, fit.writer
        del rec, gram
    widths = {}
    for name, (units, writer) in fits.items():
        widths[name] = _writer(mlps[name]).in_features, len(units)
        narrow_mlp(mlps[name], units, writer_weight=writer)
    config = getattr(model, "config", None)
    after = {_writer(m).in_features for m in mlps.values()}
    if fits and isinstance(getattr(config, "intermediate_size", None), int) and len(after) == 1:
        config.intermediate_size = after.pop()
    return ShrunkMLPs(kind, select, widths, tuple(unseen))

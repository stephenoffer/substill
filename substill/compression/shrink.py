"""Shrink every MLP of a model in one call, choosing units the way measured for its kind.

:func:`shrink_mlps` records each MLP's Gram on calibration batches, picks the units to keep
(:func:`~.mlp_width.energy_units` or :func:`~.exchange.exchange_units`), refits the
down-projection and narrows the MLP (:func:`~.mlp_width.narrow_mlp`). Which units it picks
depends on the model's kind (:func:`substill.kinds.model_kind`) unless ``select`` is given.
With ``refit="paired"`` the writers are refitted block by block on the narrowed network's own
activations instead (:mod:`.paired`).
"""

from __future__ import annotations

import math
import warnings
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
from .paired import check_replay, narrow_blocks

Select = Literal["energy", "obs", "swaps"]
Refit = Literal["independent", "paired"]
# From experiments/exchange (no training): choosing units by the error after the refit,
# dropped a block at a time and then exchanged, beat the energy ranking in 9 of 10 vision pairs
# (five models, keeping 75% and 50% of every MLP) and on SmolVLA (every MLP halved), and lost
# on language models. Kinds not listed, and models of no known kind, get "energy".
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
        refit: How the down-projections were refitted: ``"independent"`` or ``"paired"``.
        skipped: Modules with an MLP's layer names that can't be narrowed safely (other layers
            sized to their width, such as a norm between the two projections, or widths that
            don't match), left as they were.
    """

    kind: Kind | None
    select: Select
    widths: dict[str, tuple[int, int]]
    unseen: tuple[str, ...]
    refit: Refit = "independent"
    skipped: tuple[str, ...] = ()


def _writer(mlp: nn.Module) -> nn.Linear:
    return mlp.fc2 if hasattr(mlp, "fc2") else mlp.down_proj


def _layout(m: nn.Module) -> tuple[str, ...] | None:
    return next(
        (lay for lay in LAYOUTS if all(isinstance(getattr(m, n, None), nn.Linear) for n in lay)),
        None,
    )


def _narrowable(m: nn.Module, layout: tuple[str, ...]) -> bool:
    """Whether :func:`narrow_mlp` can cut this MLP's width without leaving another layer behind."""
    width = getattr(m, layout[-1]).in_features
    factor = 2 if layout[0] == "gate_up_proj" else 1
    if any(getattr(m, n).out_features != factor * width for n in layout[:-1]):
        return False
    own = {id(p) for n in layout for p in getattr(m, n).parameters()}
    others = [t for t in (*m.parameters(), *m.buffers()) if id(t) not in own]
    return not any(width in t.shape for t in others)


@torch.no_grad()
def shrink_mlps(
    model: nn.Module,
    calib: Iterable,
    keep: float = 0.5,
    *,
    select: Select | None = None,
    ridge: float = 0.01,
    refit: Refit = "independent",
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
    every MLP ends up the same width, so ``save_pretrained`` output reloads; a warning says when
    it can't be (a config that stores the width elsewhere, or mixed widths).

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
        refit: ``"independent"`` fits every down-projection on the original model's
            activations, each on its own. ``"paired"`` keeps the same units but fits each
            block's writer in turn on the narrowed network's own activations, toward a target
            that also repairs part of the drift the block receives (:mod:`.paired`); with
            ``select="energy"`` only, for decoders whose blocks add the MLP's write to the
            residual stream unscaled (Llama, Qwen2, SmolLM2). On four such models with no
            training it gave 3.5% lower perplexity on geometric mean, up to 8.3% at half width;
            after the same distillation the two starts ended level, so the gain is in the
            start. It holds every calibration batch's hidden states twice in memory.
        kind: ``"language"``, ``"vision"`` or ``"policy"``. Default: guessed by
            :func:`~substill.kinds.model_kind`.
        forward: ``forward(model, batch)`` for a model called some other way.
        gram_gb: The most float64 Gram memory to hold at once; more MLPs than fit take more
            passes over ``calib``.
        device: Where the model runs (default: where it is).

    Returns:
        A :class:`ShrunkMLPs` report, naming the kind and selection used.

    Raises:
        ValueError: If ``calib`` is an iterator, ``keep``, ``select``, ``refit``, ``kind`` or
            ``ridge`` is invalid, the model has no MLP of a known layout, or ``refit="paired"``
            meets a model whose blocks it can't replay. Nothing is changed when it raises.
    """
    _check(calib, keep, kind, ridge, gram_gb)
    kind = model_kind(model) if kind is None else kind
    select = SELECT.get(kind, "energy") if select is None else select
    if select not in ("energy", "obs", "swaps"):
        raise ValueError(f"select must be 'energy', 'obs' or 'swaps', got {select!r}")
    if refit not in ("independent", "paired"):
        raise ValueError(f"refit must be 'independent' or 'paired', got {refit!r}")
    if refit == "paired" and select != "energy":
        raise ValueError("refit='paired' is measured with select='energy' only")
    found, mlps, skipped = _find_mlps(model)
    blocks = _blocks(model, mlps) if refit == "paired" else {}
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
                paired = refit == "paired"  # refitted later, block by block
                fits[name] = units, None if paired else refit_writer(gram, w, units, ridge)
            elif k < n:
                # "swaps" is exchange_units' measured defaults; "obs" is its one-shot ranking.
                one_shot = {"initial": "obs", "rounds": 0} if select == "obs" else {}
                fit = exchange_units(gram, w, k, ridge=ridge, **one_shot)
                fits[name] = fit.units, fit.writer
        del rec, gram
    widths = {name: (_writer(mlps[name]).in_features, len(u)) for name, (u, _) in fits.items()}
    if refit == "paired" and fits:
        _paired(model, mlps, blocks, fits, calib, forward, dev, ridge)
    else:
        for name, (units, writer) in fits.items():
            narrow_mlp(mlps[name], units, writer_weight=writer)
    config = getattr(model, "config", None)
    after = {_writer(m).in_features for m in (*mlps.values(), *(found[n] for n in skipped))}
    if fits and isinstance(getattr(config, "intermediate_size", None), int) and len(after) == 1:
        config.intermediate_size = after.pop()
    elif fits and config is not None:
        warnings.warn(
            "config.intermediate_size could not follow the new widths (the config keeps the "
            "width elsewhere, or the MLPs now differ in width): a save_pretrained checkpoint "
            "won't reload until the config says the new widths",
            stacklevel=2,
        )
    return ShrunkMLPs(kind, select, widths, tuple(unseen), refit, skipped)


def _check(calib, keep, kind, ridge, gram_gb) -> None:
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


def _find_mlps(model: nn.Module):
    """Every module with an MLP's layer names, those safe to narrow, and the names of the rest."""
    found = {name: m for name, m in model.named_modules() if _layout(m) is not None}
    mlps = {name: m for name, m in found.items() if _narrowable(m, _layout(m))}
    skipped = tuple(name for name in found if name not in mlps)
    if skipped:
        warnings.warn(
            f"left {len(skipped)} MLP-like modules as they are: other layers in them are sized "
            f"to their width, or their widths don't match ({', '.join(skipped[:3])}...)",
            stacklevel=3,
        )
    if not mlps:
        raise ValueError("no MLP with gate_proj/up_proj/down_proj, gate_up_proj/down_proj, fc1/fc2")
    return found, mlps, skipped


def _blocks(model: nn.Module, mlps: dict) -> dict:
    """The decoder block holding each MLP, for the paired refit."""
    owners = {id(m) for m in mlps.values()}
    blocks = {
        id(b.mlp): b
        for b in model.modules()
        if id(getattr(b, "mlp", None)) in owners and hasattr(b, "post_attention_layernorm")
    }
    if len(blocks) != len(mlps):
        raise ValueError(
            "refit='paired' needs every MLP to be the `mlp` of a decoder block with a "
            "`post_attention_layernorm`, as in Llama and Qwen2"
        )
    return blocks


def _paired(model, mlps, blocks, fits, calib, forward, dev, ridge):
    """Narrow every MLP block by block on the narrowed network's own activations."""
    calls, outs = [], []

    def remember(block, args, kwargs):
        if len(args) > 1:
            raise ValueError("refit='paired' needs blocks called with keyword arguments")
        x = args[0] if args else kwargs["hidden_states"]
        kwargs = {k: v for k, v in kwargs.items() if k != "hidden_states"}
        for k in ("past_key_values", "past_key_value"):
            if k in kwargs:
                kwargs[k] = None  # replaying a block must not write to the model's cache
        if "use_cache" in kwargs:
            kwargs["use_cache"] = False
        calls.append((block, x, kwargs))

    def output(block, args, y):
        outs.append(y[0] if isinstance(y, tuple) else y)

    order, inputs, kwargs, masks, seen = None, [], [], [], None
    config = getattr(model, "config", None)
    cache = getattr(config, "use_cache", None)
    hooks = [b.register_forward_pre_hook(remember, with_kwargs=True) for b in blocks.values()]
    hooks += [b.register_forward_hook(output) for b in blocks.values()]
    with eval_mode(model):
        try:
            if cache is not None:
                config.use_cache = False
            for batch in calib:
                batch = to_device(batch, dev)
                calls.clear()
                forward(model, batch)
                called = [b for b, _, _ in calls]
                if order is None:
                    order = called
                    if len({id(b) for b in order}) != len(order) or len(order) != len(blocks):
                        raise ValueError("refit='paired' needs each block called once per forward")
                    seen = [x for _, x, _ in calls] + [outs[-1]]  # to check the replay below
                    for h in hooks[len(blocks) :]:
                        h.remove()
                elif [id(b) for b in called] != [id(b) for b in order]:
                    raise ValueError("refit='paired' needs the blocks called in the same order")
                inputs.append(calls[0][1])
                kwargs.append([kw for _, _, kw in calls])
                mask = attention_mask_of(batch)
                fits_x = mask is not None and mask.shape == calls[0][1].shape[:-1]
                masks.append(mask.bool() if fits_x else None)
        finally:
            for h in hooks:
                h.remove()
            if cache is not None:
                config.use_cache = cache
        del outs[:]
        check_replay(order, inputs[0], kwargs[0], seen)  # raises before anything changes
        names = {id(m): name for name, m in mlps.items()}
        units = [fits.get(names[id(b.mlp)], (None, None))[0] for b in order]
        narrow_blocks(order, inputs, kwargs, masks, units, ridge=ridge)

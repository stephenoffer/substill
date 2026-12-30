"""Device handling shared by every entry point.

The rules:

* ``device=None`` (the default everywhere) means "where the model already is". A function given
  one model leaves it there. A function that trains a student against a teacher
  (:func:`~substill.distill`, :func:`~substill.qad_finetune`,
  :func:`~substill.vision.distill_classifier`) leaves the teacher where it is and moves the
  student to the teacher's input device. Re-absorption measures the teacher where it is and
  edits the student where it is. A teacher is never moved to its student.
* An explicit ``device`` moves the model there (both models, for a teacher and a student).
* A model dispatched over several devices with ``device_map`` (accelerate) cannot be moved as
  a whole and is never moved: it stays, its inputs go to its own input device, and asking for
  another device warns.
* Inputs go to the model's input-embedding device, which is right for dispatched models too.
* Functions that only measure a model put it in eval mode and give it back in the mode it had;
  :func:`~substill.distill` gives both models back in the mode they came in.
* float64 statistics are kept on the CPU when the model is on an Apple GPU, which has no
  float64.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import Tensor, nn


def _input_device(model: nn.Module) -> torch.device:
    try:
        weight = model.get_input_embeddings().weight
    except (AttributeError, NotImplementedError):
        weight = next(model.parameters(), None)
    return weight.device if weight is not None else torch.device("cpu")


def _dispatched(model: nn.Module) -> bool:
    return len(set(getattr(model, "hf_device_map", {}).values())) > 1


def resolve_device(model: nn.Module, device: str | torch.device | None = None) -> torch.device:
    """Return the device ``model``'s inputs belong on, moving the model only if asked to."""
    if device is None:
        return _input_device(model)
    device = torch.device(device)
    if _dispatched(model):
        here = _input_device(model)
        if device != here:
            warnings.warn(
                f"{type(model).__name__} is dispatched over several devices (device_map); it "
                f"is not moved to {device}, and its inputs go to {here}.",
                RuntimeWarning,
                stacklevel=2,
            )
        return here
    model.to(device)
    return device


@contextmanager
def eval_mode(*models: nn.Module) -> Iterator[None]:
    """Put ``models`` in eval mode inside the block; restore every submodule's own mode after.

    Each submodule is restored to the mode it had, so a model in training with a frozen part
    held in eval mode (a BatchNorm, a dropout) comes back exactly as it went in. A submodule
    added inside the block (a quantized layer replacing a linear) takes its model's mode.
    """
    modes = {id(s): (s, s.training) for m in models for s in m.modules()}
    try:
        for m in models:
            m.eval()
        yield
    finally:
        for m in models:
            m.train(modes[id(m)][1])
        for s, was_training in modes.values():
            s.training = was_training


def accum_device(device: str | torch.device) -> torch.device:
    """Where float64 statistics for a model on ``device`` live: there, or on the CPU for MPS."""
    device = torch.device(device)
    return torch.device("cpu") if device.type == "mps" else device


def to_float64(x: Tensor, device: str | torch.device | None = None) -> Tensor:
    """``x`` in float64 on ``device`` (default: :func:`accum_device` of ``x``'s device).

    Moves first, then widens: ``x.to(device, torch.float64)`` on an Apple GPU tensor casts
    before it moves and raises, since MPS has no float64.
    """
    return x.to(accum_device(x.device) if device is None else torch.device(device)).double()


__all__ = ["accum_device", "eval_mode", "resolve_device", "to_float64"]

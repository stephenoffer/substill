"""Short teacher adaptation pass before profiling.

When the distillation corpus differs from the teacher's pretraining
distribution, recalibrating the teacher by a few hundred LM-loss steps
on the distillation corpus improves downstream profile quality. This
is the Minitron "teacher correction" step.

Not called by default. The driver enables it when
``teacher_correction_steps > 0``.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn as nn

from ..util.batches import labels_of, logits_of, run, shift_ce, to_device
from ..util.device import resolve_device


def correct_teacher(
    teacher: nn.Module,
    loader: Iterable,
    *,
    steps: int = 500,
    lr: float = 5e-6,
    grad_accum: int = 1,
    device: str | torch.device | None = None,
    clip_grad: float | None = 1.0,
) -> dict[str, float]:
    """Run a short LM-loss fine-tune of ``teacher`` on ``loader``.

    The teacher's parameters are updated in place. Returns a small
    dict with ``{"initial_loss", "final_loss", "steps"}``. When the loader
    runs out partway through an accumulation group, the partial group is
    still applied, scaled as the mean over the batches it holds; no
    gradient is left on the teacher.
    """
    device = resolve_device(teacher, device)
    teacher.train()
    opt = torch.optim.AdamW([p for p in teacher.parameters() if p.requires_grad], lr=lr)
    opt.zero_grad()

    initial_loss = float("nan")
    last_loss = float("nan")
    seen = 0
    micro = 0
    for batch in loader:
        if seen >= steps:
            break
        batch = to_device(batch, device)
        labels = labels_of(batch)
        if labels is None:
            raise TypeError(f"batch holds no token ids or labels: {type(batch).__name__}")
        loss = shift_ce(logits_of(run(teacher, batch)), labels)
        if not torch.isfinite(loss):
            continue
        if seen == 0 and micro == 0:
            initial_loss = float(loss.detach().item())
        (loss / max(1, grad_accum)).backward()
        micro += 1
        if micro % max(1, grad_accum) == 0:
            if clip_grad is not None:
                torch.nn.utils.clip_grad_norm_(teacher.parameters(), clip_grad)
            opt.step()
            opt.zero_grad()
            seen += 1
        last_loss = float(loss.detach().item())
    tail = micro % max(1, grad_accum)
    if tail and seen < steps:  # the loader ran out mid-group: apply what it holds
        for p in teacher.parameters():
            if p.grad is not None:
                p.grad.mul_(grad_accum / tail)  # each part was divided by grad_accum
        if clip_grad is not None:
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), clip_grad)
        opt.step()
        seen += 1
    opt.zero_grad(set_to_none=True)
    teacher.eval()
    return {"initial_loss": initial_loss, "final_loss": last_loss, "steps": seen}


__all__ = ["correct_teacher"]

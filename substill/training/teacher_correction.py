"""Short teacher adaptation pass before profiling.

When the distillation corpus differs from the teacher's pretraining
distribution, recalibrating the teacher by a few hundred LM-loss steps
on the distillation corpus improves downstream profile quality. This
is the Minitron "teacher correction" step.

Not called by default. To give the student a better initialization, run it before
:func:`substill.profile` and :func:`substill.build_student`. ``distill``'s
``teacher_correction_steps`` runs it too, but after the student was built, so there it only
changes the teacher the student is distilled from.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable

import torch
import torch.nn as nn

from ..util.batches import labels_of, logits_of, run, shift_ce, to_device
from ..util.device import resolve_device
from ..util.validation import check_reiterable
from ..util.zero_rows import freeze_zero_embedding_rows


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

    The teacher's parameters are updated in place, frozen ones included: ``requires_grad`` is
    switched on for the pass and restored after. ``loader`` is cycled until ``steps *
    grad_accum`` batches have been drawn, so a short loader still gets ``steps`` updates. A
    batch whose loss is not finite is skipped but still counts toward that budget, so the
    returned ``steps`` can fall short; a partial accumulation group left at the end is applied,
    scaled as the mean over the batches it holds. No gradient is left on the teacher.

    Half-precision (bf16, fp16) weights are trained through float32 master copies, written back
    after every step: at the default ``lr`` an AdamW update is below bf16's resolution for most
    weights, so updated in place they would barely move. The masters and their AdamW state take
    12 bytes per half-precision weight while this runs. All-zero rows of the input embedding
    (e.g. llama-160m's BOS) are kept at zero, as :func:`substill.distill` keeps the student's
    (see :mod:`substill.util.zero_rows`).

    Returns a small dict with ``{"initial_loss", "final_loss", "steps"}``.

    Raises:
        TypeError: If ``loader`` is a one-shot iterator rather than a re-iterable.
        ValueError: If ``loader`` yields no batches, or the teacher has no floating-point
            parameters to train.
    """
    from .distill import _cycle  # distill imports this module, so not at the top

    check_reiterable("loader", loader)
    device = resolve_device(teacher, device)
    accum = max(1, grad_accum)
    frozen = [p for p in teacher.parameters() if not p.requires_grad and p.is_floating_point()]
    trainable = [p for p in teacher.parameters() if p.requires_grad] + frozen
    if not trainable:
        raise ValueError(f"{type(teacher).__name__} has no floating-point parameters to correct")
    for p in frozen:
        p.requires_grad_(True)
    half = (torch.float16, torch.bfloat16)
    masters = {p: p.detach().float().requires_grad_(True) for p in trainable if p.dtype in half}
    params = [masters.get(p, p) for p in trainable]
    zero_rows_hook = None
    try:
        zero_rows_hook = freeze_zero_embedding_rows(teacher)
        teacher.train()
        opt = torch.optim.AdamW(params, lr=lr)
        opt.zero_grad()

        def update() -> None:
            for p, master in masters.items():
                master.grad = None if p.grad is None else p.grad.float()
                p.grad = None
            if clip_grad is not None:
                torch.nn.utils.clip_grad_norm_(params, clip_grad)
            opt.step()
            opt.zero_grad()
            with torch.no_grad():
                for p, master in masters.items():
                    p.copy_(master)

        initial_loss = float("nan")
        last_loss = float("nan")
        seen = 0
        micro = 0
        for batch in itertools.islice(_cycle(loader), max(0, steps) * accum):
            batch = to_device(batch, device)
            labels = labels_of(batch)
            if labels is None:
                raise TypeError(f"batch holds no token ids or labels: {type(batch).__name__}")
            loss = shift_ce(logits_of(run(teacher, batch)), labels)
            if not torch.isfinite(loss):
                continue
            if seen == 0 and micro == 0:
                initial_loss = float(loss.detach().item())
            (loss / accum).backward()
            micro += 1
            if micro % accum == 0:
                update()
                seen += 1
            last_loss = float(loss.detach().item())
        tail = micro % accum
        if tail:  # skipped batches left a partial group at the end: apply what it holds
            for p in trainable:
                if p.grad is not None:
                    p.grad.mul_(accum / tail)  # each part was divided by accum
            update()
            seen += 1
        opt.zero_grad(set_to_none=True)
    finally:
        if zero_rows_hook is not None:
            zero_rows_hook.remove()
        for p in frozen:
            p.requires_grad_(False)
        teacher.eval()
    return {"initial_loss": initial_loss, "final_loss": last_loss, "steps": seen}


__all__ = ["correct_teacher"]

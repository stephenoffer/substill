"""Multi-stage F-ASD distillation driver.

One call trains a student against its teacher for ``total_steps`` steps:

1. Teacher correction of the caller's teacher, in place, if ``teacher_correction_steps > 0``.
2. A profile of the teacher, unless one is passed.
3. Training on three losses: next-token cross-entropy (weight ``alpha``), the subspace
   feature loss (``beta``) and logit KD (``delta``). The feature objective follows
   ``schedule``; by default Gram, then CKA, then Procrustes, fading out over the last 20%.
4. Projector fold-away once Procrustes leads (or at ``fold_after_frac``).
5. On-policy training from ``on_policy_start`` when ``rollout_prompts`` are given: the
   student's own rollouts are mixed into the batches, where only the KD on the generated
   tokens trains it, and the feature loss's bases are refreshed on them once.
6. Optional periodic re-absorption (GPT-2 students) and a quantization-aware final stage.
"""

from __future__ import annotations

import logging
import math
import warnings
from collections.abc import Iterable, Iterator
from contextlib import contextmanager

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import functional as F

from ..api import DistillResult, TeacherProfile, capture
from ..api import profile as profile_fn
from ..autodetect import BranchSpec
from ..compression.diff_rank import RankBudgetController
from ..compression.quantization import check_bits, qad_finetune, quantize_student
from ..losses.generative_kd import KDLoss, _kl, kd_loss
from ..losses.subspace import F_ASDLoss, Objective, Schedule, default_schedule
from ..util.batches import (
    IGNORE_INDEX,
    attention_mask_of,
    labels_of,
    logits_of,
    next_token_mask,
    run,
    shift_ce,
    to_device,
)
from ..util.device import eval_mode, resolve_device
from ..util.precision import HALF, Float32Masters
from ..util.validation import check_choice
from ..util.zero_rows import freeze_zero_embedding_rows
from .onpolicy import _SAMPLING_ERRORS, ReplayBuffer, RolloutBatch, _rollouts
from .reabsorb import _reset_optim_state, reabsorb_gpt2
from .teacher_correction import correct_teacher

logger = logging.getLogger(__name__)


def distill(
    teacher: nn.Module,
    student: nn.Module,
    train_loader: Iterable,
    *,
    profile: TeacherProfile | None = None,
    val_loader: Iterable | None = None,
    schedule: Schedule | None = None,
    loss_objective: Objective | None = None,
    generative_kd: KDLoss = "skew_kl",
    alpha: float = 1.0,
    beta: float = 0.5,
    delta: float = 1.0,
    temperature: float = 2.0,
    teacher_correction_steps: int = 0,
    on_policy_start: float = 0.5,
    on_policy_ratio: float = 0.5,
    on_policy_batch_size: int = 4,
    quantize: bool = False,
    quantize_bits: int = 4,
    qad_steps: int = 500,
    total_steps: int = 200,
    lr: float = 5e-5,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LambdaLR | None = None,
    rank_controller: RankBudgetController | None = None,
    rank_anneal: float = 0.97,
    grad_clip: float | None = 1.0,
    log_every: int = 50,
    device: str | torch.device | None = None,
    rollout_prompts: Tensor | None = None,
    rollout_prompt_mask: Tensor | None = None,
    generation_max_new_tokens: int = 32,
    fold_after_frac: float | None = None,
    reabsorb_every_steps: int | None = None,
    reabsorb_calib_batches: int = 2,
) -> DistillResult:
    """Distill ``teacher`` into ``student`` and return a :class:`DistillResult`.

    Parameters
    ----------
    train_loader
        Any re-iterable of batches (dicts with ``input_ids``, optionally ``attention_mask``
        and ``labels``), or, when ``profile`` is given, an iterator that never ends. It is
        cycled until ``total_steps`` steps have run, so a finite one-shot iterator
        (``iter(batches)``, a generator) raises ``ValueError`` when its second pass comes up
        empty. With ``profile=None`` it is profiled to its end first, so a one-shot iterator
        is refused up front.
    profile
        The teacher profile from :func:`substill.profile`; computed from ``train_loader``
        when omitted.
    val_loader
        If given, perplexity is measured every ``max(50, total_steps // 20)`` steps and at the
        end, together with forward and reverse KL to the teacher.
    schedule, loss_objective
        The subspace feature objective. Pass a :class:`~substill.losses.subspace.Schedule`
        to stage it, or ``loss_objective`` (``"gram"``, ``"cka"`` or ``"procrustes"``) to
        train that one objective throughout. With neither, :func:`default_schedule` is used.
    generative_kd, temperature
        The logit KD loss and its temperature. With ``"skew_kl"``, on-policy batches switch
        to reverse KL for the last 20% of training.
    alpha, beta, delta
        Weights on the next-token task loss, the feature loss and the KD loss.
    teacher_correction_steps
        Steps of :func:`~substill.correct_teacher` on ``train_loader`` before training (0
        skips it). It fine-tunes the caller's ``teacher`` in place, and runs after the student
        was built, so it cannot improve the student's initialization: for that, call
        :func:`~substill.correct_teacher` first, then :func:`~substill.profile` and
        :func:`~substill.build_student`. With ``profile=None`` the profile is taken from the
        corrected teacher, so its bases are not the ones the student was built in.
    on_policy_start, on_policy_ratio, on_policy_batch_size, rollout_prompts
        From step fraction ``on_policy_start`` on, the student generates continuations of
        ``rollout_prompts`` (at that step, then every ``2 * on_policy_batch_size`` steps) and,
        once ``on_policy_batch_size`` of them exist, a ``on_policy_ratio`` share of batches is
        drawn from them. On those batches the student trains on the KD loss at the positions
        that generated a token, and on the feature loss; its own samples are no target for
        the task loss. The feature loss's bases are refreshed once on rollouts, as soon as
        there are enough. Without ``rollout_prompts`` training stays off-policy. A student
        without ``generate`` raises ``TypeError``.
    rollout_prompt_mask
        The ``attention_mask`` of left-padded ``rollout_prompts``: padding is neither sampled
        from nor trained on.
    generation_max_new_tokens
        Length of each student rollout. A rollout that fails (the prompt plus these tokens
        overrun the position table, say) is recorded as ``rollout_failed`` in the history;
        if none succeeds, ``distill`` warns that every step trained off-policy.
    quantize, quantize_bits, qad_steps
        Quantize the student after training, then fine-tune it for ``qad_steps`` steps.
    total_steps, lr, grad_clip
        Training length, AdamW learning rate (warm-up, then cosine decay) and gradient-norm
        clip (``None`` or 0 disables it). A bf16 or fp16 student runs in its own dtype, and
        AdamW steps float32 master copies of its weights, written back after every step: at
        ``lr=5e-5`` an update is below bfloat16's resolution for every norm gain and about
        half of weights near 0.02, so stepped in place they would never move. The copies and
        their AdamW state take 12 bytes per half-precision weight while this runs.
    optimizer, scheduler
        Your own optimizer, used as is, and optionally a ``LambdaLR`` over it that is stepped
        after every optimizer step; without one, no learning-rate schedule is added. One that
        steps bf16 or fp16 weights itself warns (see ``lr``). The
        feature loss builds its projectors on the first forward; they are then added to this
        optimizer as a new parameter group at ``lr``, with the optimizer's other defaults, and
        follow the scheduler's first lambda.
    rank_controller, rank_anneal
        A differentiable rank controller whose budget penalty joins the loss; its gate
        temperature is annealed by ``rank_anneal`` every evaluation interval.
    log_every
        Log progress every ``log_every`` steps (0 never does) at ``INFO`` level on the
        ``substill`` logger, which Python hides until you configure :mod:`logging`.
    device
        Where to train; ``None`` keeps the teacher where it is and moves the student there.
    fold_after_frac
        Step fraction at which projectors fold into the teacher bases; by default where
        Procrustes first leads the schedule, else 0.40. The ``fold_projectors`` history entry
        lists under ``skipped`` the branches whose projector had no loss-preserving fold and
        stays.
    reabsorb_every_steps, reabsorb_calib_batches
        Every ``reabsorb_every_steps`` steps before the fold, recompute the teacher bases on
        ``reabsorb_calib_batches`` batches and rotate the student into them from the bases it
        is in. GPT-2 students only.

    ``result.profile`` is the profile whose bases the student's weights are in: the one passed
    (or computed), or the last re-absorption's. The on-policy refresh changes only the feature
    loss's target bases, not the student's, so it does not change ``result.profile``.

    Two non-finite losses in a row end training early; a single one halves the learning
    rate and skips the step. Every event is recorded in ``result.history``. A finite loss
    whose gradient is not finite raises ``FloatingPointError`` naming the step, before any
    update from it.

    The feature loss, like the KD and task losses, leaves out padding: only positions the
    batch's ``attention_mask`` marks as real enter it.

    The student is trained in place. Both models come back in the mode (training or eval) they
    came in, submodule by submodule. An all-zero input-embedding row of the student is kept at
    zero during the call only; no hook is left on the returned student.
    """
    if reabsorb_every_steps and not hasattr(getattr(student, "transformer", None), "wte"):
        raise ValueError(
            f"reabsorb_every_steps re-absorbs GPT-2 students only; {type(student).__name__} "
            f"is not one."
        )
    # Check options before any slow work: teacher correction and profiling come first.
    if profile is None and isinstance(train_loader, Iterator):
        raise ValueError(
            "distill(profile=None) profiles train_loader to its end before training, which a "
            "one-shot iterator can't feed twice (an endless one never ends); pass "
            "profile=substill.profile(teacher, calib_batches) or a re-iterable train_loader"
        )
    kd_loss(generative_kd)
    if optimizer is not None:
        _warn_half_precision(optimizer)
    if loss_objective is not None:
        check_choice("loss_objective", loss_objective, Objective)
    if total_steps < 0:
        raise ValueError(f"total_steps must be >= 0, got {total_steps}")
    if not temperature > 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if quantize:
        check_bits(quantize_bits)
    if rollout_prompts is not None and not callable(getattr(student, "generate", None)):
        raise TypeError(
            f"rollout_prompts needs a student that samples: {type(student).__name__} has no "
            f"generate()"
        )
    if rollout_prompt_mask is not None and (
        rollout_prompts is None or rollout_prompt_mask.shape != rollout_prompts.shape
    ):
        raise ValueError(
            f"rollout_prompt_mask must have rollout_prompts' shape "
            f"{None if rollout_prompts is None else tuple(rollout_prompts.shape)}; got "
            f"{tuple(rollout_prompt_mask.shape)}"
        )
    if scheduler is not None:
        if not isinstance(scheduler, torch.optim.lr_scheduler.LambdaLR):
            raise TypeError(
                f"scheduler must be a LambdaLR, whose lambda the projectors' group can share; "
                f"got {type(scheduler).__name__}"
            )
        if optimizer is None or scheduler.optimizer is not optimizer:
            raise ValueError("scheduler must schedule the optimizer passed with it")
    device = resolve_device(teacher, device)  # None: where the teacher already is
    resolve_device(student, device)
    with _as_found(teacher, student):
        history: list[dict] = []
        if teacher_correction_steps > 0:
            tc_stats = correct_teacher(
                teacher, train_loader, steps=teacher_correction_steps, device=device
            )
            history.append({"stage": "teacher_correction", **tc_stats})
        if profile is None:
            profile = profile_fn(teacher, train_loader)
            history.append({"stage": "profile", "n_branches": len(profile.branches)})
        student_profile = profile  # the bases the student is in; only re-absorption moves it

        if schedule is None and loss_objective is None:
            schedule = default_schedule()
        # Projectors are built lazily on the first forward, from the student's branch widths.
        loss_fn = F_ASDLoss(
            profile,
            student_widths=None,
            objective=loss_objective or "procrustes",
            schedule=schedule,
        ).to(device)

        # A half-precision student steps float32 copies of its weights; a caller's optimizer
        # steps what it was given.
        masters = Float32Masters(
            [p for p in student.parameters() if p.requires_grad] if optimizer is None else []
        )
        if optimizer is None:
            optimizer, scheduler = _adamw_warmup_cosine(
                masters.params(p for p in student.parameters() if p.requires_grad)
                + [p for p in loss_fn.parameters() if p.requires_grad],
                lr,
                total_steps,
            )

        replay = ReplayBuffer(capacity=max(64, on_policy_batch_size * 16))
        off_policy = _cycle(train_loader)
        fold_frac = _resolve_fold_frac(schedule, fold_after_frac)
        eval_every = max(50, total_steps // 20)
        folded = refreshed = False
        rollouts_tried = rollouts_made = 0
        nonfinite_in_a_row = 0
        best_metric: float | None = None

        step = 0
        while step < total_steps:
            frac = step / max(1, total_steps)
            student.train()  # periodic evals and rollouts switch it to eval mode
            on_policy = frac >= on_policy_start and rollout_prompts is not None

            # With probability on_policy_ratio, once enough rollouts exist, train on one.
            prompt_lens = None
            if (
                on_policy
                and len(replay) >= on_policy_batch_size
                and torch.rand(1).item() < on_policy_ratio
            ):
                rollout = replay.sample(on_policy_batch_size)
                batch, prompt_lens, source = _rollout_to_batch(rollout), rollout.prompt_lens, "on"
            else:
                batch, source = next(off_policy), "off"
            batch = to_device(batch, device)

            kd_kind = generative_kd
            if source == "on" and generative_kd == "skew_kl" and frac > 0.8:
                kd_kind = "reverse_kl"
            task, sub, kd = _step_losses(
                teacher,
                student,
                batch,
                profile,
                loss_fn,
                frac,
                kd_kind,
                temperature,
                device,
                prompt_lens=None if prompt_lens is None else prompt_lens.to(device),
            )
            # F_ASDLoss builds each projector on its first forward; train it from that step, in
            # a caller's optimizer too, or the fold bakes its random init into the bases.
            _adopt_new_params(optimizer, scheduler, loss_fn, lr)
            total = alpha * task + beta * sub + delta * kd
            budget_loss = None
            if rank_controller is not None:  # DDR: the global parameter budget on the gates
                budget_loss = rank_controller.budget_penalty().to(total.dtype)
                total = total + budget_loss
            losses = {
                "task_loss": float(task.detach().item()),
                "sub_loss": float(sub.detach().item()),
                "kd_loss": float(kd.detach().item()),
            }

            if not torch.isfinite(total):
                nonfinite_in_a_row += 1
                record = {"step": step, "frac": frac, "source": source}
                if nonfinite_in_a_row >= 2:  # stop rather than spin at a degenerate state
                    history.append(
                        {**record, "stage": "nan_abort", "consecutive_trips": nonfinite_in_a_row}
                    )
                    logger.warning("stopped at step %d: two non-finite losses in a row", step)
                    break
                _halve_lr(optimizer, scheduler)
                history.append(
                    {
                        **record,
                        "skipped": "nonfinite_loss",
                        **losses,
                        "lr_after": float(optimizer.param_groups[0]["lr"]),
                    }
                )
                optimizer.zero_grad()
                step += 1
                continue
            nonfinite_in_a_row = 0

            optimizer.zero_grad()
            total.backward()
            masters.take_grads()
            # With clipping off, an infinite bound measures the norm and leaves the gradient as is.
            grad_norm = torch.nn.utils.clip_grad_norm_(
                masters.params(p for p in student.parameters() if p.requires_grad)
                + [p for p in loss_fn.parameters() if p.requires_grad],
                grad_clip if grad_clip is not None and grad_clip > 0.0 else math.inf,
            )
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(
                    f"step {step}: the loss is finite ({float(total.detach()):.4g}) but its "
                    f"gradient norm is {float(grad_norm)}; no update was applied at this step"
                )
            optimizer.step()
            masters.write_back()
            if scheduler is not None:
                scheduler.step()

            total_loss = float(total.detach().item())
            history.append(
                {"step": step, "frac": frac, "source": source, **losses, "total_loss": total_loss}
            )
            if log_every > 0 and (step % log_every == 0 or step == total_steps - 1):
                logger.info(
                    "step %d/%d source=%s task=%.3f sub=%.3f kd=%.3f total=%.3f",
                    step,
                    total_steps,
                    source,
                    losses["task_loss"],
                    losses["sub_loss"],
                    losses["kd_loss"],
                    total_loss,
                )

            # Fold once Procrustes, which is rotation-invariant inside the subspace, leads.
            # Folding earlier freezes a partly trained rotation into the teacher bases.
            if not folded and frac >= fold_frac:
                skipped = loss_fn.fold_projectors_into_(student)  # these keep their projector
                folded = True
                history.append(
                    {
                        "stage": "fold_projectors",
                        "step": step,
                        "fold_frac": frac,
                        "skipped": skipped,
                    }
                )

            # Sample at the first on-policy step, then every 2 * on_policy_batch_size steps.
            if on_policy and (rollouts_tried == 0 or step % max(1, on_policy_batch_size * 2) == 0):
                rollouts_tried += 1
                error = _push_rollouts(
                    student,
                    rollout_prompts,
                    rollout_prompt_mask,
                    replay,
                    generation_max_new_tokens,
                    device,
                )
                if error is None:
                    rollouts_made += 1
                else:
                    history.append({"stage": "rollout_failed", "step": step, "error": error})
                    logger.warning("rollout failed at step %d: %s", step, error)

            # Refresh the feature loss's bases on rollouts once, when there are enough. The
            # student is not rotated into them, so student_profile stays.
            if on_policy and not refreshed and len(replay) >= on_policy_batch_size:
                refreshed = True
                rollouts = [_rollout_to_batch(replay.sample(on_policy_batch_size))]
                try:
                    new_profile = _profile_on(teacher, profile, rollouts)
                    loss_fn.refresh_from_profile(new_profile)
                    profile = new_profile
                    history.append({"stage": "profile_refresh", "step": step})
                except Exception as e:
                    history.append({"stage": "profile_refresh_failed", "error": str(e)})
                    logger.warning("profile refresh failed at step %d: %s", step, e)

            # Periodic re-absorption (PRA): refresh the teacher PCA and rotate the student into
            # the new bases, keeping what it learned. Not after the fold, which composes V into
            # the teacher buffers and leaves no separate subspace to rotate.
            if (
                reabsorb_every_steps
                and not folded
                and step > 0
                and step % reabsorb_every_steps == 0
            ):
                calib = _collect_reabsorb_calib(train_loader, reabsorb_calib_batches, device)
                try:
                    new_profile = reabsorb_gpt2(
                        teacher, student, student_profile, calib, optimizer=optimizer, device=device
                    )
                    for master in masters.reload():  # rotated weights: restart their AdamW
                        _reset_optim_state(optimizer, master)
                    loss_fn.refresh_from_profile(new_profile)
                    profile = student_profile = new_profile
                    logger.info("re-absorbed the student at step %d", step)
                    history.append({"stage": "reabsorb", "step": step, "frac": frac})
                except Exception as e:
                    history.append({"stage": "reabsorb_failed", "step": step, "error": str(e)})
                    logger.warning("re-absorption failed at step %d: %s", step, e)

            if step > 0 and step % eval_every == 0:
                if rank_controller is not None:  # DDR: sharpen the soft gates toward {0, 1}
                    rank_controller.anneal_temperature(rank_anneal)
                    history.append(
                        {
                            "stage": "diff_rank",
                            "step": step,
                            "expected_params": float(rank_controller.expected_params().item()),
                            "budget_loss": float(budget_loss.detach().item()),
                        }
                    )
                if val_loader is not None:
                    ppl = _eval_ppl(student, val_loader, device)
                    if math.isfinite(ppl) and (best_metric is None or ppl < best_metric):
                        best_metric = ppl
                    history.append(
                        {
                            "stage": "periodic_eval",
                            "step": step,
                            "val_ppl": ppl,
                            "best_ppl": best_metric,
                        }
                    )

            step += 1

        if rollouts_tried and not rollouts_made:
            warnings.warn(
                f"on-policy training was asked for, but no rollout succeeded in {rollouts_tried} "
                f"tries, so every step trained off-policy; see the rollout_failed entries in "
                f"result.history",
                RuntimeWarning,
                stacklevel=2,
            )

        if quantize:
            report = quantize_student(student, bits=quantize_bits, group_size=128)
            history.append({"stage": "quantize_student", "replaced": report.replaced})
            if qad_steps > 0:
                qad = qad_finetune(student, teacher, train_loader, steps=qad_steps, device=device)
                history.append({"stage": "qad_finetune", **qad})

        result = DistillResult(student=student, profile=student_profile, history=history)
        if val_loader is not None:
            final = result.final_metric = _eval_ppl(student, val_loader, device)
            if math.isfinite(final) and (best_metric is None or final < best_metric):
                best_metric = final
            result.teacher_metric = _eval_ppl(teacher, val_loader, device)
            result.val_kl_forward = _eval_kl(
                teacher, student, val_loader, device, direction="forward"
            )
            result.val_kl_reverse = _eval_kl(
                teacher, student, val_loader, device, direction="reverse"
            )
        result.best_metric = best_metric
        return result


# -- helpers -----------------------------------------------------------


@contextmanager
def _as_found(teacher: nn.Module, student: nn.Module) -> Iterator[None]:
    """Give both models back in the mode they came in, with no gradient hook left behind.

    The teacher stays in eval mode inside the block, and the training loop switches the student
    to training mode. All-zero embedding rows (e.g. llama-160m's BOS) are kept at zero while
    the student trains (see :mod:`substill.util.zero_rows`); the hook doing that is removed on
    the way out, so the caller's own later training reaches those rows.
    """
    hook = freeze_zero_embedding_rows(student)
    try:
        with eval_mode(teacher, student):
            yield
    finally:
        if hook is not None:
            hook.remove()


def _step_losses(
    teacher, student, batch, profile, loss_fn, frac, kd_kind, temperature, device, prompt_lens=None
):
    """One forward of each model; return the (task, feature, KD) losses for this batch.

    ``prompt_lens`` marks an on-policy batch of rollouts: the student's own samples are no
    target for it, so the task loss is zero, and the KD scores only the positions that sampled
    a generated token (position ``t`` predicts token ``t + 1``), as in on-policy KD (GKD).
    """
    with capture(teacher, profile, detach=True) as t_hiddens, torch.no_grad():
        t_logits = logits_of(run(teacher, batch))
    with capture(student, profile) as s_hiddens:
        s_logits = logits_of(run(student, batch))
    if s_logits.shape != t_logits.shape:  # a student of the teacher's own class matches it
        raise ValueError(
            f"student logits {tuple(s_logits.shape)} and teacher logits "
            f"{tuple(t_logits.shape)} differ; distill needs the same vocabulary and positions"
        )

    labels = labels_of(batch) if prompt_lens is None else None
    task = shift_ce(s_logits, labels) if labels is not None else torch.zeros((), device=device)
    # Tuple and mapping batches mask alike: score position t only when it and t+1 are real.
    mask = next_token_mask(batch)
    if prompt_lens is not None:
        target = torch.arange(1, s_logits.shape[1], device=s_logits.device)
        generated = target[None, :] >= prompt_lens[:, None]
        mask = generated if mask is None else mask & generated
    kd = kd_loss(kd_kind)(
        s_logits[:, :-1].contiguous(),
        t_logits[:, :-1].contiguous(),
        mask=mask,
        temperature=temperature,
    )
    # Features are per position, so a position counts when its own token is real.
    sub = loss_fn(
        dict(s_hiddens.items()),
        dict(t_hiddens.items()),
        step_frac=frac,
        mask=attention_mask_of(batch),
    )
    return task, sub, kd


def _warn_half_precision(optimizer: torch.optim.Optimizer) -> None:
    """Warn when the caller's optimizer steps bf16 or fp16 weights in place."""
    half = {p.dtype for g in optimizer.param_groups for p in g["params"]} & set(HALF)
    if half:
        warnings.warn(
            f"the optimizer passed to distill steps {'/'.join(sorted(str(d)[6:] for d in half))} "
            f"weights in place: at a distillation learning rate most updates are below their "
            f"resolution, so norm gains and many weights would not move. Pass optimizer=None, "
            f"and distill steps float32 copies of them, or train a float32 student.",
            UserWarning,
            stacklevel=3,
        )


def _adamw_warmup_cosine(params, lr: float, total_steps: int):
    """AdamW at ``lr`` on :func:`_warmup_cosine`'s schedule."""
    optimizer = torch.optim.AdamW(params, lr=lr)
    return optimizer, _warmup_cosine(optimizer, total_steps)


def _warmup_cosine(
    optimizer: torch.optim.Optimizer, total_steps: int
) -> torch.optim.lr_scheduler.LambdaLR:
    """The schedule ``distill`` trains on: a short linear warm-up, then cosine decay to zero.

    The warm-up is ``min(50, max(1, total_steps // 20))`` steps. The schedule follows the global
    step only. Re-absorption resets Adam's ``state["step"]`` for the rotated parameters, which
    restarts their bias correction but not this warm-up.
    """
    warmup = min(50, max(1, total_steps // 20))

    def factor(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        progress = (s - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _halve_lr(optimizer, scheduler) -> None:
    for pg in optimizer.param_groups:
        pg["lr"] = max(pg["lr"] * 0.5, 1e-7)
    if scheduler is not None:
        # The scheduler recomputes lr from base_lrs each step; halve those too, or the cut
        # lasts one step.
        scheduler.base_lrs = [max(b * 0.5, 1e-7) for b in scheduler.base_lrs]


def _cycle(loader: Iterable, name: str = "train_loader") -> Iterator:
    """Yield batches from ``loader`` forever, re-iterating it each time it runs out.

    An endless iterator never runs out, so it works too. A finite one-shot iterator (a
    generator, ``iter(list)``) yields nothing on its second pass, which raises.
    """
    passes = 0
    while True:
        empty = True
        for batch in loader:
            empty = False
            yield batch
        if empty:
            if passes:
                raise ValueError(
                    f"{name} ran out after one pass: pass something re-iterable, such as a list "
                    f"or a DataLoader, or an iterator that never ends"
                )
            raise ValueError(f"{name} yielded no batches")
        passes += 1


def _profile_on(teacher, profile: TeacherProfile, loader) -> TeacherProfile:
    """Re-profile the same branches as ``profile`` on ``loader`` (one batch)."""
    branches = [
        BranchSpec(name=b.name, module_path=b.module_path, kind=b.kind, slice=b.slice)  # type: ignore[arg-type]
        for b in profile.branches
    ]
    return profile_fn(
        teacher, loader, branches=branches, n_calib_batches=1, behavioral_calib_batches=1
    )


def _resolve_fold_frac(schedule: Schedule | None, fold_after_frac: float | None) -> float:
    """Pick the step-fraction at which to fold semi-orthogonal projectors.

    When Procrustes becomes the dominant objective, the projector is redundant
    (Procrustes is rotation-invariant inside the retained subspace), so folding
    it into the teacher V buffer is safe. Folding earlier freezes a partly-trained
    rotation at the ``frac >= 0.10`` boundary.
    """
    if fold_after_frac is not None:
        return float(fold_after_frac)
    if schedule is None:
        return 0.40
    for stage in schedule.stages:
        if stage.weights.get("procrustes", 0.0) >= 0.5:
            return float(stage.start_frac)
    return 0.40


def _collect_reabsorb_calib(loader, n: int, device) -> list:
    """Pull ``n`` batches from ``loader`` for PCA refresh. Cheap; cycles loader."""
    out = []
    it = iter(loader)
    for _ in range(max(1, n)):
        try:
            b = next(it)
        except StopIteration:
            it = iter(loader)
            try:
                b = next(it)
            except StopIteration:
                break
        out.append(to_device(b, device))
    return out


def _push_rollouts(student, prompts, prompt_mask, replay, max_new_tokens, device) -> str | None:
    """Sample rollouts of ``prompts`` into ``replay``; return why sampling failed, or ``None``."""
    try:
        rollouts = _rollouts(
            student,
            prompts.to(device),
            max_new_tokens=max_new_tokens,
            prompt_mask=None if prompt_mask is None else prompt_mask.to(device),
        )
    except _SAMPLING_ERRORS as e:
        return f"{type(e).__name__}: {e}"
    replay.add(rollouts)
    return None


def _adopt_new_params(optimizer, scheduler, module: nn.Module, lr: float) -> None:
    """Add parameters ``module`` created since the optimizer was built, at ``lr``.

    With a ``scheduler`` (distill's own, or one passed with the optimizer) they follow its first
    lambda; without one they stay at ``lr``.
    """
    known = {id(p) for group in optimizer.param_groups for p in group["params"]}
    new = [p for p in module.parameters() if p.requires_grad and id(p) not in known]
    if not new:
        return
    optimizer.add_param_group({"params": new, "lr": lr, "initial_lr": lr})
    if scheduler is not None:
        scheduler.base_lrs.append(lr)
        scheduler.lr_lambdas.append(scheduler.lr_lambdas[0])
        optimizer.param_groups[-1]["lr"] = lr * scheduler.lr_lambdas[0](scheduler.last_epoch)


def _rollout_to_batch(r: RolloutBatch) -> dict:
    """A model batch of rollouts. No labels: the student's own samples are not its targets."""
    return {"input_ids": r.sequences, "attention_mask": r.attention_mask}


def _eval_ppl(model, loader, device) -> float:
    """Perplexity over every scored target: ``exp(sum NLL / count)``; NaN if there is none.

    A target counts when it and the position predicting it are real tokens (see
    :func:`~substill.util.batches.labels_of`), so padding never enters, on either side.
    """
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    with torch.no_grad():
        for batch in loader:
            batch = to_device(batch, device)
            labels = labels_of(batch)
            if labels is None:
                continue
            targets = labels[..., 1:]
            n = int((targets != IGNORE_INDEX).sum())
            if n == 0:  # nothing to score here; a mean over it would be NaN
                continue
            logits = logits_of(run(model, batch))[..., :-1, :]
            total_nll += float(
                F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]).float(),
                    targets.reshape(-1),
                    ignore_index=IGNORE_INDEX,
                    reduction="sum",
                )
            )
            total_tokens += n
    if total_tokens == 0:
        return float("nan")
    return float(torch.exp(torch.tensor(total_nll / total_tokens)).item())


def _eval_kl(
    teacher: nn.Module,
    student: nn.Module,
    loader: Iterable,
    device: str | torch.device,
    *,
    direction: str = "forward",
) -> float:
    """Token-averaged KL between teacher and student logits, over every real position.

    Each real position's distribution counts, including the last one's (which predicts past
    the batch); training's KD scores only positions whose next token is real. Padding is left
    out the same way for mapping and tuple batches.

    ``direction="forward"`` is ``KL(teacher || student)``; ``"reverse"`` is
    ``KL(student || teacher)``. PPL alone doesn't tell you whether
    distillation actually moved the student toward the teacher; reporting
    both directions is also diagnostic — disagreement between forward and
    reverse trends across rungs flags mode-collapse vs mass-covering issues.
    """
    teacher.eval()
    student.eval()
    total = 0.0
    n = 0
    with torch.no_grad():
        for batch in loader:
            batch = to_device(batch, device)
            t_logits = logits_of(run(teacher, batch))
            s_logits = logits_of(run(student, batch))
            mask = attention_mask_of(batch)
            t_logp = F.log_softmax(t_logits.float(), dim=-1)
            s_logp = F.log_softmax(s_logits.float(), dim=-1)
            if direction == "forward":
                kl = _kl(t_logp, s_logp)
            elif direction == "reverse":
                kl = _kl(s_logp, t_logp)
            else:
                raise ValueError(f"unknown direction: {direction!r}")
            if mask is not None:
                m = mask.to(kl.dtype)
                total += float((kl * m).sum().item())
                n += int(m.sum().item())
            else:
                total += float(kl.sum().item())
                n += int(kl.numel())
    return total / max(1, n)


__all__ = ["distill"]

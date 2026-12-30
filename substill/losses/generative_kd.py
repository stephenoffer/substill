"""Generative-KD losses.

- :func:`forward_kl` — the classical teacher-distribution-anchored KL
  used in Hinton-style distillation.
- :func:`reverse_kl` — student-distribution-anchored KL (mode-seeking),
  argued by MiniLLM to be better for generative LMs.
- :func:`skew_kl` — DistiLLM's interpolated target
  ``alpha * p_t + (1 - alpha) * p_s``.
- :func:`contrastive_response_loss` — DistiLLM-2-style margin loss that
  encourages higher student log-probability on teacher-generated
  responses than on student-generated responses.

The KL losses return scalars averaged over tokens; a boolean or float mask ``(B, T)`` skips or
downweights specific tokens (e.g. padding, prompt), and ``temperature`` softens the
distributions like classic KD. A ``-inf`` logit counts as probability zero (``0 log 0 = 0``),
so a vocabulary column masked out on either side adds nothing, and the loss is ``+inf`` only
where one distribution puts mass the other excludes. :func:`contrastive_response_loss`
instead averages over sequences, each scored by its summed log-probability.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Literal

import torch
from torch import Tensor
from torch.nn import functional as F

from ..util.validation import check_choice

KDLoss = Literal["forward_kl", "reverse_kl", "skew_kl", "distillm_skl", "distillm_srkl"]
SkewDirection = Literal["student_to_mix", "teacher_to_mix"]


def _log_probs(logits: Tensor, temperature: float) -> Tensor:
    """Log-softmax of ``logits / temperature``, in at least float32.

    Half-precision softmaxes round: a BF16 teacher and an FP32 student holding the same
    distribution would otherwise score a nonzero KL.
    """
    if not (math.isfinite(temperature) and temperature > 0):
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    return F.log_softmax(logits / temperature, dim=-1)


def _p_times(logp: Tensor, x: Tensor) -> Tensor:
    """``sum(p * x)`` over the vocabulary with ``p = exp(logp)``, taking ``0 * x = 0``.

    A ``-inf`` logit (a banned or padded token) has ``p = 0`` and an infinite ``x``, whose
    product is NaN in floating point; its term, and its gradient, is zero here instead.
    """
    p = logp.exp()
    return (p * torch.where(p > 0, x, 0.0)).sum(dim=-1)


def _kl(logp: Tensor, logq: Tensor) -> Tensor:
    """Per-token ``KL(p || q)`` from log-probabilities, with ``0 log 0 = 0``."""
    return _p_times(logp, logp - logq)


def _log_mix(a: Tensor, b: Tensor) -> Tensor:
    """``torch.logaddexp(a, b)``, but ``-inf`` with a zero gradient where both are ``-inf``.

    ``logaddexp``'s backward computes ``exp(a - out)``, which is NaN there even when no
    gradient reaches it; a vocabulary column masked to ``-inf`` for both models hits it.
    """
    dead = (a == float("-inf")) & (b == float("-inf"))
    out = torch.logaddexp(a.masked_fill(dead, 0.0), b.masked_fill(dead, 0.0))
    return out.masked_fill(dead, float("-inf"))


def _masked_mean(per_tok: Tensor, mask: Tensor | None) -> Tensor:
    """Mean of ``per_tok`` over the tokens ``mask`` weights; 0 (still in the graph) if none."""
    if not per_tok.numel():
        raise ValueError("no tokens to score: the logits have no positions")
    if mask is None:
        return per_tok.mean()
    if mask.shape != per_tok.shape:
        raise ValueError(f"mask shape {mask.shape} does not match token shape {per_tok.shape}")
    m = mask.to(per_tok.dtype)  # per_tok is float32 or wider, so the floor does not round to 0
    return (per_tok * m).sum() / m.sum().clamp_min(1e-8)


def forward_kl(
    student_logits: Tensor,
    teacher_logits: Tensor,
    *,
    mask: Tensor | None = None,
    temperature: float = 1.0,
) -> Tensor:
    """KL(teacher || student) averaged over tokens, in nats.

    At ``temperature`` ``T``, logits are divided by ``T`` before the
    softmax; the result is scaled by ``T^2`` (standard distillation
    compensation).
    """
    t_logp = _log_probs(teacher_logits, temperature)
    s_logp = _log_probs(student_logits, temperature)
    per_tok = _kl(t_logp, s_logp)
    return _masked_mean(per_tok, mask) * (temperature**2)


def reverse_kl(
    student_logits: Tensor,
    teacher_logits: Tensor,
    *,
    mask: Tensor | None = None,
    temperature: float = 1.0,
) -> Tensor:
    """KL(student || teacher) averaged over tokens, in nats."""
    t_logp = _log_probs(teacher_logits, temperature)
    s_logp = _log_probs(student_logits, temperature)
    per_tok = _kl(s_logp, t_logp)
    return _masked_mean(per_tok, mask) * (temperature**2)


def skew_kl(
    student_logits: Tensor,
    teacher_logits: Tensor,
    *,
    alpha: float = 0.1,
    direction: SkewDirection = "student_to_mix",
    mask: Tensor | None = None,
    temperature: float = 1.0,
) -> Tensor:
    """Skew KL against a teacher-student mixture (after DistiLLM).

    The skewed target is ``alpha * p_t + (1 - alpha) * p_s``: **``alpha`` is the teacher's
    weight in the mixture.** Two directions are supported:

    ``"student_to_mix"`` (default)
        ``KL(p_s || alpha * p_t + (1 - alpha) * p_s)``. Mode-seeking, and bounded by
        ``log(1 / (1 - alpha))`` per token.
    ``"teacher_to_mix"``
        ``KL(p_t || alpha * p_t + (1 - alpha) * p_s)``. Mass-covering.

    Mind the bound: at the default ``alpha=0.1`` the loss can never exceed about 0.105, so it
    gives a weak training signal. DistiLLM's skew reverse KL puts 0.9 on the teacher, which is
    ``alpha=0.9`` here. The default is kept as it is because ``distill()`` and ``FSDPipeline``
    use it and their recorded results depend on it.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    t_logp = _log_probs(teacher_logits, temperature)
    s_logp = _log_probs(student_logits, temperature)
    # log(alpha p_t + (1 - alpha) p_s) in log space: exact where both probabilities underflow.
    log_mix = _log_mix(t_logp + math.log(alpha), s_logp + math.log1p(-alpha))

    if direction == "student_to_mix":
        per_tok = _kl(s_logp, log_mix)
    elif direction == "teacher_to_mix":
        per_tok = _kl(t_logp, log_mix)
    else:
        raise ValueError(f"unknown direction: {direction!r}")
    return _masked_mean(per_tok, mask) * (temperature**2)


def _sequence_logprob(
    logits: Tensor,
    tokens: Tensor,
    *,
    mask: Tensor | None = None,
) -> Tensor:
    """Sum of log-prob of ``tokens`` under ``logits``, per sequence.

    ``logits`` is ``(B, T, V)`` produced by a forward pass; ``tokens``
    is ``(B, T)``, already shifted so index ``t`` predicts position
    ``t`` in ``tokens``. ``mask`` zeros out padding or prompt tokens.
    """
    if logits.shape[:2] != tokens.shape:
        raise ValueError(f"logits {logits.shape[:2]} vs tokens {tokens.shape} mismatch")
    logp = _log_probs(logits, 1.0)
    gather = logp.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    if mask is not None:
        if mask.shape != gather.shape:
            raise ValueError(f"mask shape mismatch: {mask.shape} vs {gather.shape}")
        gather = gather * mask.to(gather.dtype)
    return gather.sum(dim=-1)


def contrastive_response_loss(
    student_logits_on_teacher: Tensor,
    student_logits_on_student: Tensor,
    teacher_tokens: Tensor,
    student_tokens: Tensor,
    *,
    margin: float = 0.5,
    teacher_mask: Tensor | None = None,
    student_mask: Tensor | None = None,
) -> Tensor:
    """DistiLLM-2-style response contrastive loss.

    Encourages ``log p_student(teacher_tokens) > log p_student(student_tokens) + margin``:

        L = mean( max(0, margin - (logp_teacher - logp_student)) ).

    Both student forward passes must be computed ahead of time (with
    gradients enabled) — this function only combines them.
    """
    if margin < 0.0:
        raise ValueError(f"margin must be >= 0, got {margin}")
    logp_t = _sequence_logprob(student_logits_on_teacher, teacher_tokens, mask=teacher_mask)
    logp_s = _sequence_logprob(student_logits_on_student, student_tokens, mask=student_mask)
    hinge = (margin - (logp_t - logp_s)).clamp_min(0.0)
    return hinge.mean()


def adaptive_skew_kl(
    student_logits: Tensor,
    teacher_logits: Tensor,
    *,
    tau: float = 1.0,
    alpha_min: float = 0.1,
    alpha_max: float = 0.9,
    direction: SkewDirection = "student_to_mix",
    mask: Tensor | None = None,
    temperature: float = 1.0,
    return_alpha: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Skew-KL with per-token alpha derived from the teacher/student entropy gap.

    Per-token alpha::

        alpha_t = clamp(sigmoid(tau * (H(p_t) - H(p_s))), alpha_min, alpha_max)

    alpha moves toward 1 (the target leans to the teacher) when the teacher is much less
    certain than the student, ``H(p_t) >> H(p_s)``, and toward 0 (it leans to the student) when
    the student is much less certain than the teacher, ``H(p_s) >> H(p_t)``; equal entropies
    give 0.5. alpha is computed without gradient: it chooses the target, and the student is
    not trained through it.

    The skewed target is ``alpha * p_t + (1 - alpha) * p_s`` (per token).
    The KL direction follows :func:`skew_kl`.

    Parameters
    ----------
    tau : float
        Sharpness of the entropy-gap → alpha mapping. Default 1.0 nat^-1.
    alpha_min, alpha_max : float
        Hard floor and ceiling on the per-token alpha (prevents collapse).
    return_alpha : bool
        If True, also return the per-token alpha tensor for diagnostics.
    """
    if not 0.0 < alpha_min < alpha_max < 1.0:
        raise ValueError(f"need 0 < alpha_min < alpha_max < 1, got {alpha_min}, {alpha_max}")
    t_logp = _log_probs(teacher_logits, temperature)
    s_logp = _log_probs(student_logits, temperature)

    # Per-token entropies in nats. alpha weights the target and is not trained: with its gradient,
    # the student could lower the loss by raising its own entropy instead of matching the teacher.
    with torch.no_grad():
        H_t = -_p_times(t_logp, t_logp)
        H_s = -_p_times(s_logp, s_logp)
        raw_alpha = torch.sigmoid(tau * (H_t - H_s))
        alpha_t = raw_alpha.clamp(alpha_min, alpha_max).unsqueeze(-1)  # (..., 1)

    log_mix = _log_mix(t_logp + alpha_t.log(), s_logp + (-alpha_t).log1p())

    if direction == "student_to_mix":
        per_tok = _kl(s_logp, log_mix)
    elif direction == "teacher_to_mix":
        per_tok = _kl(t_logp, log_mix)
    else:
        raise ValueError(f"unknown direction: {direction!r}")
    out = _masked_mean(per_tok, mask) * (temperature**2)
    if return_alpha:
        return out, alpha_t.squeeze(-1)
    return out


class PlateauDetector:
    """Detect when an EMA-smoothed loss has stopped decreasing.

    Used to trigger schedule transitions (on-policy ramp, sequence-level loss
    activation, QAT). The motivation: fixed step-count phase boundaries are
    fragile to changes in batch size, learning rate, or model size; plateau
    detection adapts.

    Algorithm:
        ema_t = decay * ema_{t-1} + (1 - decay) * loss_t
        slope_t = (ema_{t} - ema_{t - window}) / window

        Trigger plateau if |slope_t| < tolerance for ``patience`` consecutive
        observations after a minimum step count.

    Parameters
    ----------
    decay : float
        EMA decay (default 0.99).
    window : int
        Number of EMA samples to compute the slope over.
    tolerance : float
        Slope threshold below which we consider it a plateau.
    patience : int
        Consecutive plateau observations needed before ``triggered()`` returns True.
    min_step : int
        Minimum step count before plateau detection can fire (warm-up).
    """

    def __init__(
        self,
        *,
        decay: float = 0.99,
        window: int = 50,
        tolerance: float = 1e-4,
        patience: int = 10,
        min_step: int = 100,
    ):
        self.decay = decay
        self.window = window
        self.tolerance = tolerance
        self.patience = patience
        self.min_step = min_step

        self._ema: float | None = None
        self._history: list[float] = []
        self._step = 0
        self._consecutive = 0
        self._triggered = False

    def update(self, loss: float) -> bool:
        """Record a loss observation; return True iff plateau is triggered now.

        True is returned only on the transition from not-triggered to triggered.
        """
        self._step += 1
        if self._ema is None:
            self._ema = float(loss)
        else:
            self._ema = self.decay * self._ema + (1.0 - self.decay) * float(loss)
        self._history.append(self._ema)

        if self._step < self.min_step or len(self._history) < self.window + 1:
            return False
        slope = (self._history[-1] - self._history[-1 - self.window]) / self.window
        if abs(slope) < self.tolerance:
            self._consecutive += 1
        else:
            self._consecutive = 0

        new_trigger = self._consecutive >= self.patience and not self._triggered
        if new_trigger:
            self._triggered = True
        return new_trigger

    def triggered(self) -> bool:
        return self._triggered

    def state(self) -> dict:
        """Diagnostic snapshot of the detector state."""
        slope = None
        if len(self._history) >= self.window + 1:
            slope = (self._history[-1] - self._history[-1 - self.window]) / self.window
        return {
            "step": self._step,
            "ema": self._ema,
            "slope": slope,
            "consecutive": self._consecutive,
            "triggered": self._triggered,
        }


def distillm_skl(student_logits: Tensor, teacher_logits: Tensor, **kwargs) -> Tensor:
    """DistiLLM's skew KL, ``KL(p_t || 0.1 p_t + 0.9 p_s)`` (Ko et al., 2024, alpha = 0.1)."""
    return skew_kl(student_logits, teacher_logits, alpha=0.1, direction="teacher_to_mix", **kwargs)


def distillm_srkl(student_logits: Tensor, teacher_logits: Tensor, **kwargs) -> Tensor:
    """DistiLLM's skew reverse KL, ``KL(p_s || 0.9 p_t + 0.1 p_s)`` (alpha = 0.1 on the student)."""
    return skew_kl(student_logits, teacher_logits, alpha=0.9, direction="student_to_mix", **kwargs)


KD_LOSSES = {
    "forward_kl": forward_kl,
    "reverse_kl": reverse_kl,
    "skew_kl": skew_kl,
    "distillm_skl": distillm_skl,
    "distillm_srkl": distillm_srkl,
}


def kd_loss(name: KDLoss) -> Callable[..., Tensor]:
    """The KD loss called ``name``.

    ``"skew_kl"`` is :func:`skew_kl` at its defaults, ``KL(p_s || 0.1 p_t + 0.9 p_s)``,
    bounded by 0.105 nats per token and kept for the results recorded with it; for
    DistiLLM's divergences use ``"distillm_skl"`` or ``"distillm_srkl"``.
    """
    check_choice("KD loss", name, KDLoss)
    return KD_LOSSES[name]


__all__ = [
    "KDLoss",
    "KD_LOSSES",
    "kd_loss",
    "forward_kl",
    "reverse_kl",
    "skew_kl",
    "distillm_skl",
    "distillm_srkl",
    "adaptive_skew_kl",
    "contrastive_response_loss",
    "PlateauDetector",
]

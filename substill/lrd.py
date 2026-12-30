"""Learned Restriction Distillation (LRD) -- the verified public entry point.

LRD is the one construction in this repo that survived an independent re-measurement
of the earlier FSD/CPSD results (``docs/init_findings.md``, ``docs/learned_restriction.md``).
It rests on the single principle that survived every ablation and both architectures
tested:

    **Restrict the teacher's operator; never refit it.** A change of basis
    ``W_s = V^T W_T V`` is the teacher's own weight seen through a subspace, so the
    teacher's layers still compose the way they did -- and that transfers through
    distillation. Refitting each layer to a regression target *replaces* the operator
    and does not transfer.

The compressed student is *initialized* as an exact restriction of the teacher, and the
residual-stream projection ``V`` is trained **on the Stiefel manifold, against the KD
loss, through the whole network** -- jointly with a zero-initialized Euclidean residual
``D`` that starts training at exactly the absorbed-init student a plain baseline begins
from. It folds to a plain model of the teacher's own class (a Mistral teacher gives a
``MistralForCausalLM``) with zero inference overhead.

Be precise about what the restriction *is* here, because the tempting stronger claim is
false. With ``free_core=False`` the student cannot leave the restriction class: every
reachable point is ``V^T W_T V`` for some ``V``. With ``free_core=True`` -- the default, and
the arm that wins -- ``D`` is unconstrained and can reach any student the baseline can, so
the restriction is **not an invariant of training**. It is the *initialization* (``D = 0``)
and the *coordinate system* (``V`` moves every layer coherently along the one direction that
keeps the student a restriction; ``D`` moves each weight alone). Whether the trained student
stays near the class is an empirical question, and
:meth:`~substill.compression.restricted.RestrictedLlama.restriction_gap` answers it with a
number instead of an assertion. Earlier drafts of this docstring claimed the student "stays
inside the class of restrictions at every step"; it does not, and the claim is withdrawn.

Because the student *is* the teacher restricted to ``V``, its residual stream has a
non-arbitrary target no ordinary KD has -- the teacher's own stream seen through ``V``.
An annealed, scale-invariant **restriction-consistency** term (``aux_w``) asks the two to
point the same way at every layer, handing ``V`` dense per-layer gradient early and then
handing off to pure KD. Combined with a small ``V``-LR floor (``v_floor``), it both lowers
PPL and sharply stabilizes the run.

Measured on ``JackFram/llama-160m`` (WikiText-2, 3.07x), LRD beats the same student with a
frozen basis by 5.0% PPL (71.25 against 75.00, n=6) at the earlier default learning rate, and
by 2.7% with both learning rates tuned. See ``docs/learned_restriction.md`` for the full study
and ``docs/capacity_audit.md`` for the current numbers.

Recommended one-call entry point::

    import substill

    result = substill.learned_restriction_distill(
        teacher, train_loader,
        config=substill.LRDConfig.for_ratio(teacher, width_ratio=0.5, steps=2000),
    )
    student = result.student           # the teacher's class, narrower; zero-overhead

Or drive the phases yourself for inspection / checkpointing::

    lrd = substill.LearnedRestriction(teacher, config)
    lrd.prepare(calib_loader)          # gamma-fold teacher, profile the stream, build V0
    lrd.fit(train_loader)              # descend the KD loss in (V, D) coordinates
    student = lrd.fold()               # collapse to a plain student

Scope: Llama-family decoders (Llama, Mistral, SmolLM3, and others) whose every layer holds
exactly ``self_attn.{q,k,v,o}_proj`` and ``mlp.{gate,up,down}_proj`` without bias, behind a
pre-attention and a pre-MLP bias-free RMSNorm, with ``head_dim * num_attention_heads ==
hidden_size`` and logits that are not rescaled (Granite's ``logits_scaling``). The restriction
map is architecture-specific; :func:`learned_restriction_distill`, :class:`LearnedRestriction`
and :meth:`LRDConfig.for_ratio` validate the teacher and raise ``NotImplementedError`` on
anything else.
"""

from __future__ import annotations

import itertools
import logging
import math
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
import torch.nn as nn
from torch import Tensor

from .compression.llama_absorb import (
    check_head_geometry,
    gamma_fold_llama,
    llama_logit_metric,
    llama_norm_input_second_moments,
    llama_residual_second_moment,
)
from .compression.restricted import RestrictedLlama, StiefelAdamV, ffn_energy_indices
from .compression.seq_absorb import residual_basis
from .losses.generative_kd import KDLoss, kd_loss
from .util.batches import attention_mask_of
from .util.hf import head_dim_of
from .util.validation import check_choice
from .util.zero_rows import freeze_rows, zero_rows

__all__ = [
    "LRDConfig",
    "LRDResult",
    "LearnedRestriction",
    "RestrictedGeometry",
    "learned_restriction_distill",
    "plan_restricted_geometry",
]

logger = logging.getLogger(__name__)

AuxStream = Literal["residual", "prelogit"]
Basis = Literal["pca", "identity", "gn"]
BasisPool = Literal["balanced", "pooled"]


# ---------------------------------------------------------------------------
# Teacher validation + geometry planning
# ---------------------------------------------------------------------------
def _is_llama_family(teacher: nn.Module) -> bool:
    """Structural check: does every layer of ``teacher`` expose the Llama restriction surface?"""
    try:
        layers = list(teacher.model.layers)
    except (AttributeError, TypeError):
        return False
    if not layers:
        return False
    for layer in layers:
        attn, mlp = getattr(layer, "self_attn", None), getattr(layer, "mlp", None)
        needed = [getattr(attn, n, None) for n in ("q_proj", "k_proj", "v_proj", "o_proj")] + [
            getattr(mlp, n, None) for n in ("gate_proj", "up_proj", "down_proj")
        ]
        if any(m is None for m in needed):
            return False
        # The restriction absorbs no bias; reject biased attention (e.g. Qwen2) or MLPs, in
        # any layer: one biased layer deep in the stack would otherwise be silently dropped.
        if any(getattr(m, "bias", None) is not None for m in needed):
            return False
    return True


#: The parameters of one decoder layer that the restriction map carries. A layer with any other
#: (a per-head q/k norm, a norm inside the attention or MLP, a norm bias) or without one of
#: these computes something the restricted student would not.
_LAYER_PARAMS = frozenset(
    [f"self_attn.{n}_proj.weight" for n in "qkvo"]
    + [f"mlp.{n}_proj.weight" for n in ("gate", "up", "down")]
    + ["input_layernorm.weight", "post_attention_layernorm.weight"]
)


def _require_llama_family(teacher: nn.Module) -> None:
    name = type(teacher).__name__
    if not _is_llama_family(teacher):
        raise NotImplementedError(
            f"learned_restriction_distill supports bias-free RMSNorm decoders of the "
            f"Llama family (Llama, Mistral, ...); {name} does not "
            f"expose the required q/k/v/o + gate/up/down projections without bias. "
            f"The restriction map (substill/compression/restricted.py) is architecture-specific."
        )
    layers = list(teacher.model.layers)
    if "Gemma" in type(getattr(layers[0], "input_layernorm", None)).__name__:
        raise NotImplementedError(
            f"{name} uses Gemma's (1 + weight) RMSNorm and scaled embeddings, "
            f"which the restriction map does not model; this teacher is not supported."
        )
    attn = layers[0].self_attn
    if getattr(attn, "q_norm", None) is not None or getattr(attn, "k_norm", None) is not None:
        raise NotImplementedError(
            f"{name} normalizes queries and keys per head (q_norm/k_norm), "
            f"which the restriction map does not carry; this teacher is not supported."
        )
    for i, layer in enumerate(layers):
        have = {n for n, _ in layer.named_parameters()}
        extra, missing = sorted(have - _LAYER_PARAMS), sorted(_LAYER_PARAMS - have)
        if extra or missing:
            found = [f"has {extra}, which it does not carry"] if extra else []
            found += [f"lacks {missing}"] if missing else []
            raise NotImplementedError(
                f"{name}'s decoder layer {i} {' and '.join(found)}. The restriction map supports "
                f"layers made of q/k/v/o and gate/up/down projections behind a pre-attention and "
                f"a pre-MLP RMSNorm; this teacher is not supported."
            )
    norms = [teacher.model.norm] + [
        n for layer in layers for n in (layer.input_layernorm, layer.post_attention_layernorm)
    ]
    for norm in norms:
        if "RMSNorm" not in type(norm).__name__ or getattr(norm, "bias", None) is not None:
            raise NotImplementedError(
                f"{name} normalizes with {type(norm).__name__}; the gamma fold and the "
                f"restriction map assume a bias-free RMSNorm (no centering, gain w * x / rms(x)). "
                f"This teacher is not supported."
            )
    c = teacher.config
    if float(getattr(c, "logits_scaling", 1.0)) != 1.0:
        raise NotImplementedError(
            f"{name} divides its logits by logits_scaling={c.logits_scaling}, which the "
            f"restricted module's head does not; KD would train logits that the folded student "
            f"then rescales. This teacher is not supported."
        )
    heads, hidden = int(c.num_attention_heads), int(c.hidden_size)
    if head_dim_of(c) * heads != hidden:
        raise NotImplementedError(
            f"{name} sets head_dim={head_dim_of(c)} with {heads} heads, so "
            f"its attention width ({head_dim_of(c) * heads}) differs from hidden_size "
            f"({hidden}). plan_restricted_geometry sizes the student's residual width as "
            f"n_head * head_dim and needs the two to match; this Llama-family variant is not "
            f"supported."
        )


@dataclass
class RestrictedGeometry:
    """The four numbers that size a restricted student."""

    hidden: int  # residual width k (must be a multiple of the teacher head_dim)
    intermediate: int  # FFN inner width
    n_head: int  # attention heads kept (whole)
    n_kv: int  # key/value heads kept (whole); divides n_head

    def as_dict(self) -> dict:
        return {
            "hidden": self.hidden,
            "intermediate": self.intermediate,
            "n_head": self.n_head,
            "n_kv": self.n_kv,
        }


def plan_restricted_geometry(teacher: nn.Module, width_ratio: float) -> RestrictedGeometry:
    """Choose a restricted student geometry at ``width_ratio`` of the teacher.

    Heads are kept whole (``docs/init_findings.md`` §9 found no head-selection rule beats
    an arbitrary whole-head subset, and shattering heads costs ~7 sigma of PPL), so the
    residual width lands on a multiple of the teacher's head dimension.

    **The grouped-query group size is an invariant, not a free parameter.** Under GQA a
    query head does not stand alone: query head ``i`` was trained to attend against key/value
    head ``i // G``, for the teacher's group size ``G = n_head / n_kv``. The restriction hands
    the student teacher q head ``i`` and teacher kv head ``j`` *verbatim*, and the student
    then re-derives the pairing from **its own** ``G' = n_head' / n_kv'``. So unless
    ``G' == G``, student q head ``i`` attends against a kv head whose keys its query weights
    have never seen -- the student is not the teacher seen through a subspace, it is a
    different operator, and the entire premise of the method is void. Nothing raises, the KD
    loss still descends, and the damage shows up only as unexplained lost quality.

    Choosing ``n_kv`` and *deriving* ``n_head = G * n_kv`` makes ``G' == G`` by construction.
    The cost is that the head count moves in steps of ``G``, so the achievable widths are
    coarser on a GQA teacher than on an MHA one -- an honest constraint of keeping whole
    groups, not a tuning choice. On an MHA teacher ``G == 1`` and this is exactly the old
    behaviour, so every published MHA number is unaffected. At the other end, a multi-query
    teacher (one kv head) keeps its full residual width at any ratio; a ``UserWarning`` says
    so whenever a ratio below 1 keeps every kv head.
    """
    if not 0.0 < width_ratio <= 1.0:
        raise ValueError(f"width_ratio must be in (0, 1], got {width_ratio}")
    _require_llama_family(teacher)
    c = teacher.config
    heads = int(c.num_attention_heads)
    kv_heads = int(getattr(c, "num_key_value_heads", heads))
    head_dim = head_dim_of(c)
    if heads % kv_heads != 0:
        raise ValueError(
            f"teacher has {heads} query heads over {kv_heads} kv heads, which do not divide; "
            f"the grouped-query structure is not a partition and cannot be restricted."
        )
    group = heads // kv_heads

    # Pick the kv-head count, then derive the query heads as whole groups of it.
    n_kv = min(kv_heads, max(1, round(width_ratio * kv_heads)))
    n_head = group * n_kv
    hidden = n_head * head_dim
    if n_kv == kv_heads and width_ratio < 1.0:
        warnings.warn(
            f"the teacher has {kv_heads} key/value head(s) and whole groups are kept, so "
            f"width_ratio={width_ratio} keeps all of them: the residual stream stays "
            f"{hidden} wide and only the FFN narrows",
            UserWarning,
            stacklevel=2,
        )
    interm = max(1, round(width_ratio * int(c.intermediate_size)))
    return RestrictedGeometry(hidden=hidden, intermediate=interm, n_head=n_head, n_kv=n_kv)


# ---------------------------------------------------------------------------
# Config + result
# ---------------------------------------------------------------------------


#: Default normalized step for ``V`` (``v_trust_region``): the RMS angle, in radians, of each
#: update of ``V``, an upper bound on how far ``span(V)`` turns per update.
#:
#: Unlike the ambient rule it replaces, this is dimensionless -- it is an angle, and the same
#: number means the same motion on a 768-wide teacher and a 2048-wide one. That does **not** make
#: it tuning-free: the *optimal* rotation budget is still a hyperparameter, like any learning
#: rate. What the normalized step buys is that a single value now exists that works across
#: scales, and that its failure mode is diagnosable (``LRDResult.max_principal_angle`` runs away
#: toward pi/2).
#:
#: ``0.002`` is the best value measured at **both** 160M and 1.3B (``docs/learned_restriction.md``
#: §11f). An earlier default of ``0.005`` was picked from a 160M sweep where 0.002 and 0.005 tied;
#: the tie broke badly at 1.3B, where 0.005 rotates ``V`` 1.55 rad -- almost orthogonal to its
#: init -- and costs ~40 PPL. Sweeping two scales, not one, is what caught it.
#:
#: That value is per update of ``V`` at ``v_every=1``. With ``v_every`` steps per update the
#: default scales by ``sqrt(v_every)`` (0.004 at the default ``v_every=4``), so ``V`` turns half
#: as far in total. The scaled default was measured at 160M, 360M, 1.1B and 1.3B (see
#: `LRDConfig.v_every`).
_V_TRUST_DEFAULT = 0.002


@dataclass
class LRDConfig:
    """Configuration for :class:`LearnedRestriction` / :func:`learned_restriction_distill`.

    The student geometry (``hidden``/``intermediate``/``n_head``/``n_kv``) is required;
    build it from a compression ratio with :meth:`for_ratio`. Out-of-range values and
    unknown option names raise ``ValueError`` when the config is created.
    """

    # --- student geometry (required) ---
    hidden: int
    intermediate: int
    n_head: int
    n_kv: int
    # --- optimization ---
    steps: int = 2000
    lr: float = 3e-4  # AdamW lr for the Euclidean residual D (the free core)
    """Peak AdamW learning rate for the free residual ``D`` and the other Euclidean weights.

    3e-4, not the earlier 1e-3. In the benchmark protocol (llama-160m at 3.07x, 4 x 128 tokens
    per step, 2,000 steps, three seeds) 3e-4 gave 70.08 test perplexity against 78.07 at 1e-3
    and 75.04 at 1e-4, and LRD beat its frozen-basis control at every rate. At 2 x 128 tokens
    per step, 2e-4 beat 5e-4 and 1e-3 as well. See ``docs/capacity_audit.md``.
    """
    v_lr: float = 0.0
    """Step for ``V``; ``0.0`` selects the default (:meth:`resolved_v_lr`).

    With ``v_trust_region`` (the default) it is in radians per update of ``V`` (one update every
    ``v_every`` steps): the RMS angle of the step, an upper bound on how far ``span(V)`` turns.
    Only the step's horizontal part turns the span; with a free core that is about 0.93 of it
    at ``k/d = 1/4`` and less at larger ``k/d``. It is still a hyperparameter.
    """
    v_trust_region: bool = True
    """Give every update of ``V`` the same length instead of taking a raw Adam step.

    Despite the name this is a normalized step, not a trust region: every update of ``V`` has
    tangent length ``v_lr * sqrt(k)``, whatever the gradient, so ``v_lr`` **is the RMS angle,
    in radians, of each update** -- a dimensionless quantity that means the same motion on a
    768-wide teacher and a 2048-wide one, and an upper bound on the subspace rotation (see
    ``v_lr``). With it off, ``v_lr`` is a raw Adam step in the ambient ``(d, k)`` space
    whose effect on the subspace scales with ``sqrt(d k)``, which is why the ambient rule needed
    the hand-fitted constant ``min(1e-3, 0.77 / d)``.

    **Be precise about what this does and does not buy.** It does *not* make the step
    tuning-free: the best rotation budget is still a hyperparameter, and it is not identical at
    every scale (0.005 is fine at 160M and over-rotates badly at 1.3B). What it buys is that

    * the knob is a **physical quantity** -- radians -- so a value transfers between teachers
      instead of needing a fitted ``1/d`` rule, and a single default (0.002 per update at
      ``v_every=1``) works at both
      scales measured;
    * its failure mode is **diagnosable**: over-rotation drives
      :attr:`LRDResult.max_principal_angle` toward ``pi/2``, where ``V`` is nearly orthogonal to
      its own initialization. That is a number you can look at. An ambient step size is not.

    See :class:`~substill.compression.restricted.StiefelAdamV`.
    """
    v_every: int = 4
    """Update ``V`` once every this many steps instead of on every step.

    In between, the student weights ``V^T W_T V`` are cached, so most steps skip rebuilding
    them. No batch is wasted: every step's gradient reaches ``V`` exactly,
    averaged over the interval (see `RestrictedLlama.cache_restriction`). ``V`` takes
    ``steps / v_every`` steps of ``v_lr`` each.

    The default is 4, with the default ``v_lr`` scaled to ``0.002 * sqrt(v_every)`` (0.004).
    Against ``v_every=1`` on four teachers at width ratio 0.5 (llama-160m, SmolLM2-360M,
    TinyLlama-1.1B, Sheared-LLaMA-1.3B; 4 x 128 tokens, 2,000 steps, three seeds each), each run
    takes 14-23% less time; at equal steps perplexity is within 1% either way (-0.5%, -0.2%,
    -0.9%, +0.9%); at equal GPU time it is better on every teacher, by 3.4-7.0% on the three
    larger ones, and only ``v_every=4`` beats prune-then-distill at equal time on llama-160m.
    Set ``v_every=1`` to reproduce results published before 0.5.0. See ``docs/benchmarks.md``.
    """
    kd: KDLoss = "forward_kl"
    warmup_frac: float = 0.1
    grad_clip: float = 1.0
    v_floor: float = 0.1  # cosine floor for V's LR: keep V travelling to the end
    # --- restriction-consistency auxiliary loss (the 2026-07-11 improvement) ---
    aux_w: float = 1.0  # weight of the annealed cosine consistency term (0 disables)
    aux_until_frac: float = 1.0  # stop paying the aux forward past this fraction of training
    aux_stream: AuxStream = "residual"
    """Which student state the aux term matches at the **final** layer.

    ``"residual"`` -- the raw post-layer residual, uniform with every other layer, and what the
    aux term's description says it matches. ``"prelogit"`` -- the state after the student's
    final norm, i.e. what ``lm_head`` actually reads; it carries the student's learned
    per-channel norm gain, and so also supervises that norm.

    The pre-audit code did ``"prelogit"`` *by accident* (it read HuggingFace's
    ``output_hidden_states``, whose last entry is post-norm), so its code and its description
    disagreed and nobody had chosen. Measured at n=3 (``docs/learned_restriction.md`` §9f) the
    two are **statistically tied** -- 74.22 +/- 0.48 for ``residual`` against 74.59 +/- 1.07 for
    ``prelogit``. So the default is ``residual``: it costs nothing measurable, and it is the
    option that means what the method says it means.

    (A single-seed comparison said ``residual`` was 1.3 PPL *worse*. It was noise. The seed
    spread here is +/-0.5 to +/-1.1 PPL, so n=1 cannot resolve a difference this size, and the
    audit nearly shipped a default chosen from one run. See §9f.)
    """
    # --- restriction ---
    basis: Basis = "pca"  # V0 initializer; "gn" uses the logit metric
    basis_pool: BasisPool = "balanced"
    """How the per-layer residual second moments are pooled *before* the basis is taken from them.

    ``"pooled"`` -- the historical behaviour: sum the raw second moment of every residual state.
    A transformer's residual norm grows steeply with depth, so that sum is dominated by the last
    few layers and the basis it induces barely sees the early ones (on llama-160m it keeps 97.8%
    of the pooled energy but only ~51% of the embedding's).

    ``"balanced"`` -- normalize each layer by its own trace before averaging,
    ``S = mean_l S_l / tr(S_l)``, so every layer gets an equal vote.

    This is the single highest-leverage line in the library. It improves the absorbed init 4.6x
    and buys the **frozen-basis baseline 4.5 PPL** of final quality -- most of what LRD's whole
    Stiefel machinery was reported to be worth. It helps LRD too (74.59 -> 71.68), so the two
    compose; but it means the published margin was measured against a baseline that was weak for
    a reason nobody had checked. See ``docs/learned_restriction.md`` §11.
    """
    free_core: bool = True  # train V *and* D jointly (the verified winning arm)
    per_norm_gain: bool = True
    """Give each of the ``2L+1`` RMSNorms the gain its *own* input distribution loses.

    A single pooled gain is measurably wrong -- 39% too large at layer 0's norms on
    llama-160m at 3.07x, because the pooled second moment is dominated by the high-norm deep
    layers and describes the raw embedding not at all. Keeps a ``(2L+1, d, d)`` buffer through
    training (59 MB on llama-160m, 1.7 GB on a 2560-wide 32-layer teacher); set ``False`` to
    fall back to the pooled gain when that does not fit. With ``basis_pool="balanced"`` the same
    moments are still measured once during :meth:`LearnedRestriction.prepare`, to choose the
    basis, and freed afterwards.
    """
    # --- data / bookkeeping ---
    calib_batches: int = 16
    shuffle: bool = True  # draw training batches in seeded random order (see _cycle_batches)
    seed: int = 0
    device: str | torch.device | None = None  # None: where the teacher is
    log_every: int = 0  # >0 logs the KD loss every N steps (INFO, "substill" logger)

    def __post_init__(self) -> None:
        check_choice("kd", self.kd, KDLoss)
        check_choice("aux_stream", self.aux_stream, AuxStream)
        check_choice("basis", self.basis, Basis)
        check_choice("basis_pool", self.basis_pool, BasisPool)
        for name in ("hidden", "intermediate", "n_head", "n_kv", "calib_batches", "v_every"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        for name in ("steps", "lr", "v_lr", "grad_clip", "aux_w", "log_every"):
            if not getattr(self, name) >= 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
        for name in ("warmup_frac", "v_floor", "aux_until_frac"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {getattr(self, name)}")

    @classmethod
    def for_ratio(cls, teacher: nn.Module, width_ratio: float, **kwargs: Any) -> LRDConfig:
        """Build a config sized at ``width_ratio`` of ``teacher``.

        See :func:`plan_restricted_geometry` for how the student geometry is chosen.

        Args:
            teacher: The Llama-family model to compress.
            width_ratio: Student width over teacher width, in ``(0, 1]``.
            **kwargs: Any other :class:`LRDConfig` field, such as ``steps``.

        Raises:
            NotImplementedError: If the teacher's architecture isn't supported.
            ValueError: If ``width_ratio`` or another field is out of range.
        """
        return cls(**plan_restricted_geometry(teacher, width_ratio).as_dict(), **kwargs)

    def resolved_v_lr(self, teacher: nn.Module) -> float:
        """The Stiefel step, applying the default when ``v_lr <= 0``.

        With the normalized step (``v_trust_region``, the default) this is an angle in radians
        per update of ``V``, ``0.002 * sqrt(v_every)``, and does **not** depend on the teacher:
        the quantity it bounds -- how far ``V`` rotates -- is already scale-free, so there is
        nothing left for a ``1/d`` rule to correct.

        Without it we fall back to the historical ambient rule
        ``min(1e-3, 0.77 / d)``. That constant was fitted to three teachers (160M, 1.3B,
        2.7B) and is kept only so the published ambient numbers stay reproducible. It is not
        a law, it does not follow from anything, and it should not be trusted outside the
        range it was fitted in -- which is precisely the reason the normalized step exists.
        """
        if self.v_lr > 0:
            return self.v_lr
        if self.v_trust_region:
            return _V_TRUST_DEFAULT * math.sqrt(self.v_every)
        return min(1e-3, 0.77 / int(teacher.config.hidden_size))


@dataclass
class LRDResult:
    """Return value from :func:`learned_restriction_distill`."""

    student: nn.Module  # folded, the teacher's own class (zero overhead)
    history: list[dict] = field(default_factory=list)
    max_principal_angle: float | None = None  # how far V rotated from its init, radians
    final_kd: float | None = None
    config: LRDConfig | None = None
    restriction_gap: float | None = None
    """``||D||_F / ||V^T W_T V||_F`` over the block weights and norm gains at the end of
    training: how far outside the restriction class those ended up. The embedding and head
    residuals ``D_emb`` and ``D_lm`` are not counted. ``0.0`` with ``free_core=False`` (where
    the student cannot leave); with ``free_core=True`` it is a *measurement*, not a guarantee --
    see :meth:`~substill.compression.restricted.RestrictedLlama.restriction_gap`."""


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def _as_batch(batch) -> tuple[Tensor, Tensor | None]:
    """``(input_ids, attention_mask or None)`` from a tensor, dict or tuple batch."""
    if isinstance(batch, Tensor):
        return batch, None
    # A tuple's second item is its mask only when shaped like the ids, as everywhere else.
    ids = batch["input_ids"] if isinstance(batch, Mapping) else batch[0]
    return ids, attention_mask_of(batch)


def _cosine_warmup(opt, steps: int, warm_frac: float, floor: float = 0.0):
    """Linear warmup then cosine decay to ``floor`` (a fraction of peak).

    ``floor > 0`` keeps a parameter *travelling* through the whole budget rather than
    freezing in the second half. For ``V`` that matters: the win is where ``V`` travels,
    not where it starts, so a small floor lets it keep finding a better basin late.
    """
    warm = max(1, int(warm_frac * steps))

    def lr_at(s: int) -> float:
        if s < warm:
            return (s + 1) / warm
        cos = 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
        return floor + (1 - floor) * cos

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_at)


def _restriction_consistency(
    V: Tensor, hs_s: Tensor, t_hidden, mask: Tensor | None = None
) -> Tensor:
    """Scale-invariant per-layer agreement between the student stream and ``V^T h_T``.

    The student *is* the teacher restricted to ``V``, so its residual stream should point
    the way the teacher's stream does *seen through* ``V``. ``hs_s`` is the student's
    ``(L, B, T, k)`` **raw** post-layer stack (`RestrictedLlama.hidden_and_logits`);
    ``t_hidden`` is the folded teacher's ``output_hidden_states`` tuple. Cosine (not L2) so the
    RMS gain the student's norms carry is irrelevant -- only the *direction*, the teacher's
    computation seen through the subspace, is matched. Differentiable in ``V`` on both sides.

    Both sides must be the *same kind of state* at every layer, which takes a little care:
    HuggingFace's ``hidden_states[-1]`` is the state after ``model.norm``, not the last layer's
    output. On the **teacher** that is harmless -- after the gamma fold its final norm weight is
    a scalar, and cosine ignores positive scaling, so the direction of ``V^T h_T`` survives. On
    the **student** it is not, because the student's final norm weight is ``g*1 + D`` and ``D``
    makes it per-channel; so `hidden_and_logits` hooks the raw layer outputs instead. See its
    docstring.
    """
    t_proj = torch.stack([h.float() @ V for h in t_hidden[1:]], dim=0)  # (L, B, T, k)
    cos = torch.nn.functional.cosine_similarity(hs_s, t_proj, dim=-1)  # (L, B, T)
    if mask is None:
        return 1.0 - cos.mean()
    w = mask.to(cos.dtype).expand_as(cos)  # padding counts 0
    return 1.0 - (cos * w).sum() / w.sum().clamp_min(1.0)


class LearnedRestriction:
    """Distil a Llama-family teacher by training its residual-stream restriction.

    Three phases, each a public method so callers can inspect or checkpoint between them:

    * :meth:`prepare` -- gamma-fold the teacher (function-preserving), measure the residual
      second moment, select the FFN neurons and the ``V0`` basis, and build the trainable
      :class:`~substill.compression.restricted.RestrictedLlama`.
    * :meth:`fit` -- descend the KD loss on the teacher's own logits, moving ``V`` on the
      Stiefel manifold (and, with ``free_core``, ``D`` in the Euclidean directions), plus
      the annealed restriction-consistency term (``aux_w``) that gives ``V`` dense
      per-layer gradient early on.
    * :meth:`fold` -- collapse ``(V, D)`` into a plain model of the teacher's class.
    """

    def __init__(self, teacher: nn.Module, config: LRDConfig):
        _require_llama_family(teacher)
        # A hand-written config can name an (n_head, n_kv) pair that silently re-pairs the
        # teacher's query and kv heads; fail here rather than train a broken restriction.
        check_head_geometry(teacher, config.n_head, config.n_kv)
        tc = teacher.config
        for name, want, have in (
            ("hidden", config.hidden, int(tc.hidden_size)),
            ("intermediate", config.intermediate, int(tc.intermediate_size)),
        ):
            if want > have:
                raise ValueError(
                    f"config.{name}={want} is wider than the teacher's {have}; a restricted "
                    f"student can only keep a subset of the teacher's width"
                )
        self.teacher_src = teacher
        self.config = config
        self.device = torch.device(
            config.device
            or (
                next(teacher.parameters()).device
                if any(True for _ in teacher.parameters())
                else "cpu"
            )
        )
        self.folded: nn.Module | None = None  # gamma-folded, frozen teacher
        self.restricted: RestrictedLlama | None = None
        self._V0: Tensor | None = None
        self.history: list[dict] = []  # one record per training step, filled by fit()

    # -- phase 1 ------------------------------------------------------------
    def prepare(self, calib_loader: Iterable) -> LearnedRestriction:
        """Fold the teacher, profile its residual stream, and build the restricted student."""
        c = self.config
        torch.manual_seed(c.seed)
        dev = self.device

        calib = []
        for b in _take(calib_loader, c.calib_batches):
            ids, mask = _as_batch(b)
            calib.append(
                {"input_ids": ids.to(dev)}
                if mask is None
                else {"input_ids": ids.to(dev), "attention_mask": mask.to(dev)}
            )
        if not calib:
            raise ValueError("calib_loader yielded no batches")
        real = sum(
            b["input_ids"].numel() if "attention_mask" not in b else int(b["attention_mask"].sum())
            for b in calib
        )
        if real == 0:
            raise ValueError(
                "calib_loader holds no real tokens (every attention_mask is all zeros); the "
                "residual statistics, basis and FFN selection would be computed from nothing"
            )

        folded = gamma_fold_llama(self.teacher_src).eval().to(dev)
        folded.requires_grad_(False)
        self.folded = folded

        # One calibration pass per statistic in use. The (2L+1, d, d) moments at each norm's
        # input give the per-norm gains and the balanced basis; `S`, the pooled moment, is the
        # fallback single RMS gain and the metric the historical `basis_pool="pooled"` path
        # takes its basis from.
        norm_S = (
            llama_norm_input_second_moments(folded, calib, device=str(dev))
            if c.per_norm_gain or c.basis_pool == "balanced"
            else None
        )
        S = (
            llama_residual_second_moment(folded, calib, device=str(dev))
            if not c.per_norm_gain or c.basis_pool == "pooled"
            else None
        )
        if c.basis_pool == "balanced":
            # Every layer gets an equal vote: `llama_balanced_second_moment`, from the moments
            # in hand. Summing raw second moments lets the high-norm deep layers drown out the
            # rest (§11).
            tr = norm_S.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-12)
            basis_S = (norm_S / tr.view(-1, 1, 1)).mean(0)
        else:
            basis_S = S
        if c.basis == "gn":
            M = llama_logit_metric(folded).to(dev)
            V0 = residual_basis(basis_S, c.hidden, method="gn", M=M)
        else:
            V0 = residual_basis(basis_S, c.hidden, method=c.basis)
        V0 = V0.to(dev)
        self._V0 = V0.detach().clone()

        # Score neurons by what they write into the *retained* subspace: a neuron writing
        # hard into a direction V0 discards costs the student nothing.
        idx = ffn_energy_indices(folded, calib, c.intermediate, device=str(dev), V=V0)
        if not c.per_norm_gain:
            norm_S = None  # it served the basis only
        self.restricted = RestrictedLlama(
            folded, S, V0, idx, c.n_head, c.n_kv, free=c.free_core, norm_S=norm_S
        ).to(dev)
        # A zero teacher embedding row restricts to a zero student row; keep its residual at
        # zero too, or its gradient overflows the step (`substill.util.zero_rows`).
        rows = zero_rows(folded.model.embed_tokens.weight)
        if c.free_core and len(rows):
            warnings.warn(
                f"{len(rows)} teacher embedding row(s) are exactly zero (first: token "
                f"{int(rows[0])}); their student rows are kept at zero",
                RuntimeWarning,
                stacklevel=2,
            )
            freeze_rows(self.restricted.D_emb, rows)
        return self

    # -- phase 2 ------------------------------------------------------------
    def fit(self, train_loader: Iterable) -> LearnedRestriction:
        """Train the restriction against the KD loss. Returns ``self``.

        ``history`` is reset at the start, so after a failure it holds only the steps of this
        call that completed. A failed call leaves the updates of its completed steps applied
        (``D`` after every step, ``V`` after every completed interval); the cached restriction
        and the gradient of the unfinished interval are discarded.

        Raises:
            ValueError: Before any update, if a training batch has no pair of adjacent real
                tokens to score, or holds a token id outside the teacher's vocabulary.
            FloatingPointError: If a step's loss is not finite, before it updates anything.
        """
        if self.restricted is None:
            raise RuntimeError("call prepare() before fit()")
        self.history = []
        if self.config.steps == 0:  # nothing to train: leave the loader unread
            return self
        try:
            self._fit(train_loader)
        finally:
            self.restricted.uncache()
            self.restricted.zero_grad(set_to_none=True)
        return self

    def _fit(self, train_loader: Iterable) -> None:
        c = self.config
        rm, dev = self.restricted, self.device
        teacher = self.folded
        kd_fn = kd_loss(c.kd)
        v_lr = c.resolved_v_lr(self.teacher_src)

        rm.train()
        stiefel, euclid = rm.param_groups()
        opt_v = StiefelAdamV(stiefel, lr=v_lr, trust_region=c.v_trust_region)
        v_steps = math.ceil(c.steps / c.v_every)
        sch_v = _cosine_warmup(opt_v, v_steps, c.warmup_frac, floor=c.v_floor)
        opt_d = sch_d = None
        if euclid:
            # One fused kernel instead of a dozen foreach passes: on an L4 this was ~14 ms of
            # LRD's ~90 ms of GPU time per step at llama-160m. Same update rule.
            fused = True if dev.type == "cuda" else None
            opt_d = torch.optim.AdamW(euclid, lr=c.lr, weight_decay=0.01, fused=fused)
            sch_d = _cosine_warmup(opt_d, c.steps, c.warmup_frac)
        aux_until = int(c.aux_until_frac * c.steps)

        history = self.history
        vocab = teacher.model.embed_tokens.num_embeddings
        batches = _cycle_batches(
            train_loader,
            c.steps,
            dev,
            seed=c.seed,
            shuffle=c.shuffle,
            check=lambda i, ids, mask: _check_train_batch(i, ids, mask, vocab),
        )
        cached = c.v_every > 1
        pending = 0  # steps whose gradient V has collected but not yet stepped on
        for step, (ids, mask) in enumerate(batches):
            if step == 0 and cached:  # after the loader is validated: nothing to clean up before
                rm.cache_restriction()
            use_aux = c.aux_w > 0 and step < aux_until
            # Logits at position t predict token t+1: score t only when both are real tokens,
            # so a padded batch trains exactly like the same batch without its padding.
            kd_mask = None if mask is None else mask[:, :-1] * mask[:, 1:]
            aux = None
            if use_aux:
                with torch.no_grad():
                    t_out = teacher(input_ids=ids, attention_mask=mask, output_hidden_states=True)
                    t_logits = t_out.logits[:, :-1]
                s_out, hs_s = rm.hidden_and_logits(ids, stream=c.aux_stream, attention_mask=mask)
                kd = kd_fn(s_out.logits[:, :-1], t_logits, mask=kd_mask)
                # Anneal the aux term to zero: it shapes V's early travel, then hands off to
                # the true KD objective so the final basin is chosen by KD alone.
                lam = c.aux_w * (1.0 - step / max(1, c.steps))
                aux = _restriction_consistency(rm.V, hs_s, t_out.hidden_states, mask)
                loss = kd + lam * aux
            else:
                with torch.no_grad():
                    t_logits = teacher(input_ids=ids, attention_mask=mask).logits[:, :-1]
                s_logits = rm(ids, attention_mask=mask).logits[:, :-1]
                kd = loss = kd_fn(s_logits, t_logits, mask=kd_mask)

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"step {step}: the training loss is {float(loss.detach())} (kd "
                    f"{float(kd.detach())}); stopping before it reaches V and D"
                )
            if opt_d is not None:
                opt_d.zero_grad(set_to_none=True)
            loss.backward()
            pending += 1
            if c.grad_clip and euclid:
                torch.nn.utils.clip_grad_norm_(euclid, c.grad_clip)
            if pending == c.v_every or step == c.steps - 1:
                if cached:
                    rm.flush_cached_grad()
                    rm.V.grad.div_(pending)
                # V's step length is fixed by the normalized step (v_trust_region), which
                # rescales the update anyway, so clipping its gradient there would change
                # nothing except the direction's conditioning.
                if c.grad_clip and not c.v_trust_region:
                    torch.nn.utils.clip_grad_norm_(stiefel, c.grad_clip)
                opt_v.step()
                sch_v.step()
                opt_v.zero_grad(set_to_none=True)
                pending = 0
                if cached and step + 1 < c.steps:
                    rm.cache_restriction()
            if opt_d is not None:
                opt_d.step()
                sch_d.step()

            # `kd` is the distillation loss alone; `loss` adds the annealed aux term.
            rec = {"step": step, "kd": float(kd.detach()), "loss": float(loss.detach())}
            if aux is not None:
                rec["aux"] = float(aux.detach())
            history.append(rec)
            if c.log_every and (step % c.log_every == 0 or step == c.steps - 1):
                logger.info("step %d/%d kd=%.4f", step, c.steps, rec["kd"])

    # -- phase 3 ------------------------------------------------------------
    def fold(self) -> nn.Module:
        """Return a plain model of the teacher's class with weights ``V^T W_T V (+ D)``."""
        if self.restricted is None:
            raise RuntimeError("call prepare()/fit() before fold()")
        self.folded_student = self.restricted.fold().eval()
        return self.folded_student

    def principal_angle(self) -> float:
        """Largest principal angle (radians) between the trained ``V`` and its init ``V0``."""
        if self.restricted is None or self._V0 is None:
            return float("nan")
        s = torch.linalg.svdvals(self._V0.T @ self.restricted.V.detach()).clamp(-1, 1)
        return float(s.arccos().max())


# ---------------------------------------------------------------------------
# One-call entry point
# ---------------------------------------------------------------------------
def learned_restriction_distill(
    teacher: nn.Module,
    train_loader: Iterable,
    *,
    config: LRDConfig,
    calib_loader: Iterable | None = None,
) -> LRDResult:
    """Distil ``teacher`` into a restricted student and fold it for inference.

    Runs :meth:`LearnedRestriction.prepare` -> :meth:`~LearnedRestriction.fit` ->
    :meth:`~LearnedRestriction.fold`. The teacher is not modified.

    Args:
        teacher: A Llama-family causal LM (Llama, Mistral).
        train_loader: Batches of token ids: mappings with ``input_ids`` and optionally
            ``attention_mask`` (a dict or a tokenizer's ``BatchEncoding``), ``(input_ids,
            attention_mask)`` tuples, or bare tensors. It is read once, up to 16,384
            batches, and reshuffled in memory, so a generator works too.
        config: Student size and training options; see :meth:`LRDConfig.for_ratio`.
        calib_loader: Batches for measuring the teacher's residual stream. By default the
            first ``config.calib_batches`` batches of ``train_loader`` are used, and they are
            also trained on.

    Returns:
        An :class:`LRDResult` whose ``student`` is a plain model of the teacher's class with
        zero inference overhead.

    Raises:
        NotImplementedError: If the teacher's architecture isn't supported.
        ValueError: If a loader yields no batches.
    """
    _require_llama_family(teacher)
    lrd = LearnedRestriction(teacher, config)
    if calib_loader is None:
        calib_loader = _take(train_loader, config.calib_batches)
        if isinstance(train_loader, Iterator):  # reading it used these batches up: put them back
            train_loader = itertools.chain(calib_loader, train_loader)
    lrd.prepare(calib_loader)
    lrd.fit(train_loader)
    student = lrd.fold()
    hist = lrd.history
    return LRDResult(
        student=student,
        history=hist,
        max_principal_angle=lrd.principal_angle(),
        final_kd=hist[-1]["kd"] if hist else None,
        config=config,
        restriction_gap=lrd.restricted.restriction_gap(),
    )


# ---------------------------------------------------------------------------
# Small dataloader helpers
# ---------------------------------------------------------------------------
def _check_train_batch(i: int, ids: Tensor, mask: Tensor | None, vocab: int | None) -> None:
    """Raise unless batch ``i`` has a pair of adjacent real tokens and in-vocabulary ids."""
    if ids.dim() == 2 and mask is None:
        pairs = ids.shape[0] * (ids.shape[1] - 1)
    elif ids.dim() == 2:
        pairs = int((mask[:, :-1].bool() & mask[:, 1:].bool()).sum())
    if ids.dim() != 2 or pairs <= 0:
        raise ValueError(
            f"training batch {i} (shape {tuple(ids.shape)}) has no pair of adjacent real "
            f"tokens, so it has no next-token prediction to distil"
        )
    if vocab is not None and ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= vocab):
        raise ValueError(
            f"training batch {i} holds token ids in [{int(ids.min())}, {int(ids.max())}], "
            f"outside the teacher's vocabulary of {vocab}"
        )


def _take(loader, n: int) -> list:
    return list(itertools.islice(loader, n))  # reads no further than it returns


def _cycle_batches(
    loader,
    steps: int,
    device,
    *,
    seed: int = 0,
    shuffle: bool = True,
    buffer_cap: int = 16384,
    check: Callable[[int, Tensor, Tensor | None], None] | None = None,
):
    """Yield exactly ``steps`` ``(input_ids, attention_mask)`` pairs, seeded-random by default.

    ``attention_mask`` is ``None`` for batches that carry none.

    A plain, *unshuffled* list is a natural thing to hand this API -- but training the
    projection ``V`` on the residual stream is unusually sensitive to a low-diversity data
    trajectory: walking such a loader in order costs ~20 PPL on the llama-160m benchmark
    versus drawing batches at random (measured 2026-07-11). So the loader is buffered (up to
    ``buffer_cap`` batches, kept on their source device to spare GPU memory) and, with
    ``shuffle``, drawn in a fresh seeded permutation each pass -- matching the research
    driver's ``_batches`` and making the public entry point robust to how the caller's
    loader is built. ``shuffle=False`` replays the buffered batches in the loader's order.
    Either way the loader is read once, and never past ``buffer_cap`` batches: a loader that
    reshuffles each epoch is not re-read, and a one-shot iterator keeps every batch it was not
    asked for. ``check(i, ids, mask)``, if given, sees every buffered batch before the first
    one is yielded, so a batch that cannot be trained on fails the run before any update.
    """
    buf = [_as_batch(b) for b in itertools.islice(loader, buffer_cap)]
    if not buf:
        raise ValueError("train_loader yielded no batches")
    if check is not None:
        for i, (ids, mask) in enumerate(buf):
            check(i, ids, mask)
    if len(buf) == buffer_cap:
        try:
            more = len(loader) > buffer_cap
        except TypeError:  # an iterator: reading one more batch to find out would lose it
            more = True
        if more:
            # Say so. A silent cap reads as "we trained on your corpus" when we trained on a
            # prefix of it, and the difference is invisible in the loss curve.
            warnings.warn(
                f"train_loader reached buffer_cap={buffer_cap} batches; any batches after "
                f"them are not used (shuffling draws from that prefix). Raise buffer_cap to "
                f"cover the whole corpus.",
                RuntimeWarning,
                stacklevel=2,
            )

    def on_device(pair):
        ids, mask = pair
        return ids.to(device), (None if mask is None else mask.to(device))

    if not shuffle:
        for s in range(steps):
            yield on_device(buf[s % len(buf)])
        return

    g = torch.Generator().manual_seed(seed)
    order: list[int] = []
    for s in range(steps):
        if s % len(buf) == 0:
            order = torch.randperm(len(buf), generator=g).tolist()
        yield on_device(buf[order[s % len(buf)]])

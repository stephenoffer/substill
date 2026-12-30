"""Derive a compressed transformer config from a branch profile.

Encodes the Minitron findings:

- **Width-first**. Primary reduction comes from ``hidden_size`` (the
  residual branch rank) and ``intermediate_size`` (FFN up/gate ranks).
- **Whole heads**. By default (``preserve_head_dim``) the student keeps the
  teacher's head width and drops whole heads: the query-head count shrinks in
  proportion to ``hidden_size``.
- **Whole GQA groups**. A grouped-query teacher's student keeps the teacher's
  group size ``G = heads / kv_heads``. Its kv-head count is the smallest of what
  the K/V branch ranks ask for, the teacher's kv heads, and the query heads
  ``hidden_size`` allows divided by ``G``; it then has ``G`` query heads per kv
  head. So low K/V ranks drop query heads too. A teacher without
  ``num_key_value_heads`` (GPT-2) gets as many kv heads as query heads.
- **Contiguous depth drops**. When the user requests depth reduction,
  layers are removed as a contiguous block, never scattered.

Also exposes :func:`plan_progressive_stages` — the teacher-assistant
chain helper. When teacher-to-student compression is aggressive
(``ratio > max_single_step``, default 3x), returns a sequence of
intermediate configs so the driver can run a progressive distillation
chain rather than one big jump.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from ..util.validation import check_choice

if TYPE_CHECKING:  # needed only for annotations
    from transformers import PretrainedConfig

    from ..api import TeacherProfile

DepthPolicy = Literal["keep", "contiguous_tail", "contiguous_middle"]


@dataclass
class StudentConfig:
    """Minimal transformer config derived from a teacher profile.

    ``head_dim`` is the per-head width; ``None`` means ``hidden_size // num_attention_heads``.
    """

    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    num_hidden_layers: int
    head_dim: int | None = None

    def __post_init__(self) -> None:
        if self.num_key_value_heads < 1 or self.num_attention_heads % self.num_key_value_heads:
            raise ValueError(
                f"num_attention_heads={self.num_attention_heads} must be a positive multiple "
                f"of num_key_value_heads={self.num_key_value_heads}"
            )

    def as_dict(self) -> dict[str, int]:
        out = {
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "num_hidden_layers": self.num_hidden_layers,
        }
        if self.head_dim is not None:
            out["head_dim"] = self.head_dim
        return out


def _round_up(x: int, multiple: int) -> int:
    if multiple <= 1:
        return max(1, int(x))
    return int(math.ceil(max(1, x) / multiple) * multiple)


def _round_nearest(x: int, multiple: int) -> int:
    """Round to the nearest multiple, never below one multiple.

    Used for ``hidden_size`` under ``preserve_head_dim``, where the multiple is the
    teacher's head_dim (64 on GPT-2). Rounding *up* would inflate a requested rank of
    325 to 384 and add ~7% parameters; rounding to nearest gives 320, which is both
    closer to the profile's request and the better arm empirically (149.1 vs 158.4 PPL
    at matched parameters).
    """
    if multiple <= 1:
        return max(1, int(x))
    return int(max(1, round(max(1, x) / multiple)) * multiple)


def _div_nearest(a: int, b: int) -> int:
    """``a / b`` rounded to the nearest integer (halves up), in integer arithmetic."""
    return (2 * a + b) // (2 * b)


def _warn_on_uneven_ranks(branches: list, rank_map: dict[str, int]) -> None:
    """Warn when ``rank_map`` asks for different ranks within one branch kind.

    The student has one width per kind -- one ``intermediate_size``, one kv-head count --
    built from the largest rank of that kind, so per-layer differences are not built.
    """
    spread: dict[str, tuple[int, int]] = {}
    for b in branches:
        if b.name not in rank_map:
            continue
        r = int(rank_map[b.name])
        lo, hi = spread.get(b.kind, (r, r))
        spread[b.kind] = (min(lo, r), max(hi, r))
    uneven = {kind: lh for kind, lh in spread.items() if lh[0] != lh[1]}
    if uneven:
        listed = ", ".join(f"{kind} {lo}..{hi}" for kind, (lo, hi) in sorted(uneven.items()))
        warnings.warn(
            f"rank_map gives branches of one kind different ranks ({listed}). The student has "
            "one width per kind, so every layer is built at the largest rank of its kind; the "
            "per-layer allocation is not built, and the student has more parameters than the "
            "map implies.",
            UserWarning,
            stacklevel=3,
        )


def _branch_rank_by_kind(
    branches: Iterable,
    kind: str,
    reducer: str = "max",
    rank_map: dict[str, int] | None = None,
) -> int | None:
    """Aggregate behavioral rank across branches matching ``kind``.

    If ``rank_map`` is provided, the rank for branch ``b`` is taken as
    ``rank_map.get(b.name, b.behavioral_rank)``. This lets the rank allocator
    (:mod:`substill.compression.rank_allocator`) override per-branch ranks, but the
    reduction still collapses them to one rank per kind.
    """
    if rank_map is not None:
        values = [int(rank_map.get(b.name, b.behavioral_rank)) for b in branches if b.kind == kind]
    else:
        values = [int(b.behavioral_rank) for b in branches if b.kind == kind]
    if not values:
        return None
    if reducer == "max":
        return max(values)
    if reducer == "mean":
        return int(round(sum(values) / len(values)))
    if reducer == "min":
        return min(values)
    raise ValueError(f"unknown reducer: {reducer!r}")


def profile_to_student_config(
    profile: TeacherProfile,
    *,
    teacher_config: PretrainedConfig,
    arch_multiplier: float = 1.0,
    head_multiple: int | None = None,
    preserve_head_dim: bool = True,
    min_hidden: int = 64,
    depth_policy: DepthPolicy = "keep",
    depth_keep: int | None = None,
    rank_map: dict[str, int] | None = None,
) -> StudentConfig:
    """Turn a :class:`TeacherProfile` into a compressed student config.

    Parameters
    ----------
    profile
        :class:`TeacherProfile` with behavioral ranks per branch.
    teacher_config
        The teacher's config (must expose ``hidden_size``,
        ``intermediate_size``, ``num_attention_heads``,
        ``num_key_value_heads``, ``num_hidden_layers``). Falls back to
        ``num_attention_heads`` for ``num_key_value_heads`` if the
        teacher doesn't expose a GQA attribute.
    arch_multiplier
        Scale factor on the retained ranks (default 1.0 — purely
        profile-driven). Ignored when ``rank_map`` is provided.
    head_multiple
        Round ``hidden_size`` to this multiple (to the nearest one under
        ``preserve_head_dim``, up otherwise), and ``intermediate_size`` up to it.
        Defaults to the teacher's **head_dim** under ``preserve_head_dim`` (the
        config's ``head_dim`` when set, else ``hidden_size // num_attention_heads``),
        not to its head *count*, so that the student's residual coordinates land on
        teacher head boundaries; to the head count otherwise. See ``preserve_head_dim``.
    preserve_head_dim
        Keep the teacher's head_dim and reduce the head *count* instead (default).
        On GPT-2 a head's coordinates are residual coordinates, and absorbed init with
        a coordinate-truncation basis keeps the first ``hidden_size`` of them; heads lie
        contiguously along that axis, so if ``hidden_size`` is a multiple of the
        teacher's head_dim the student's heads *are* the teacher's leading heads, with
        q/k/v/o transferred whole. If it is not, every head becomes a fragment of one
        teacher head glued to a fragment of the next. A Llama-family student keeps
        whole teacher heads whenever its head_dim and GQA group size are the
        teacher's (see :func:`substill.builders.llama_absorb_targets`); a teacher that
        sets ``head_dim`` apart from ``hidden_size / heads`` keeps whole heads at any
        ``hidden_size``, with the head count scaled by ``hidden_size / teacher hidden``.

        Measured (GPT-2 -> 30.0M, n=3): at a *bit-identical*
        30,004,920 parameters, ``n_embd=384`` with 6 heads (head_dim 64) distills to
        158.41 +/- 1.51 PPL while the same width with 12 heads (head_dim 32) gets
        172.04 +/- 2.30. The old default produced ``n_embd=324, n_head=12``
        (head_dim 27, all twelve heads shattered) and reaches 160.74 +/- 1.64, against
        149.10 +/- 2.01 for the whole-head ``n_embd=320, n_head=5`` at matched
        parameters and less wall-clock. Set ``False`` for the legacy behavior.
    min_hidden
        Floor on ``hidden_size``.
    depth_policy
        ``"keep"`` preserves the teacher's layer count. Otherwise
        ``depth_keep`` is the target layer count; ``"contiguous_tail"``
        drops from the end, ``"contiguous_middle"`` drops from the
        middle (:func:`substill.build_student` can't absorb weights for that one).
    depth_keep
        Target ``num_hidden_layers`` when ``depth_policy != "keep"``.
    rank_map
        Optional dict mapping branch name to per-branch rank, as produced
        by the greedy q/cost knapsack allocator
        (:func:`substill.compression.rank_allocator.allocate_ranks`). When
        provided, the ranks override each branch's stored ``behavioral_rank``,
        ``arch_multiplier`` is set to 1.0 and ``preserve_head_dim`` to ``False``.
        Only one rank per kind is honored: the student has one width per kind, the
        largest rank the map (or, for branches it omits, the profile) gives that kind.
        So the map encodes the budget only when its ranks agree within each kind; a
        ``UserWarning`` says when they don't.

    Raises:
        ValueError: If the teacher's query heads do not split evenly over its kv heads, or a
            ``rank_map`` key names no branch of the profile.
    """
    check_choice("depth_policy", depth_policy, DepthPolicy)
    branches = list(profile.branches if hasattr(profile, "branches") else profile)
    if arch_multiplier <= 0:
        raise ValueError(f"arch_multiplier must be > 0, got {arch_multiplier}")
    if rank_map is not None:
        unknown = sorted(set(rank_map) - {b.name for b in branches})
        if unknown:
            raise ValueError(
                f"rank_map names no profile branch: {', '.join(unknown[:3])}"
                f"{' ...' if len(unknown) > 3 else ''}. Its keys are branch names such as "
                "'model.layers.0.attn.q'. "
                "FSDPipeline.fold_for_inference's map is keyed by module name and counts the "
                "input columns each gate kept, which are not branch ranks."
            )
        # The map's ranks are used as they are, not re-scaled.
        arch_multiplier = 1.0
        # It also encodes the head geometry the caller wants -- `cpi_rank_map`, for
        # one, requires H_s == H_t and compresses head_dim instead. Rounding the
        # hidden size to the teacher's head_dim would silently override that.
        preserve_head_dim = False
        _warn_on_uneven_ranks(branches, rank_map)

    t_hidden = int(getattr(teacher_config, "hidden_size", 0)) or int(
        getattr(teacher_config, "n_embd", 0)
    )
    t_interm = int(getattr(teacher_config, "intermediate_size", 0)) or int(
        getattr(teacher_config, "n_inner", 0) or 4 * t_hidden
    )
    t_heads = int(getattr(teacher_config, "num_attention_heads", 0)) or int(
        getattr(teacher_config, "n_head", 1)
    )
    # A config without the field (GPT-2) has no grouped-query attention to keep.
    gqa = getattr(teacher_config, "num_key_value_heads", None) is not None
    t_kv_heads = int(getattr(teacher_config, "num_key_value_heads", None) or t_heads)
    t_layers = int(getattr(teacher_config, "num_hidden_layers", 0)) or int(
        getattr(teacher_config, "n_layer", 1)
    )
    if t_hidden < 1:
        raise ValueError("teacher config missing hidden_size / n_embd")
    if t_kv_heads < 1 or t_heads % t_kv_heads:
        raise ValueError(f"teacher's {t_heads} query heads do not split over {t_kv_heads} kv heads")
    group = t_heads // t_kv_heads

    # The rule of `substill.util.hf.head_dim_of`: the config's head_dim when set (Qwen3 and
    # Mistral-Nemo set it apart from hidden_size / heads), else hidden_size / heads.
    t_head_dim = int(getattr(teacher_config, "head_dim", None) or max(1, t_hidden // t_heads))
    coupled = t_heads * t_head_dim == t_hidden  # attention as wide as the residual stream
    if head_multiple is None:
        # Round to the teacher's head_dim, not its head count, so the retained
        # residual coordinates are whole teacher heads. See `preserve_head_dim`.
        head_multiple = t_head_dim if preserve_head_dim else max(1, t_heads)

    # Residual rank drives hidden_size if we have a residual branch in
    # the profile; otherwise use the max Q/K/V/O rank as a proxy.
    resid = _branch_rank_by_kind(branches, "block.residual", reducer="max", rank_map=rank_map)
    if resid is None:
        resid = max(
            _branch_rank_by_kind(branches, "attn.q", reducer="max", rank_map=rank_map) or 0,
            _branch_rank_by_kind(branches, "attn.o", reducer="max", rank_map=rank_map) or 0,
            _branch_rank_by_kind(branches, "ffn.down", reducer="max", rank_map=rank_map) or 0,
        )
    if resid <= 0:
        resid = t_hidden  # unable to determine → keep teacher size
    _round = _round_nearest if preserve_head_dim else _round_up
    hidden_size = min(t_hidden, _round(int(round(resid * arch_multiplier)), head_multiple))
    # Floor at min_hidden, but never exceed the teacher (a compression method must
    # not inflate). On tiny teachers (hidden < min_hidden) the cap wins, which also
    # keeps the absorbed bases V_in/V_out valid Stiefel points (n >= k).
    hidden_size = max(hidden_size, min(min_hidden, t_hidden))

    # Intermediate driven by FFN branches.
    ffn_up = _branch_rank_by_kind(branches, "ffn.up", reducer="max", rank_map=rank_map)
    ffn_gate = _branch_rank_by_kind(branches, "ffn.gate", reducer="max", rank_map=rank_map)
    ffn_max = max(ffn_up or 0, ffn_gate or 0)
    if ffn_max <= 0:
        ffn_max = t_interm
    intermediate_size = min(
        t_interm, _round_up(int(round(ffn_max * arch_multiplier)), head_multiple)
    )
    intermediate_size = max(intermediate_size, hidden_size)  # floor at hidden

    # Attention heads. With `preserve_head_dim` we keep the teacher's head_dim and
    # drop whole heads, the count shrinking with hidden_size, so each surviving head is
    # a teacher head. (A teacher whose attention is as wide as its residual needs
    # hidden_size to be a multiple of head_dim for that.) Otherwise fall back to the
    # legacy rule: keep the teacher's head *count* and shrink head_dim, reducing the
    # count only when it fails to divide hidden_size.
    if preserve_head_dim and (not coupled or hidden_size % t_head_dim == 0):
        num_heads = max(1, min(t_heads, _div_nearest(hidden_size * t_heads, t_hidden)))
        head_dim = t_head_dim
    else:
        num_heads = t_heads
        while num_heads > 1 and hidden_size % num_heads != 0:
            num_heads -= 1
        # The attention keeps the teacher's width relative to the residual stream (equal
        # to it unless the teacher sets head_dim apart), split over num_heads.
        head_dim = max(1, _div_nearest(hidden_size * t_heads * t_head_dim, t_hidden * num_heads))

    # KV heads: whole groups. Query head i attends kv head i // G in the teacher, so the
    # student keeps G query heads per kv head; anything else pairs queries with kv heads
    # they were never trained against.
    if gqa:
        kv_heads = min(t_kv_heads, num_heads // group)
        kv_max = max(
            _branch_rank_by_kind(branches, "attn.k", reducer="max", rank_map=rank_map) or 0,
            _branch_rank_by_kind(branches, "attn.v", reducer="max", rank_map=rank_map) or 0,
        )
        if kv_max > 0:
            kv_heads = min(kv_heads, int(round(kv_max * arch_multiplier / head_dim)))
        kv_heads = max(1, kv_heads)
        num_heads = group * kv_heads
    else:
        kv_heads = num_heads

    # Depth.
    num_layers = t_layers
    if depth_policy != "keep":
        if depth_keep is None:
            raise ValueError(f"depth_policy={depth_policy!r} needs depth_keep, the layer count")
        num_layers = int(max(1, min(depth_keep, t_layers)))

    return StudentConfig(
        hidden_size=int(hidden_size),
        intermediate_size=int(intermediate_size),
        num_attention_heads=int(num_heads),
        num_key_value_heads=int(kv_heads),
        num_hidden_layers=int(num_layers),
        head_dim=int(head_dim),
    )


def plan_progressive_stages(
    teacher_config: PretrainedConfig,
    target: StudentConfig,
    *,
    max_single_step: float = 3.0,
    n_stages: int | None = None,
) -> list[StudentConfig]:
    """Teacher-assistant chain planner.

    If the compression ratio from teacher to target exceeds
    ``max_single_step`` (measured by ``hidden_size``), returns one or
    more intermediate configs between teacher and target. Otherwise
    returns ``[target]``.
    """
    t_hidden = int(getattr(teacher_config, "hidden_size", 0)) or int(
        getattr(teacher_config, "n_embd", 0)
    )
    t_interm = int(getattr(teacher_config, "intermediate_size", 0)) or int(
        getattr(teacher_config, "n_inner", 0) or 4 * t_hidden
    )
    t_heads = int(getattr(teacher_config, "num_attention_heads", 0)) or int(
        getattr(teacher_config, "n_head", 1)
    )
    t_kv = int(getattr(teacher_config, "num_key_value_heads", t_heads) or t_heads)
    t_layers = int(getattr(teacher_config, "num_hidden_layers", 0)) or int(
        getattr(teacher_config, "n_layer", 1)
    )

    if target.hidden_size <= 0:
        return [target]
    ratio = max(t_hidden / max(1, target.hidden_size), 1.0)
    if n_stages is None:
        n_stages = max(1, int(math.ceil(math.log(ratio) / math.log(max_single_step))))
    if n_stages <= 1:
        return [target]

    stages: list[StudentConfig] = []
    for i in range(1, n_stages + 1):
        frac = i / n_stages
        hidden = int(round(t_hidden * (target.hidden_size / t_hidden) ** frac))
        interm = int(round(t_interm * (target.intermediate_size / t_interm) ** frac))
        heads = int(round(t_heads * (target.num_attention_heads / t_heads) ** frac))
        heads = max(1, heads)
        while hidden % heads != 0 and heads > 1:
            heads -= 1
        kv = int(round(t_kv * (target.num_key_value_heads / t_kv) ** frac))
        kv = max(1, min(kv, heads))
        while heads % kv != 0 and kv > 1:
            kv -= 1
        layers = int(round(t_layers * (target.num_hidden_layers / t_layers) ** frac))
        stages.append(
            StudentConfig(
                hidden_size=hidden,
                intermediate_size=max(interm, hidden),
                num_attention_heads=heads,
                num_key_value_heads=kv,
                num_hidden_layers=max(1, layers),
            )
        )
    return stages


__all__ = [
    "StudentConfig",
    "DepthPolicy",
    "profile_to_student_config",
    "plan_progressive_stages",
]

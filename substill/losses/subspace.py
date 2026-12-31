"""F-ASD branchwise subspace loss.

Given a :class:`TeacherProfile` (a list of :class:`BranchProfile`s),
this module:

1. Stores the teacher's per-branch principal components
   ``V[:, :k_behavioral]`` as non-trainable buffers.
2. Builds per-branch learnable projectors mapping the student's branch
   activation (last dim ``C_s``) to the teacher's retained rank ``k``.
   The default projector is **semi-orthogonal** — parameterized via
   :func:`torch.nn.utils.parametrizations.orthogonal` — so the loss is
   not free to compensate for a deficient student with an expressive
   projector.
3. Applies one of three comparison objectives on the
   ``(N, k)``-reshaped coefficients:

   - ``"gram"`` — Frobenius distance between Gram matrices ``Z Z^T``
     using the trace identity. Basis-invariant.
   - ``"cka"`` — centered kernel alignment. Basis- and scale-invariant.
   - ``"procrustes"`` — whitened orthogonal Procrustes plus second-moment
     (``covariance_calibration``, uncentered) and norm calibration terms.
     The "middle-ground" objective from
     the design brief: rotation-invariant inside the subspace but
     tight enough to drive alignment.

4. Supports a step-indexed :class:`Schedule` that linearly anneals
   between the three objectives across training.

5. After warm-up, :meth:`fold_projectors_into_` moves each square
   rotation projector into the teacher basis and drops it, so that branch is
   supervised directly, without a learnable bridge that could hide
   deficiencies. Only a branch whose student width equals the teacher's
   retained rank has such a projector, and :func:`substill.build_student`
   does not size branches that way, so on its students most or all
   branches keep their projector (see :meth:`fold_projectors_into_`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import functional as F
from torch.nn.utils.parametrizations import orthogonal

from ..util.device import to_float64
from ..util.validation import check_choice
from .procrustes import (
    covariance_calibration,
    norm_calibration,
    procrustes_distance,
)

if TYPE_CHECKING:  # needed only for annotations
    from ..api import BranchProfile, TeacherProfile

Objective = Literal["gram", "cka", "procrustes"]
Projector = Literal["semiortho", "linear"]


@dataclass
class ScheduleStage:
    """One phase of a training schedule."""

    start_frac: float
    end_frac: float
    weights: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in self.weights:
            check_choice("ScheduleStage weights key", name, Objective)

    def contains(self, frac: float) -> bool:
        return self.start_frac <= frac < self.end_frac


@dataclass
class Schedule:
    """Step-fraction-indexed loss objective schedule.

    Each stage specifies weights over objectives ``{"gram", "cka",
    "procrustes"}``. Between stages, weights can optionally be linearly
    interpolated; by default they switch discretely.

    ``feature_weight`` is an overall multiplier on the subspace-feature
    loss as a whole (the per-objective weights sum to it inside a
    stage). Useful for a linear fade-out at the end of training.
    """

    stages: list[ScheduleStage]
    feature_weight_schedule: list[tuple[float, float]] | None = None
    interpolate: bool = True
    blend_width: float = 0.05  # fraction of step-budget to linearly blend across stage boundaries

    def objective_weights(self, frac: float) -> dict[str, float]:
        if not self.stages:
            return {"procrustes": 1.0}

        active = None
        for stage in self.stages:
            if stage.contains(frac):
                active = stage
                break
        if active is None:
            active = self.stages[-1]

        if not self.interpolate or self.blend_width <= 0:
            return dict(active.weights)

        # Linear blend across the last `blend_width` fraction of this stage
        # into the next stage's weights, so objectives don't switch abruptly.
        stage_idx = self.stages.index(active)
        if stage_idx == len(self.stages) - 1:
            return dict(active.weights)
        end = active.end_frac
        blend_start = end - self.blend_width
        if frac < blend_start:
            return dict(active.weights)
        t = (frac - blend_start) / max(1e-8, self.blend_width)
        t = max(0.0, min(1.0, t))
        next_stage = self.stages[stage_idx + 1]
        keys = set(active.weights) | set(next_stage.weights)
        out = {}
        for k in keys:
            a = float(active.weights.get(k, 0.0))
            b = float(next_stage.weights.get(k, 0.0))
            w = (1 - t) * a + t * b
            # Drop zero-weight entries so callers that iterate keys get a
            # minimal set; also keeps behavior consistent with the
            # non-blending path.
            if w > 0.0:
                out[k] = w
        return out

    def feature_weight(self, frac: float) -> float:
        if not self.feature_weight_schedule:
            return 1.0
        pts = self.feature_weight_schedule
        if frac <= pts[0][0]:
            return pts[0][1]
        if frac >= pts[-1][0]:
            return pts[-1][1]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:], strict=False):
            if x0 <= frac <= x1:
                if x1 == x0:
                    return y1
                return y0 + (y1 - y0) * (frac - x0) / (x1 - x0)
        return pts[-1][1]


def default_schedule() -> Schedule:
    """Default transformer schedule: gram → cka → procrustes → fade."""
    return Schedule(
        stages=[
            ScheduleStage(0.0, 0.10, {"gram": 1.0}),
            ScheduleStage(0.10, 0.40, {"cka": 1.0}),
            ScheduleStage(0.40, 1.0, {"procrustes": 1.0}),
        ],
        feature_weight_schedule=[(0.0, 1.0), (0.80, 1.0), (1.0, 0.0)],
    )


# -- loss primitives ---------------------------------------------------


def _l2_normalize(Z: Tensor, eps: float = 1e-6) -> Tensor:
    """L2 normalize per-sample over the last dim."""
    return F.normalize(Z, dim=-1, eps=eps)


def _real_rows(hidden: Tensor, mask: Tensor) -> Tensor:
    """The ``(N_real, C)`` rows of ``hidden`` where ``mask`` is nonzero.

    Applies only when ``hidden``'s leading dimensions are the mask's shape, the rule profiling
    uses; any other hidden is returned whole.
    """
    if tuple(hidden.shape[:-1]) != tuple(mask.shape):
        return hidden
    return hidden[mask.to(hidden.device).bool()]


def _to_nk(Z: Tensor) -> Tensor:
    """Flatten any leading batch/time dims to give ``(N, k)``."""
    if Z.dim() <= 1:
        raise ValueError(f"expected 2+D tensor, got {Z.shape}")
    if Z.dim() == 2:
        return Z
    return Z.reshape(-1, Z.shape[-1])


def gram_distance(Z_s: Tensor, Z_t: Tensor) -> Tensor:
    """``(1/N^2) * ||Z_s Z_s^T - Z_t Z_t^T||_F^2`` via the trace identity.

    ``||K_s - K_t||^2 = tr(K_s K_s) - 2 tr(K_s K_t) + tr(K_t K_t)``,
    and ``tr(K_s K_t) = ||Z_s^T Z_t||^2``. Only ``k x k`` inner
    products are materialized.
    """
    if Z_s.shape != Z_t.shape:
        raise ValueError(f"shape mismatch: {Z_s.shape} vs {Z_t.shape}")
    N = Z_s.shape[0]
    if N == 0:
        return Z_s.new_zeros(())
    ss = (Z_s.T @ Z_s).pow(2).sum()
    tt = (Z_t.T @ Z_t).pow(2).sum()
    st = (Z_s.T @ Z_t).pow(2).sum()
    return (ss + tt - 2.0 * st) / float(N * N)


def cka_distance(Z_s: Tensor, Z_t: Tensor, eps: float = 1e-8) -> Tensor:
    """``1 - linear CKA(Z_s, Z_t)``. Scale- and orthogonal-invariant."""
    if Z_s.shape != Z_t.shape:
        raise ValueError(f"shape mismatch: {Z_s.shape} vs {Z_t.shape}")
    N = Z_s.shape[0]
    if N < 2:
        return Z_s.new_zeros(())
    Zs = Z_s - Z_s.mean(dim=0, keepdim=True)
    Zt = Z_t - Z_t.mean(dim=0, keepdim=True)
    num = (Zs.T @ Zt).pow(2).sum()
    den_s = (Zs.T @ Zs).pow(2).sum()
    den_t = (Zt.T @ Zt).pow(2).sum()
    # Square roots before the product: den_s * den_t is a fourth power of the activations'
    # scale and overflows float32 for large activations. Clamp before each root, whose
    # gradient is infinite at zero.
    den = den_s.clamp_min(eps).sqrt() * den_t.clamp_min(eps).sqrt()
    sim = num / den
    return (1.0 - sim).clamp_min(0.0)


# -- the loss module ---------------------------------------------------


class F_ASDLoss(nn.Module):
    """Branchwise subspace distillation loss.

    Parameters
    ----------
    profile
        :class:`TeacherProfile` (or any iterable of :class:`BranchProfile`).
    student_widths
        Optional per-branch student output widths. If omitted, the
        projector is built lazily on first forward from the incoming
        hidden shape.
    objective
        Default objective if ``schedule`` is not supplied.
    schedule
        Optional :class:`Schedule` that overrides ``objective`` per step.
    normalize_features
        L2-normalize the projected student and teacher vectors before
        computing the loss (default True).
    projector
        ``"semiortho"`` (default) uses a semi-orthogonal parameterization
        so the projector cannot scale or skew features arbitrarily.
        ``"linear"`` uses an unconstrained ``nn.Linear``.
    calibration_lambdas
        ``(lambda_cov, lambda_norm)`` weights for the second-moment
        (``covariance_calibration``) and norm-calibration terms added to the Procrustes loss.
        Default
        ``(0.01, 0.001)`` matches the design brief.
    instability_weights
        Optional dict ``branch_name -> [0, 1]`` multiplier on the
        per-branch loss contribution, e.g. derived from
        :func:`substill.profiling.stability.bootstrap_principal_angles`.
    """

    def __init__(
        self,
        profile: TeacherProfile | Sequence[BranchProfile],
        *,
        student_widths: dict[str, int] | None = None,
        objective: Objective = "procrustes",
        schedule: Schedule | None = None,
        normalize_features: bool = True,
        projector: Projector = "semiortho",
        calibration_lambdas: tuple[float, float] = (0.01, 0.001),
        instability_weights: dict[str, float] | None = None,
    ) -> None:
        super().__init__()
        check_choice("objective", objective, Objective)
        check_choice("projector", projector, Projector)
        # Accept TeacherProfile or a raw list of BranchProfile.
        branches = list(profile.branches) if hasattr(profile, "branches") else list(profile)
        if not branches:
            raise ValueError("F_ASDLoss requires at least one BranchProfile")

        self.branch_names: list[str] = [b.name for b in branches]
        self.branch_ks: dict[str, int] = {b.name: int(b.behavioral_rank) for b in branches}
        self.branch_dims: dict[str, int] = {
            b.name: int(b.principal_components.shape[0]) for b in branches
        }
        self.objective: Objective = objective
        self.schedule = schedule
        self.normalize_features = normalize_features
        self.projector_kind = projector
        self.lambda_cov, self.lambda_norm = calibration_lambdas
        self.instability_weights = dict(instability_weights or {})

        # Store teacher bases V[:, :k] per branch as buffers.
        for i, b in enumerate(branches):
            V = b.principal_components[:, : int(b.behavioral_rank)].contiguous().float()
            self.register_buffer(f"V_{i}", V)
        self._branch_index: dict[str, int] = {name: i for i, name in enumerate(self.branch_names)}

        # Projectors are lazily built; optionally pre-allocated from student_widths.
        self.projectors = nn.ModuleDict()
        if student_widths is not None:
            for name, width in student_widths.items():
                k = self.branch_ks.get(name)
                if k is None:
                    continue
                self.projectors[self._safe_key(name)] = self._make_projector(width, k)
        self._folded: set[str] = set()
        # Folded before their first forward: folded then if the student's width is the rank.
        self._fold_pending: set[str] = set()

    # -- projector plumbing -------------------------------------------

    @staticmethod
    def _safe_key(name: str) -> str:
        return name.replace(".", "_")

    def _make_projector(self, in_dim: int, out_dim: int) -> nn.Module:
        layer = nn.Linear(in_dim, out_dim, bias=False)
        if self.projector_kind == "semiortho":  # orthogonal() handles wide and tall weights
            layer = orthogonal(layer)
        return layer

    def _get_v(self, name: str) -> Tensor:
        i = self._branch_index[name]
        return getattr(self, f"V_{i}")

    # Both projections run in float32 whatever the hiddens' dtype: a bf16 teacher and an fp32
    # student otherwise meet in one matmul, and the orthogonal parametrization has no bf16 CPU
    # kernel. Both are no-ops on float32 hiddens.
    def _project_teacher(self, name: str, hidden: Tensor) -> Tensor:
        V = self._get_v(name).to(device=hidden.device, dtype=torch.float32)
        return _to_nk(hidden.float() @ V)

    def _project_student(self, name: str, hidden: Tensor) -> Tensor:
        key = self._safe_key(name)
        k = self.branch_ks[name]
        in_dim = hidden.shape[-1]
        hidden = hidden.float()
        if name in self._fold_pending:
            self._fold_pending.discard(name)
            if in_dim == k:
                self._folded.add(name)
        if name in self._folded:
            if in_dim != k:
                raise ValueError(
                    f"branch {name!r} is folded but student hidden dim {in_dim} "
                    f"!= retained rank {k}. Re-fold after shape changes."
                )
            return _to_nk(hidden)
        if key not in self.projectors:
            self.projectors[key] = self._make_projector(in_dim, k).to(
                device=hidden.device, dtype=torch.float32
            )
        proj = self.projectors[key].to(device=hidden.device, dtype=torch.float32)
        return _to_nk(proj(hidden))

    # -- public forward -----------------------------------------------

    def forward(
        self,
        student_hiddens: dict[str, Tensor],
        teacher_hiddens: dict[str, Tensor],
        *,
        step_frac: float | None = None,
        mask: Tensor | None = None,
    ) -> Tensor:
        """The feature loss between the student's and the teacher's branch hiddens.

        ``mask`` is the batch's ``(B, T)`` attention mask: only positions where it is nonzero
        enter the Gram, CKA and Procrustes terms, so padding does not count. It applies to
        hiddens shaped ``(B, T, C)``; hiddens of any other shape are used whole.

        The projections and the comparison run in float32 whatever the hiddens' dtype, and the
        projectors are float32 parameters, so a bf16 teacher works with an fp32 or bf16 student.
        """
        weights = self._resolve_weights(step_frac)
        if not weights:
            # nothing to compute
            return teacher_hiddens[self.branch_names[0]].new_zeros(())

        total = None
        count = 0
        for name in self.branch_names:
            if name not in student_hiddens or name not in teacher_hiddens:
                continue
            s_hid = student_hiddens[name]
            t_hid = teacher_hiddens[name]
            if mask is not None:
                s_hid, t_hid = _real_rows(s_hid, mask), _real_rows(t_hid, mask)

            Z_s = self._project_student(name, s_hid)
            Z_t = self._project_teacher(name, t_hid).detach()
            if self.normalize_features:
                Z_s = _l2_normalize(Z_s)
                Z_t = _l2_normalize(Z_t)

            per_branch = self._compute_loss(Z_s, Z_t, weights)
            w = self.instability_weights.get(name, 1.0)
            per_branch = per_branch * float(w)

            total = per_branch if total is None else total + per_branch
            count += 1

        if total is None:
            # no matching branch names — return zero with the right device/dtype
            ref = next(iter(teacher_hiddens.values()))
            return ref.new_zeros(())
        loss = total / float(count)
        if self.schedule is not None and step_frac is not None:
            loss = loss * self.schedule.feature_weight(step_frac)
        return loss

    def _compute_loss(self, Z_s: Tensor, Z_t: Tensor, weights: dict[str, float]) -> Tensor:
        parts = []
        if weights.get("gram", 0.0) > 0:
            parts.append(weights["gram"] * gram_distance(Z_s, Z_t))
        if weights.get("cka", 0.0) > 0:
            parts.append(weights["cka"] * cka_distance(Z_s, Z_t))
        if weights.get("procrustes", 0.0) > 0:
            p = procrustes_distance(Z_s, Z_t)
            p = p + self.lambda_cov * covariance_calibration(Z_s, Z_t)
            p = p + self.lambda_norm * norm_calibration(Z_s, Z_t)
            parts.append(weights["procrustes"] * p)
        if not parts:
            return Z_s.new_zeros(())
        out = parts[0]
        for p in parts[1:]:
            out = out + p
        return out

    def _resolve_weights(self, step_frac: float | None) -> dict[str, float]:
        if self.schedule is not None and step_frac is not None:
            return self.schedule.objective_weights(step_frac)
        return {self.objective: 1.0}

    # -- runtime mutation: profile refresh ----------------------------

    def refresh_from_profile(self, profile: TeacherProfile | Sequence[BranchProfile]) -> None:
        """Hot-swap per-branch bases (and ranks, where safe) from a refresh.

        For folded branches the student's hidden dim is locked to the old
        retained rank. The refresh may only update the *basis* (first
        ``old.shape[1]`` columns of the new PCA projected onto the same row
        space); rank changes are ignored to preserve the folded forward pass.

        For non-folded branches the projector is rebuilt on next forward when
        the retained rank changes.

        The on-policy refresh can produce a new PCA with a much larger
        ``behavioral_rank`` (e.g. 2664) for ``ffn.up`` while the student's
        intermediate dim is 768; a blind swap would break the next forward pass.
        """
        branches = list(profile.branches if hasattr(profile, "branches") else profile)
        for b in branches:
            if b.name not in self._branch_index:
                continue
            i = self._branch_index[b.name]
            old = getattr(self, f"V_{i}")
            new_rank = int(b.behavioral_rank)
            new_V = b.principal_components[:, :new_rank].contiguous().float()

            if b.name in self._folded:
                if new_V.shape[0] == old.shape[0] and new_V.shape[1] >= old.shape[1]:
                    # ``old`` carries the fold's rotation (V @ W). Keep the new span but in
                    # the coordinates closest to the old basis: new @ R with R the orthogonal
                    # Procrustes solution of min ||new R - old||, R = U Vh for
                    # svd(new^T old) = U S Vh.
                    # float64 where it can live (the CPU for an Apple GPU), then back.
                    nv = to_float64(new_V[:, : old.shape[1]])
                    U, _, Vh = torch.linalg.svd(nv.T @ to_float64(old, nv.device))
                    old.copy_((nv @ U @ Vh).to(old.dtype).to(old.device))
                # Rank is locked for folded branches — don't touch branch_ks.
                continue

            if new_V.shape != old.shape:
                delattr(self, f"V_{i}")
                self.register_buffer(f"V_{i}", new_V)
                key = self._safe_key(b.name)
                if key in self.projectors:
                    del self.projectors[key]
            else:
                old.copy_(new_V.to(device=old.device, dtype=old.dtype))
            self.branch_ks[b.name] = new_rank

    # -- runtime mutation: fold projectors ----------------------------

    def fold_projectors_into_(self, student: nn.Module | None = None) -> list[str]:
        """Replace learned projectors with identity after warm-up, keeping the loss unchanged.

        The projector maps the student's branch state ``s`` to ``s @ W^T``, compared with the
        teacher's ``h @ V``. When ``W`` is a square rotation (the student's branch width
        ``C_s`` equals the retained rank ``k``), comparing ``s`` with ``h @ V @ W`` is the same
        comparison, so the rotation moves into the teacher basis buffer ``V`` and the projector
        is dropped.

        Branches whose projector is not square, or not orthogonal (``projector="linear"``), have
        no loss-preserving fold; they keep their projector and are returned. A non-square
        semi-orthogonal ``W`` keeps only the part of ``s`` in its row space, which no change of
        teacher basis reproduces. :func:`substill.build_student` does not make ``C_s == k``: it
        gives every layer one residual width (the largest residual rank times
        ``arch_multiplier``, rounded to whole heads and floored at ``min_hidden``) and sizes
        attention and FFN branches by the head and FFN geometry, while ``k`` is each branch's
        own behavioral rank. On its students, most or all branches are returned.

        A branch with no projector yet has not been seen, so its width is unknown: it is folded
        on its first forward if that width is ``k``, gets a projector then otherwise, and is
        not returned. ``student`` is accepted for backward compatibility and unused.
        """
        skipped: list[str] = []
        for name in list(self.branch_names):
            if name in self._folded:
                continue
            key = self._safe_key(name)
            if key not in self.projectors:
                self._fold_pending.add(name)  # checked against the width on the first forward
                continue
            W = self.projectors[key].weight.detach()  # orthogonal parametrization included
            k = self.branch_ks[name]
            eye = torch.eye(k, device=W.device, dtype=W.dtype)
            if W.shape != (k, k) or not torch.allclose(W.T @ W, eye, atol=1e-4):
                skipped.append(name)
                continue
            # s @ W^T vs h @ V  is the same comparison as  s vs h @ V @ W  (W^T W = I).
            i = self._branch_index[name]
            V = getattr(self, f"V_{i}")
            new_V = (V @ W.to(V.device, V.dtype)).contiguous()
            delattr(self, f"V_{i}")
            self.register_buffer(f"V_{i}", new_V)
            del self.projectors[key]
            self._folded.add(name)
        return skipped


__all__ = [
    "F_ASDLoss",
    "Schedule",
    "ScheduleStage",
    "default_schedule",
    "gram_distance",
    "cka_distance",
]

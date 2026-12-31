"""Top-level F-ASD API: profile, capture, TeacherProfile, BranchProfile.

Profile produces a snapshot saved without pickle, capture exposes per-branch hidden
states, and :class:`F_ASDLoss` plugs into the user's training loop.
"""

from __future__ import annotations

import contextlib
import itertools
import pickle
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
from torch import Tensor

from .autodetect import BranchSpec, Mode, autodetect_branches
from .profiling.activation_capture import (
    BranchCaptureEngine,
    BranchHiddenCapture,
)
from .profiling.behavioral_rank import Search, choose_behavioral_rank
from .profiling.token_weighting import Method as WeightMethod
from .profiling.token_weighting import compute_weights
from .util.batches import logits_of, run, to_device
from .util.device import eval_mode, resolve_device, to_float64
from .util.validation import check_choice

PCABackend = Literal["auto", "exact", "randomized", "oja"]

# -- BranchProfile / TeacherProfile ------------------------------------


@dataclass
class BranchProfile:
    """Profile for a single branch.

    From :func:`profile`, ``principal_components`` and ``eigenvalues`` are the eigenvectors
    (columns, by descending eigenvalue) and eigenvalues of the branch's second moment
    ``E[x x^T]``: each eigenvalue is the mean square of ``x`` along its column, variance plus
    squared mean. ``variance_rank`` comes from the centered covariance instead.
    """

    name: str
    kind: str
    module_path: str
    principal_components: Tensor  # (C, C) eigenvectors of E[x x^T], descending
    eigenvalues: Tensor  # (C,) eigenvalues of E[x x^T]
    behavioral_rank: int
    variance_rank: int  # fewest covariance eigenvectors holding the variance threshold
    channels: int
    kl_curve: list[tuple[int, float]] = field(default_factory=list)
    slice: tuple[int, int] | None = None
    calibration_meta: dict = field(default_factory=dict)
    hook_point: str = "output"  # the side of the module profiled: "output" or "input"


@dataclass
class TeacherProfile:
    """Branchwise teacher profile.

    :meth:`save` writes a plain file of tensors, numbers and strings; :meth:`load` reads it
    with ``torch.load(weights_only=True)``, so loading a profile never executes code from it.
    """

    branches: list[BranchProfile]
    meta: dict = field(default_factory=dict)

    def names(self) -> list[str]:
        return [b.name for b in self.branches]

    def get(self, name: str) -> BranchProfile | None:
        for b in self.branches:
            if b.name == name:
                return b
        return None

    # save/load round-trip ------------------------------------------

    def save(self, path: str | Path) -> None:
        """Write the profile to ``path`` (a ``torch.save`` file of plain values)."""
        branches = []
        for b in self.branches:
            d = {f.name: getattr(b, f.name) for f in fields(b)}
            d["kl_curve"] = [list(pair) for pair in b.kl_curve]
            d["slice"] = None if b.slice is None else list(b.slice)
            branches.append(d)
        payload = {"format": _PROFILE_FORMAT, "version": 1, "meta": self.meta, "branches": branches}
        _require_plain(payload, "profile")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str | Path) -> TeacherProfile:
        """Read a profile written by :meth:`save`. Never executes code from the file."""
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except pickle.UnpicklingError as e:
            raise ValueError(
                f"{path} is not a substill profile file. Profiles saved before substill 0.5 "
                f"were pickles, which can run code when loaded, so they are no longer read; "
                f"re-run substill.profile() and save the result again."
            ) from e
        if not isinstance(payload, dict) or payload.get("format") != _PROFILE_FORMAT:
            raise ValueError(f"{path} is not a substill profile file")
        branches = []
        for d in payload["branches"]:
            d = dict(d)
            d["kl_curve"] = [tuple(pair) for pair in d["kl_curve"]]
            d["slice"] = None if d["slice"] is None else tuple(d["slice"])
            branches.append(BranchProfile(**d))
        return cls(branches=branches, meta=payload["meta"])


_PROFILE_FORMAT = "substill.TeacherProfile"
_PLAIN = (Tensor, nn.Parameter, str, int, float, bool, type(None))


def _require_plain(value, where: str) -> None:
    """Raise unless ``value`` holds only tensors, numbers, strings, None, lists and dicts.

    Types are matched exactly: a subclass such as ``numpy.float64`` or a ``str`` enum would
    save, but the weights-only loader refuses its class.
    """
    if type(value) is dict:
        for k, v in value.items():
            if type(k) is not str:
                raise TypeError(f"{where}: dict keys must be strings, got {type(k).__name__}")
            _require_plain(v, f"{where}.{k}")
    elif type(value) in (list, tuple):
        for i, v in enumerate(value):
            _require_plain(v, f"{where}[{i}]")
    elif type(value) not in _PLAIN:
        raise TypeError(
            f"{where}: {type(value).__name__} cannot be saved in a profile; use plain tensors, "
            f"numbers, strings, lists and dicts (convert with float(), int() or str())"
        )


@dataclass
class DistillResult:
    """Return value from :func:`substill.distill`."""

    student: nn.Module
    profile: TeacherProfile
    history: list[dict]
    best_metric: float | None = None
    final_metric: float | None = None
    teacher_metric: float | None = None
    val_kl_forward: float | None = None
    val_kl_reverse: float | None = None


# -- profile -----------------------------------------------------------


def second_moment_basis(acc) -> tuple[Tensor, Tensor]:
    """Eigenvalues and eigenvectors of a branch's second moment ``E[x x^T]``, by descending value.

    The basis a profile stores: the rank search patches ``x`` itself (``V_k V_k^T x``) and a
    student built from the profile carries ``V^T x`` with no mean term, so the leading
    directions must hold the mean as well as the variance, which the covariance's would not.
    Decomposed in float64 where the accumulator's sums live (the CPU for an Apple GPU), since
    a float32 ``eigh`` returns noise for directions below about 1e-7 of the top eigenvalue;
    returned in float32.
    """
    second = acc.sum_xx / acc.n
    second = 0.5 * (second + second.T)
    eigvals, eigvecs = torch.linalg.eigh(second)
    order = torch.argsort(eigvals, descending=True)
    return eigvals[order].clamp_min(0.0).float(), eigvecs[:, order].float().contiguous()


def _variance_rank(eigvals: Tensor, threshold: float = 0.95) -> int:
    """Fewest leading components (eigenvalues sorted descending) holding ``threshold`` of variance.

    Scale-free: a spectrum on any physical scale gives the same rank. With no variance at all, 1.
    """
    eig = to_float64(eigvals.clamp_min(0))  # on the CPU for an Apple GPU, which has no float64
    total = eig.sum()
    if not total > 0:
        return 1
    cum = torch.cumsum(eig / total, dim=0)
    k = int(torch.searchsorted(cum, cum.new_tensor([threshold])).item()) + 1
    return max(1, min(k, eigvals.numel()))


def profile(
    model: nn.Module,
    dataloader: Iterable,
    *,
    branches: Sequence[BranchSpec] | None = None,
    mode: Mode = "branch",
    rank_tol: float = 0.02,
    token_weighting: WeightMethod = "entropy",
    variance_threshold: float = 0.95,
    max_rank: int | None = None,
    min_rank: int = 1,
    search: Search = "bisect",
    pca_backend: PCABackend = "auto",
    n_calib_batches: int | None = None,
    behavioral_calib_batches: int | None = None,
    device: str | torch.device | None = None,
    accumulator_device: str | torch.device | None = None,
) -> TeacherProfile:
    """Run the F-ASD profile over a calibration dataloader.

    The pipeline:

    1. Resolve branches (autodetect or user-supplied).
    2. Run ``model`` over the loader, accumulating each branch's float64 sums of ``x`` and
       ``x x^T`` (padding left out).
    3. Eigendecompose each branch's second moment ``E[x x^T]``, exactly and in float64:
       ``V`` (all ``C`` columns, by descending eigenvalue) and its eigenvalues. The second
       moment, not the covariance, because the rank search patches ``x`` with ``V_k V_k^T x``
       and a student built from the profile carries ``V^T x``, neither with a mean term, so
       the leading directions must hold the mean as well as the variance.
    4. For each branch, run :func:`choose_behavioral_rank` on a small
       subset of calibration batches to pick a ``k`` whose projection keeps the teacher's
       token-weighted KL within ``rank_tol`` while ``k - 1`` does not: the smallest such ``k``
       when the KL falls with rank, the usual case but not a guarantee. A branch that misses
       ``rank_tol`` even at ``max_rank`` gets ``max_rank`` and a warning.
    5. Pack into a :class:`TeacherProfile`.

    Parameters
    ----------
    rank_tol
        Max acceptable KL between unpatched and patched teacher for a
        branch's chosen ``k``. At least 0.
    token_weighting
        One of ``"uniform"``, ``"entropy"``, ``"disagreement"``,
        ``"completion"``. Applied only to the behavioral-rank scoring
        step; PCA accumulation is always uniform across tokens. The last two need
        inputs ``profile`` doesn't have, so they warn and weight tokens uniformly.
    variance_threshold
        Fraction of variance, in ``(0, 1]``, that ``variance_rank`` holds. ``variance_rank``
        is the fewest eigenvectors of the centered covariance holding that fraction; it is a
        diagnostic, separate from the second-moment basis.
    max_rank
        Cap on the behavioral rank, at least 1. ``None`` means the branch's width.
    pca_backend
        Deprecated and ignored. The profile always decomposes the second moment exactly, in
        float64, from the streamed sums (``"auto"`` and ``"exact"`` are silent; other values
        raise a ``DeprecationWarning``). :class:`substill.StreamingPCA` gives randomized or
        online estimates, of the centered covariance's subspace.
    n_calib_batches
        Max batches to consume from ``dataloader`` for PCA, at least 1. ``None``
        means use all.
    behavioral_calib_batches
        Max batches used for the rank-picking forward passes, at least 1. Smaller
        than ``n_calib_batches`` is fine; default takes up to 8.
    accumulator_device
        Where the float64 sums live while the loader runs, and where each branch's
        eigendecomposition runs. ``None`` (the default) uses the model's input device (the CPU
        for an Apple GPU, which has no float64). Every branch keeps its sums at once, about
        ``8 * C * (C + 1)`` bytes for a branch of width ``C``; Llama-2-7B in branch mode needs
        about 84 GB. ``"cpu"`` keeps them in host memory, at the cost of copying each batch's
        activations there and decomposing on the CPU.

    Raises:
        ValueError: If an option is out of range, or a branch collected no activations
            (its module never ran on the calibration data).
    """
    check_choice("mode", mode, Mode)
    check_choice("search", search, Search)
    check_choice("pca_backend", pca_backend, PCABackend)
    for name, value in (
        ("n_calib_batches", n_calib_batches),
        ("behavioral_calib_batches", behavioral_calib_batches),
        ("max_rank", max_rank),
    ):
        if value is not None and value < 1:
            raise ValueError(f"{name} must be at least 1 (or None); got {value!r}")
    if not 0 < variance_threshold <= 1:
        raise ValueError(f"variance_threshold must be in (0, 1]; got {variance_threshold!r}")
    if not rank_tol >= 0:
        raise ValueError(f"rank_tol must be >= 0; got {rank_tol!r}")
    if token_weighting is not None:
        check_choice("token_weighting", token_weighting, WeightMethod)
    if token_weighting in ("disagreement", "completion"):
        warnings.warn(
            f"profile() can't compute {token_weighting!r} weights (they need student logits or "
            f"prompt lengths); tokens are weighted uniformly.",
            UserWarning,
            stacklevel=2,
        )
    device = resolve_device(model, device)
    with eval_mode(model):  # measuring only: the caller's model keeps its mode
        if pca_backend not in ("auto", "exact"):
            warnings.warn(
                f"profile(pca_backend=...) is deprecated and ignored: profile() computes the "
                f"exact covariance, not {pca_backend!r}. Use substill.StreamingPCA for "
                f"streaming estimates.",
                DeprecationWarning,
                stacklevel=2,
            )
        if branches is None:
            branches = autodetect_branches(model, mode=mode)
        branches = list(branches)

        # Read the loader once. The first batches score the behavioral rank and also open the PCA
        # pass, so a one-shot iterator works and every branch is ranked on the same data.
        max_b = behavioral_calib_batches or min(8, n_calib_batches or 8)
        it = iter(dataloader)
        behavioral_batches = list(itertools.islice(it, max_b))
        if not behavioral_batches:
            raise ValueError("dataloader yielded no batches")
        head = (
            behavioral_batches if n_calib_batches is None else behavioral_batches[:n_calib_batches]
        )
        tail = (
            it
            if n_calib_batches is None
            else itertools.islice(it, max(0, n_calib_batches - len(head)))
        )

        # PCA accumulation pass.
        acc_device = str(device if accumulator_device is None else torch.device(accumulator_device))
        engine = BranchCaptureEngine(model, branches, accumulator_device=acc_device)
        accumulators = engine.run(itertools.chain(head, tail), device=device)
        empty = [
            s.name for s in branches if s.name not in accumulators or not accumulators[s.name].n
        ]
        if empty:
            raise ValueError(
                f"branches {empty} collected no activations: the module never ran on the "
                f"calibration data, the hooked input or output was not a tensor, or every "
                f"token was padding"
            )

        # Optional per-batch token weights for the rank scoring, from one teacher pass.
        weight_list: list[Tensor | None] | None = None
        if token_weighting != "uniform" and token_weighting is not None:
            weight_list = []
            with torch.no_grad():
                for b in behavioral_batches:
                    if token_weighting == "entropy":
                        t_logits = logits_of(run(model, to_device(b, device)))
                        # Raw entropies: the score divides by the pooled sum of weights, so
                        # rescaling each batch to mean 1 would weigh tokens within their batch.
                        weight_list.append(
                            compute_weights(
                                "entropy",
                                teacher_logits=t_logits,
                                device=t_logits.device,
                                normalize=False,
                            )
                        )
                    else:
                        # disagreement / completion need inputs profile() doesn't carry: uniform.
                        weight_list.append(None)

        branch_profiles: list[BranchProfile] = []
        for spec in branches:
            acc = accumulators[spec.name]
            C = acc.num_channels
            eigvals, eigvecs = second_moment_basis(acc)
            # variance_rank stays a statement about variance: it comes from the covariance.
            mean = acc.sum_x / acc.n
            second = acc.sum_xx / acc.n
            cov = second - torch.outer(mean, mean)
            cov_eigvals = torch.linalg.eigvalsh(0.5 * (cov + cov.T))
            var_rank = _variance_rank(cov_eigvals.flip(0), variance_threshold)

            k_ceiling = min(max_rank or C, C)
            chosen_k, kl_curve = choose_behavioral_rank(
                model,
                spec,
                eigvecs.to(device),
                behavioral_batches,
                tol=rank_tol,
                search=search,
                token_weights=weight_list,
                max_rank=k_ceiling,
                min_rank=min_rank,
                device=device,
            )

            branch_profiles.append(
                BranchProfile(
                    name=spec.name,
                    kind=spec.kind,
                    module_path=spec.module_path,
                    principal_components=eigvecs.detach().cpu(),
                    eigenvalues=eigvals.detach().cpu(),
                    behavioral_rank=int(chosen_k),
                    variance_rank=int(var_rank),
                    channels=int(C),
                    kl_curve=list(kl_curve),
                    slice=spec.slice,
                    hook_point=spec.hook_point,
                    calibration_meta={
                        "n_samples": int(acc.n),
                        "pca_backend": "exact",
                        "rank_tol": float(rank_tol),
                        "token_weighting": token_weighting or "uniform",
                    },
                )
            )

        return TeacherProfile(
            branches=branch_profiles,
            meta={
                "n_branches": len(branch_profiles),
                "rank_tol": float(rank_tol),
                "mode": mode,
                "device": str(device),
            },
        )


# -- capture -----------------------------------------------------------


def capture(
    model: nn.Module,
    profile: TeacherProfile,
    *,
    detach: bool = False,
) -> BranchHiddenCapture:
    """Context manager that hooks ``model`` at the profile's branches.

    A branch is captured on the side it was profiled on. A branch that is a slice of a fused
    projection autodetection knows (GPT-2's ``c_attn`` q/k/v) takes its slice from ``model``'s
    own layout, so a narrower student captures its own widths rather than the teacher's. Any
    other slice, such as one from a ``BranchSpec`` you passed to :func:`profile`, is captured
    at its profiled offsets.
    """
    own: dict[str, BranchSpec] = {}
    if any(b.slice is not None for b in profile.branches):
        # A model autodetection doesn't know keeps every slice at its profiled offsets.
        with contextlib.suppress(NotImplementedError):
            mode = profile.meta.get("mode", "branch")
            own = {s.name: s for s in autodetect_branches(model, mode=mode)}
    specs = []
    for b in profile.branches:
        mine = own.get(b.name)
        fused = mine is not None and mine.slice is not None and mine.module_path == b.module_path
        specs.append(
            BranchSpec(
                name=b.name,
                module_path=b.module_path,
                kind=b.kind,  # type: ignore[arg-type]
                slice=mine.slice if b.slice is not None and fused else b.slice,
                hook_point=b.hook_point,  # type: ignore[arg-type]
            )
        )
    return BranchHiddenCapture(model, specs, detach=detach)


__all__ = [
    "BranchProfile",
    "TeacherProfile",
    "DistillResult",
    "profile",
    "capture",
]

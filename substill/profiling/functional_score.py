"""Function-aware (Fisher-weighted) directional scoring.

Existing behavioral-rank selection (:mod:`substill.profiling.behavioral_rank`)
picks the smallest k such that patching the branch's activation onto
``V[:, :k] V[:, :k]^T`` keeps the teacher's output KL within tolerance.
That is *function-aware in spirit* — it asks "does the teacher still produce
the right logits if we project this branch onto the top-k directions?" —
but it is coarse: it scores *the rank choice*, not *individual directions*.

This module supplies the missing per-direction score::

    q_{e,i} = λ_{e,i} · E_x[ (u_{e,i}^T g_e(x))² ]

where ``λ_{e,i}`` is the profile's eigenvalue for the i-th direction ``u_{e,i}`` on edge
``e``, and ``g_e(x) = ∂L_T(x)/∂h_e`` is the teacher-loss gradient at the branch's hidden
state. The expectation is over a held-out calibration set with the teacher in eval mode.

``λ_i`` has to be the second moment ``E[(u_i^T h)²]`` along ``u_i`` (variance plus squared
mean), which is what :func:`substill.profile` stores: the student keeps ``V^T h`` with no mean
term, so dropping ``u_i`` loses all of ``(u_i^T h) u_i``, mean included. With a
centered-covariance eigenvalue a constant direction would get ``λ = 0``, so ``q = 0``,
however much the output depends on it.

Why this score:
  - λ alone (energy) ignores task relevance. A direction with high energy that the
    teacher's output doesn't depend on can be safely dropped.
  - The gradient alone reflects task sensitivity but not how much the
    direction is *used* by typical inputs.
  - ``E[(u^T g)²]`` is the diagonal, in the eigenbasis, of the *empirical* Fisher: the
    second moment of the loss gradient at the data's own labels, not the Fisher information
    under the model's predictive distribution. ``λ · E[(u^T g)²]`` is then a saliency in the
    spirit of Optimal Brain Damage (LeCun et al., 1990; Hassibi & Stork, 1992): with the
    empirical Fisher standing in for the Hessian, the first-order term taken to average out,
    and the activation and gradient along ``u`` taken as independent, ``q / 2`` approximates
    the loss increase from removing ``u``, to second order.

The allocator (:mod:`substill.compression.rank_allocator`) consumes ``q`` to
choose ranks under a global parameter budget.

Usage::

    from substill.profiling.functional_score import score_directions

    scores = score_directions(
        teacher,
        profile,           # already-collected TeacherProfile with PCs + eigenvalues
        calib_loader,
    )
    # scores: dict[branch_name] -> Tensor of shape (k_max,)
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor

from ..util.batches import IGNORE_INDEX, labels_of, logits_of, run, shift_ce, to_device
from ..util.device import accum_device, eval_mode, resolve_device


@dataclass
class DirectionScores:
    """Per-direction Fisher-weighted scores for one branch.

    ``q[i]`` corresponds to ``profile.principal_components[:, i]``. The
    eigenvalues and squared-gradient inner-products are reported separately
    for diagnostic plotting.
    """

    branch_name: str
    eigenvalues: Tensor  # (k_max,) λ_i
    grad_inner_sq: Tensor  # (k_max,) E_x[(u_i^T g_e(x))²]
    q: Tensor  # (k_max,) λ_i · E[(u_i^T g_e)²]

    def topk(self, k: int) -> Tensor:
        """Indices (into the original eigenvector ordering) of the top-k by q."""
        return torch.argsort(self.q, descending=True)[:k]


class _GradHook:
    """Capture ``∂L/∂h`` for one branch from the same forward and backward pass.

    ``h`` is the branch's hidden state on the side it was profiled on: the module's output,
    or for an ``"input"`` branch the input the module reads. The gradient is read from a
    tensor hook, then sliced to the branch's columns.
    """

    def __init__(
        self, branch_name: str, slice_: tuple[int, int] | None, hook_point: str = "output"
    ):
        self.branch_name = branch_name
        self.slice_ = slice_
        self.hook_point = hook_point
        self.captured_grad: Tensor | None = None
        self.watched: Tensor | None = None  # the tensor hooked in the last forward pass
        self._hook = None

    @staticmethod
    def _tracked(t: Tensor) -> Tensor:
        """``t``, or for a frozen teacher a copy of it that starts the autograd graph here.

        A copy, not ``t.requires_grad_()``: a leaf that requires grad can't take the in-place
        ops some models apply downstream.
        """
        if t.requires_grad or not t.is_floating_point():
            return t
        return t.detach().requires_grad_().clone()

    def _watch(self, t) -> None:
        # The hook goes on the whole tensor: a slice of it is a fresh view that nothing
        # downstream reads, so a hook on the slice would never fire.
        if isinstance(t, Tensor) and t.requires_grad:
            sl = self.slice_

            def grad_cb(g):
                self.captured_grad = (g if sl is None else g[..., sl[0] : sl[1]]).detach()

            t.register_hook(grad_cb)
            self.watched = t

    def install(self, module: nn.Module):
        if self.hook_point == "input":

            def pre(mod, args):
                if not args or not isinstance(args[0], Tensor):
                    return None
                # The module reads its own view of the input, so the gradient caught is the
                # one through this module, even when other modules read the same tensor.
                x = args[0]
                x = x.view_as(x) if x.requires_grad else self._tracked(x)
                self._watch(x)
                return (x, *args[1:])

            self._hook = module.register_forward_pre_hook(pre)
        else:

            def fwd(mod, inputs, output):
                if isinstance(output, tuple):
                    if output and isinstance(output[0], Tensor):
                        output = (self._tracked(output[0]), *output[1:])
                    self._watch(output[0] if output else None)
                    return output
                if isinstance(output, Tensor):
                    output = self._tracked(output)
                self._watch(output)
                return output

            self._hook = module.register_forward_hook(fwd)

    def remove(self):
        if self._hook is not None:
            self._hook.remove()


@torch.enable_grad()
def score_directions(
    teacher: nn.Module,
    profile,
    calib_batches: Iterable,
    *,
    device: str | torch.device | None = None,
    loss_fn: str = "ce",
    max_rank: int | None = None,
) -> dict[str, DirectionScores]:
    """Compute per-direction Fisher-weighted scores for every branch in ``profile``.

    For each branch ``e`` with eigenvectors ``U_e ∈ R^{C_e × C_e}`` and eigenvalues
    ``λ_e``, we run the teacher with grad enabled, capture the gradient of the
    next-token CE loss w.r.t. the branch's sliced activation (the module's output, or the
    input it reads for a branch with ``hook_point="input"``, the space its eigenvectors
    live in), project the gradient onto each eigenvector, square, and average over
    tokens / batches.

    Parameters
    ----------
    teacher
        The model to score. Its parameters are left alone: their ``requires_grad`` flags and
        any ``.grad`` they hold are unchanged, and no parameter gradient is computed, since the
        loss is differentiated with respect to the branch activations only. When no
        parameter requires grad, the first branch activation reached is replaced by a copy
        that does, so the graph starts there.
    profile
        :class:`TeacherProfile` with principal components and eigenvalues; the eigenvalues
        must be second moments along each component (see the module docstring), as
        :func:`substill.profile` makes them.
    calib_batches
        Iterable of token batches.
    loss_fn
        ``"ce"`` for next-token cross-entropy (default; standard for language
        modelling). Other choices not yet implemented.
    max_rank
        Cap on directions scored per branch. Defaults to all eigenvectors.

    Returns:
    -------
    dict[branch_name -> DirectionScores]
    """
    device = resolve_device(teacher, device)
    with eval_mode(teacher):  # no dropout while scoring; the caller's mode is restored
        # Parameters are left as they are. The gradient is taken with respect to the branch
        # activations only (torch.autograd.grad), so no parameter gradient is computed or
        # stored; for a frozen teacher the hooks start the graph at the first branch.

        # Install hooks on all branches.
        hooks: dict[str, _GradHook] = {}
        for b in profile.branches:
            h = _GradHook(b.name, b.slice, getattr(b, "hook_point", "output"))
            h.install(teacher.get_submodule(b.module_path))
            hooks[b.name] = h

        # Pre-allocate accumulators for sum of squared grad-inner-products,
        # per branch, per direction.
        accumulators: dict[str, Tensor] = {}
        counts: dict[str, int] = {}
        for b in profile.branches:
            k = int(b.principal_components.shape[1])
            if max_rank is not None:
                k = min(k, max_rank)
            accumulators[b.name] = torch.zeros(k, dtype=torch.float64)
            counts[b.name] = 0

        try:
            for batch in calib_batches:
                batch = to_device(batch, device)

                # The forward runs with grad enabled, so each branch's hooked tensor is in
                # the graph and backward on the loss fills its gradient hook.

                # Reset captured grads for this batch.
                for h in hooks.values():
                    h.captured_grad = h.watched = None

                # Next-token CE against the batch's own targets (labels, else input_ids with padding
                # ignored), the same targets the training loss uses.
                if loss_fn != "ce":
                    raise NotImplementedError(f"loss_fn={loss_fn!r} not supported yet")
                labels = labels_of(batch)
                if labels is None:
                    raise TypeError(f"batch holds no token ids or labels: {type(batch).__name__}")
                # The gradient of the loss summed, not averaged, over tokens, so E[(u^T g)^2]
                # does not shrink with the batch's token count: that of the mean, times the
                # token count. (Scaling the loss itself instead gives a wrong gradient on an
                # Apple GPU under torch 2.2.) A token's activation feeds its own prediction
                # and, in a causal model, every later one, so its gradient carries all those
                # losses.
                tokens = int((labels[..., 1:] != IGNORE_INDEX).sum())
                ce = shift_ce(logits_of(run(teacher, batch)), labels)

                # Gradients reach the hooked activations only; the tensor hooks record them.
                watched = {
                    id(h.watched): h.watched for h in hooks.values() if h.watched is not None
                }
                if watched and ce.requires_grad:
                    torch.autograd.grad(ce, list(watched.values()), allow_unused=True)

                # Project per-branch grad onto its eigenvectors.
                for b in profile.branches:
                    h = hooks[b.name]
                    if h.captured_grad is None:
                        continue
                    # Moved, then widened: an Apple GPU has no float64.
                    g = h.captured_grad.to(accum_device(h.captured_grad.device)).double() * tokens
                    U = b.principal_components.to(device=g.device, dtype=g.dtype)  # (C, C)
                    k = accumulators[b.name].shape[0]
                    Uk = U[:, :k]  # (C, k)
                    # g shape (..., C). Project: (..., k) = g @ Uk.
                    proj = g @ Uk
                    # Sum over all leading dims of squared projection.
                    sq = proj.pow(2).reshape(-1, k).sum(dim=0)  # (k,)
                    accumulators[b.name] = accumulators[b.name] + sq.cpu()
                    counts[b.name] += int(proj.reshape(-1, k).shape[0])
        finally:
            for h in hooks.values():
                h.remove()

        # Build DirectionScores per branch.
        out_scores: dict[str, DirectionScores] = {}
        for b in profile.branches:
            k = accumulators[b.name].shape[0]
            eigvals = b.eigenvalues
            if eigvals is None:
                eigvals = torch.ones(k, dtype=torch.float64)
            else:
                eigvals = eigvals[:k].to(dtype=torch.float64)
            n = max(1, counts[b.name])
            grad_inner_sq = accumulators[b.name] / n
            q = eigvals.cpu() * grad_inner_sq
            out_scores[b.name] = DirectionScores(
                branch_name=b.name,
                eigenvalues=eigvals.cpu(),
                grad_inner_sq=grad_inner_sq.cpu(),
                q=q.cpu(),
            )

        return out_scores


__all__ = ["DirectionScores", "score_directions"]

"""Choose coupled MLP rows and columns by the error after an anchored writer refit.

Exchange gains use a Schur complement for each drop/add pair. A batch of individually
good swaps can interact badly, so its joint objective is always checked after solving.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from ..util.device import accum_device
from .mlp_width import energy_units


@dataclass(frozen=True)
class NeuronSelection:
    """An ascending index set and the corresponding writer for ``narrow_mlp``.

    Objectives use the unnormalized input Gram, fixed penalties and the returned
    weight precision. The first entry is the initial refit. Each subsequent
    entry is an accepted joint refit. Calibration improvement is not a test guarantee.
    """

    units: Tensor
    writer: Tensor
    objectives: tuple[float, ...]
    swaps: tuple[int, ...]


def _pair_gains(
    k: Tensor, c: Tensor, penalty: Tensor, kept: Tensor, out: Tensor, u: Tensor, h: Tensor
) -> Tensor:
    """Predicted reduction in minimized loss, rows dropped and columns added."""
    # H is the inverse on the current support. Removing i costs ||u_i||²/H_ii
    # less its prior penalty. Releasing i also changes every candidate's residual.
    cross = k[kept[:, None], out[None, :]]
    a = h @ cross
    r = c[out] - cross.T @ u
    d = k.diagonal()[out] - (cross * a).sum(0)
    inv_diag = h.diagonal().reciprocal()[:, None]
    beta = a * inv_diag
    den = d[None, :] + beta * a
    if not torch.isfinite(den).all() or (den <= 0).any():
        raise ValueError("non-positive conditional variance, check Gram or increase ridge")
    norm = u.square().sum(1, keepdim=True)
    num = r.square().sum(1)[None, :] + 2 * beta * (u @ r.T) + beta.square() * norm
    return num / den - penalty[out][None, :] - (norm * inv_diag - penalty[kept][:, None])


BLOCKS = 64  # "greedy" drops units in this many blocks


def _eliminate(k: Tensor, w: Tensor, penalty: Tensor, keep: int, step: int) -> Tensor:
    """Drop units ``step`` at a time, each block the cheapest to lose given the units left.

    Starting from every unit, where the refit is ``w`` itself, the cost of losing unit j with
    the rest refitted is ``||u_j||^2 / H_jj`` (``H`` the inverse of ``k`` on the units left).
    Unlike one ranking from full support, the costs are updated after every block, so two
    units that carry the same signal are not both dropped as each other's backup.
    """
    left = torch.arange(len(k), device=k.device)
    h = torch.cholesky_inverse(torch.linalg.cholesky(k))
    u = w.clone()
    while len(left) > keep:
        cost = u.square().sum(1) / h.diagonal() - penalty[left]
        drop = cost.topk(min(step, len(left) - keep), largest=False).indices
        stay = torch.ones(len(left), dtype=torch.bool, device=k.device)
        stay[drop] = False
        cross = h[stay][:, drop]
        x = torch.linalg.solve(h[drop][:, drop], torch.cat([cross.T, u[drop]], 1))
        h = h[stay][:, stay] - cross @ x[:, : int(stay.sum())]
        u = u[stay] - cross @ x[:, int(stay.sum()) :]
        left = left[stay]
    return left


def _propose(
    k: Tensor,
    c: Tensor,
    penalty: Tensor,
    kept: Tensor,
    out: Tensor,
    u: Tensor,
    chol: Tensor,
    limit: int,
    tile: int = 1024,
) -> tuple[Tensor, Tensor]:
    """Disjoint proposals, always including a globally best single exchange."""
    # Keep only a short list per tile. No temporary gain array needs to have
    # more than tile columns, even for MLPs with tens of thousands of units.
    h = torch.cholesky_inverse(chol)
    cols = len(out)
    pool = min(len(kept) * cols, max(256, 32 * limit))
    scores, indices = [], []
    for start in range(0, cols, tile):
        block = out[start : start + tile]
        gain = _pair_gains(k, c, penalty, kept, block, u, h)
        values, ids = gain.flatten().topk(min(gain.numel(), pool))
        scores.append(values)
        indices.append((ids // len(block)) * cols + start + ids % len(block))
    values, order = torch.cat(scores).topk(pool)
    ids = torch.cat(indices)[order]
    pairs = []
    used_i, used_j = set(), set()
    for flat in ids[values > 0].tolist():
        i, j = divmod(flat, cols)
        if i in used_i or j in used_j:
            continue
        pairs.append((i, j))
        used_i.add(i)
        used_j.add(j)
        if len(pairs) >= limit:
            break
    indices = torch.tensor(pairs, dtype=torch.long, device=k.device).reshape(-1, 2)
    return indices[:, 0], indices[:, 1]


@torch.no_grad()
def exchange_units(
    gram: Tensor,
    writer: Tensor,
    keep: int,
    *,
    ridge: float = 0.01,
    damping: Literal["fixed", "channel", "shrinkage"] = "shrinkage",
    initial: Literal["energy", "obs", "greedy"] = "greedy",
    sensitivity: Tensor | None = None,
    rounds: int = 3,
    batch: int = 64,
) -> NeuronSelection:
    """Choose ``keep`` units of an MLP by the error left after refitting its writer.

    The initial selection (``initial``) is refitted jointly. Each of up to ``rounds`` rounds
    then proposes up to ``batch`` disjoint drop/add exchanges, each predicted by a Schur
    complement to lower the objective on its own, applies them all at once and refits. If the
    joint objective does not fall, the batch is halved, keeping the exchanges with the largest
    predicted gains, and tried again. A round in which no batch lowers it, down to the single
    best exchange, or in which no exchange is predicted to help, ends the search. The
    exchanges in an accepted batch are judged together, never one by one.

    The defaults (``initial="greedy"``, ``damping="shrinkage"``, ``ridge=0.01``, ``rounds=3``)
    are the setting measured in ``experiments/exchange``: halving every MLP with no training,
    SmolVLA's actions end 32-45% closer to the full policy's than with :func:`energy_units`
    and :func:`refit_writer`, and five vision models keep 0.8 points more ImageNetV2 top-1 on
    average. As far as measured the gain is in the start only: after the same distillation,
    the start from the earlier default (``initial="obs"`` with the same exchanges) ended level
    with the energy start on SmolVLA, and the start from these defaults was not trained. For
    language models, use :func:`energy_units` and :func:`refit_writer`.

    Args:
        gram: Finite, symmetric positive semidefinite Gram of the writer inputs.
        writer: Original real floating point matrix with output features in rows.
        keep: Number of neurons to retain, from 1 through the input width.
        ridge: Strictly positive regularization relative to input energy.
        damping: "fixed" freezes the baseline's ridge throughout search. "channel"
            scales the penalty of each neuron by its own second moment, making
            selection invariant to nonzero unit rescalings in exact arithmetic.
            "shrinkage" also charges that penalty on omitted channels, equivalent
            to adding ridge times the diagonal to the empirical input moment.
        initial: "energy" uses the diagonal score. "obs" ranks by the cost of
            deleting one channel with all other channels free to compensate.
            Use "obs" with rounds=0 for a single ranking and joint refit.
            "greedy" drops units in 64 blocks, updating every cost after each,
            so units that back each other up are not dropped together.
            The fixed penalty scale always comes from the energy support.
        sensitivity: Optional nonnegative output weights for squared error and
            the matching prior, e.g. from OutputSensitivity. These affect the
            support but cancel in the optimal refit for positive weights. At
            zero weight the ordinary fit is used to break the degeneracy.
        rounds: Maximum accepted batches. Zero returns the initial refit: with
            ``damping="fixed", initial="energy"`` that is the energy refit itself.
        batch: Maximum proposals per solve. One gives exact best-pair search.

    Returns:
        Indices on the Gram device and a fitted writer on the original device.
        Pass both to ``narrow_mlp`` together. The original tensors are unchanged.

    Notes:
        Uses dense FP64 solves, with quadratic storage and cubic worst-case time
        per solve for proportional widths. Apply one layer at a time. Exact ties
        may be ordered differently by different backends.
    """
    if writer.ndim != 2 or not writer.is_floating_point() or writer.numel() == 0:
        raise ValueError("writer must be a nonempty floating point matrix")
    n = writer.shape[1]
    if gram.shape != (n, n) or not gram.is_floating_point():
        raise ValueError("gram must be a square floating point input moment")
    if type(keep) is not int or not 1 <= keep <= n:
        raise ValueError("invalid keep")
    if type(rounds) is not int or rounds < 0 or type(batch) is not int or batch < 1:
        raise ValueError("rounds must be nonnegative and batch positive integers")
    if not math.isfinite(ridge) or ridge <= 0 or damping not in ("fixed", "channel", "shrinkage"):
        raise ValueError("use a positive finite ridge and a known damping mode")
    if initial not in ("energy", "obs", "greedy"):
        raise ValueError("unknown initial ranking")
    dev = accum_device(gram.device)
    g = gram.to(device=dev, dtype=torch.float64)
    w = writer.to(device=dev, dtype=torch.float64).T
    if not torch.isfinite(g).all() or not torch.isfinite(w).all():
        raise ValueError("nonfinite observation or weight")
    # Rounding in a float32 a.T @ a scales with the two units' energies, not with the entry,
    # so a pair that nearly cancels can differ from its mirror by far more than its own size.
    size = g.diagonal().clamp_min(0).sqrt()
    if (g.diagonal() < 0).any() or ((g - g.T).abs() > 1e-4 * size[:, None] * size).any():
        raise ValueError("expected a symmetric Gram with nonnegative diagonal")
    g = 0.5 * (g + g.T)
    if sensitivity is None:
        root = w.new_ones(())
    else:
        if sensitivity.shape != (writer.shape[0],) or not sensitivity.is_floating_point():
            raise ValueError("expected a floating point vector of output sensitivities")
        weights = sensitivity.to(w)
        if not weights.isfinite().all() or (weights < 0).any() or not weights.any():
            raise ValueError("sensitivity must be finite, nonnegative and not all zero")
        root = weights.sqrt()
    kept = energy_units(g, (w * root).T, keep)
    if keep == n or not g.any():
        return NeuronSelection(
            kept.to(gram.device), writer[:, kept.to(writer.device)].clone(), (0.0,), ()
        )
    diag = g.diagonal()
    scale = diag[kept].mean()
    if scale == 0:
        scale = diag.mean()
    if scale <= 0:
        raise ValueError("nonzero Gram with zero diagonal")
    lam = ridge * (torch.where(diag > 0, diag, scale) if damping != "fixed" else scale.expand(n))
    k = g.clone()
    k.diagonal().add_(lam)
    c = k @ w
    shrink = damping == "shrinkage"
    # A dead input gets a positive diagonal only for the solve. Charging
    # for its omission could otherwise promote an arbitrarily large dead weight.
    penalty = lam * (w * root).square().sum(1)
    if shrink:
        penalty = penalty.masked_fill(diag > 0, 0)
    if initial == "obs":
        # Cost of dropping each row from full support, where the exact writer
        # equals the original. These scores are marginal, not joint costs.
        full_diag = torch.cholesky_inverse(torch.linalg.cholesky(k)).diagonal()
        cost = (w * root).square().sum(1) / full_diag - penalty
        cost.masked_fill_(diag == 0, 0)
        kept = cost.topk(keep).indices.sort().values
        del full_diag
    elif initial == "greedy":
        kept = _eliminate(k, w * root, penalty, keep, -(-(n - keep) // BLOCKS))
    shrink_lam = ridge * diag
    weighted_c = c * root if sensitivity is not None else c

    def solve(s: Tensor):
        chol = torch.linalg.cholesky(k[s[:, None], s[None, :]])
        u = torch.cholesky_solve(c[s], chol)
        rounded = u.to(writer.dtype).double()
        error = w.clone()
        error[s] -= rounded
        error *= root
        # A prior on kept columns and a shrunk full Gram give the same writer
        # for a fixed set, but rank different sets differently.
        value = ((g @ error) * error).sum()
        if shrink:
            value += (shrink_lam[:, None] * error.square()).sum()
        else:
            value += (lam[s, None] * error[s].square()).sum()
        if not value.isfinite():
            raise ValueError("nonfinite fit at requested precision")
        return float(value), u, chol, rounded

    value, u, chol, rounded = solve(kept)
    history = [value]
    accepted = []
    for _ in range(rounds):
        outside = torch.ones(n, device=dev, dtype=torch.bool)
        outside[kept] = False
        out = outside.nonzero().flatten()
        drop, add = _propose(
            k, weighted_c, penalty, kept, out, u * root, chol, min(batch, keep, n - keep)
        )
        count = len(drop)
        while count:
            s = kept.clone()
            s[drop[:count]] = out[add[:count]]
            s = s.sort().values
            proposal = solve(s)
            if proposal[0] < history[-1]:
                value, u, chol, rounded = proposal
                kept = s
                history.append(value)
                accepted.append(count)
                break
            count //= 2
        if not count:
            break
    return NeuronSelection(
        kept.to(gram.device), rounded.T.contiguous().to(writer), tuple(history), tuple(accepted)
    )

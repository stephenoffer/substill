"""Causal vocabulary corrections with exact full-softmax distillation.

Each prefix token acts as an output coordinate. Repeated IDs contribute
features to one slot, including signed continuation and repetition evidence.
Intended as a short-context reference. Inputs are unpadded single documents.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from ..util.device import to_float64


def preserve_prefix_mass(log_base: Tensor, mask: Tensor, shift: Tensor) -> Tensor:
    """Redistribute only the probability mass already on the active IDs.

    Requires a nonempty set of distinct, positive-probability IDs per row.
    The log normalizer of the full vocabulary then stays exactly unchanged
    in real arithmetic. This also preserves every non-prefix probability.
    """
    if (
        not (log_base.shape == mask.shape == shift.shape)
        or not mask.ndim
        or mask.dtype != torch.bool
        or not mask.any(-1).all()
        or not all(
            x.is_floating_point() and torch.isfinite(x[mask]).all() for x in (log_base, shift)
        )
    ):
        raise ValueError("expected a nonempty finite support per row")
    q = log_base.masked_fill(~mask, -torch.inf)
    b = shift.masked_fill(~mask, 0)
    norm = torch.logsumexp(q + b, -1, keepdim=True) - torch.logsumexp(q, -1, keepdim=True)
    return (b - norm).masked_fill(~mask, 0)


def set_prefix_mass(log_base: Tensor, mask: Tensor, shift: Tensor, logit_mass: Tensor) -> Tensor:
    """Redistribute within the active IDs by ``shift`` and set their total mass.

    The active set receives probability ``sigmoid(logit_mass)`` per row and, within it,
    the distribution proportional to ``q * exp(shift)``. Every outside probability is
    scaled by the same factor, so the outside conditional is unchanged. The result is a
    sparse logit shift on the active IDs, like ``preserve_prefix_mass``, which is the
    special case that keeps the current mass. Each row's active base mass must be below one.
    """
    if logit_mass.shape != log_base.shape[:-1] or not torch.isfinite(logit_mass).all():
        raise ValueError("expected one finite target logit per row")
    b = preserve_prefix_mass(log_base, mask, shift)
    log_m = torch.logsumexp(log_base.masked_fill(~mask, -torch.inf), -1)
    if not (log_m < 0).all():
        raise ValueError("the active set already holds all probability in some row")
    current = log_m - torch.log(-torch.expm1(log_m))
    return (b + (logit_mass - current)[..., None]).masked_fill(~mask, 0)


@dataclass(frozen=True)
class PrefixDesign:
    """Features and base probability on the unique token IDs in every prefix."""

    ids: Tensor
    mask: Tensor
    features: Tensor
    log_base: Tensor
    similarities: Tensor
    first: Tensor

    def correction(self, coefficients: Tensor, *, preserve_mass: bool = False) -> Tensor:
        """Produce one signed logit shift per active ID."""
        if coefficients.shape != self.features.shape[-1:]:
            raise ValueError("coefficient length does not match features")
        b = (self.features @ coefficients.to(self.features)).masked_fill(~self.mask, 0.0)
        return preserve_prefix_mass(self.log_base, self.mask, b) if preserve_mass else b

    def apply(self, logits: Tensor, coefficients: Tensor, *, preserve_mass: bool = False) -> Tensor:
        """Return corrected logits. Keep the standard softmax and sampling code."""
        if logits.ndim != 3 or logits.shape[:2] != self.ids.shape[:2]:
            raise ValueError("expected matching batched logits")
        b = self.correction(coefficients, preserve_mass=preserve_mass)
        return logits.scatter_add(-1, self.ids, b.to(logits))


def prefix_design(tokens: Tensor, states: Tensor, logits: Tensor) -> PrefixDesign:
    """Route past payloads to vocabulary entries with causal suffix matches.

    states[:,i] and logits[:,i] must depend only on tokens through i.
    The payload at j uses the key state j-1, never state j+1. The first
    occurrence slot is inactive before its token appears. Costs O(B T²)
    auxiliary storage for a fixed feature count, excluding base logits.
    """
    if (
        tokens.ndim != 2
        or tokens.dtype != torch.long
        or not tokens.numel()
        or states.ndim != 3
        or logits.ndim != 3
        or states.shape[:2] != tokens.shape
        or logits.shape[:2] != tokens.shape
        or not states.is_floating_point()
        or not logits.is_floating_point()
        or states.device != tokens.device
        or logits.device != tokens.device
        or tokens.min() < 0
        or tokens.max() >= logits.size(-1)
    ):
        raise ValueError("expected aligned token IDs, causal states and logits")
    B, T = tokens.shape
    d = torch.float64 if logits.dtype == torch.float64 else torch.float32
    pos = torch.arange(T, device=tokens.device)
    lag = pos[:, None] - pos[None, :]
    valid = lag.ge(0).expand(B, -1, -1)
    ids = tokens[:, None, :].expand(-1, T, -1)
    equal = tokens[:, :, None].eq(ids)
    first = equal.to(torch.int32).argmax(-1)
    slots = first[:, None, :].expand_as(ids)
    mask = valid & first[:, None, :].eq(pos)
    base = logits.to(d).log_softmax(-1).gather(-1, ids)
    unit = F.normalize(states.to(d), dim=-1)
    sim = (unit @ unit.mT).roll(1, -1)
    sim = sim.masked_fill(~valid | (pos == 0), -torch.inf)

    matched = valid.clone()
    suffix = []
    for n in range(1, 5):
        matched = matched & (pos >= n) & equal.roll((n - 1, n), (1, 2))
        suffix.append(matched)
    before = torch.diagonal(base, offset=1, dim1=1, dim2=2)
    novelty = F.pad((-before / 10).clamp(0, 3), (1, 0), value=1.0)
    feats = _features(base, mask, slots, lag, valid, sim, novelty, suffix)
    return PrefixDesign(ids, mask, feats, base, sim, first)


def _features(base, mask, slots, lag, valid, sim, novelty, matched_suffix):
    d = base.dtype
    surprise = (-base / 10).clamp(0, 3)

    def add(x):
        return torch.zeros_like(base).scatter_add(-1, slots, x.to(d) * valid)

    def best(x):
        return torch.zeros_like(base).scatter_reduce(
            -1, slots, x.to(d).masked_fill(~valid, 0.0), reduce="amax", include_self=True
        )

    counts = add(valid).log1p()
    recent = best(torch.exp(-lag.clamp_min(0).to(d) / 8).expand_as(base))
    repeat = add(lag.eq(0).expand_as(base))
    hits = [add(same).log1p() for same in matched_suffix]
    strongest = best(sim)
    unusual = best(novelty[:, None, :].expand_as(base))
    feats = torch.stack(
        [
            mask.to(d),
            counts,
            recent,
            repeat,
            *hits,
            surprise,
            counts * surprise,
            recent * surprise,
            repeat * surprise,
            hits[0] * surprise,
            hits[1] * surprise,
            hits[2] * surprise,
            strongest,
            strongest.square(),
            strongest * surprise,
            strongest * hits[0],
            unusual,
            unusual * surprise,
            unusual * strongest,
            unusual * hits[0],
        ],
        -1,
    )
    return feats.masked_fill(~mask[..., None], 0.0)


def sparse_gain(base: Tensor, target: Tensor, shift: Tensor) -> Tensor:
    """Exact per-row gain when omitted coordinates have zero shift.

    Supply probabilities for distinct edited IDs. Mask padding with zeros.
    The target can be a soft teacher or a one-hot next-token label. Inputs
    must be finite and have at least one dimension. The gain is float64, on
    the CPU for inputs on an Apple GPU, which has no float64.
    """
    if not (base.shape == target.shape == shift.shape and base.numel() and base.ndim):
        raise ValueError("expected aligned nonempty arrays")
    if not all(x.is_floating_point() and torch.isfinite(x).all() for x in (base, target, shift)):
        raise ValueError("inputs must be finite floating point")
    q, p, b = (to_float64(x) for x in (base, target, shift))
    if any((x < 0).any() or (x.sum(-1) > 1 + 1e-5).any() for x in (q, p)):
        raise ValueError("invalid probabilities or duplicated IDs")
    log_other = (1 - q.sum(-1)).clamp_min(0).log()
    logz = torch.logaddexp(log_other, torch.logsumexp(q.log() + b, -1))
    return (p * b).sum(-1) - logz


@torch.no_grad()
def fit_prefix(
    features: Tensor,
    base: Tensor,
    target: Tensor,
    *,
    ridge: float = 2e-5,
    steps: int = 18,
    tol: float = 1e-8,
    preserve_mass: bool = False,
) -> Tensor:
    """Minimize full teacher KL plus a ridge on a frozen, causal design.

    The last axis of base represents unique active IDs. The remaining
    vocabulary is an unchanged aggregate. Uses the exact categorical
    covariance and a backtracking Newton solve in double precision.
    With preserve_mass, solve the conditional problem weighted by target
    subset probability and use the same switch when applying the shifts.
    The coefficients are float64, on the CPU for inputs on an Apple GPU;
    applying them moves them to the design's device and dtype.
    """
    if (
        features.shape[:-1] != base.shape
        or not features.size(-1)
        or not features.is_floating_point()
        or not torch.isfinite(features).all()
        or not math.isfinite(ridge)
        or ridge <= 0
        or steps < 1
        or not math.isfinite(tol)
        or tol <= 0
    ):
        raise ValueError("invalid design or optimization settings")
    sparse_gain(base, target, torch.zeros_like(base))
    X = to_float64(features).reshape(-1, base.size(-1), features.size(-1))
    q = to_float64(base).reshape(-1, base.size(-1))
    p = to_float64(target).reshape_as(q)
    n = len(X)
    log_q = q.log()
    log_other = (1 - q.sum(1)).clamp_min(0).log()
    if ((q == 0) & (p > 0)).any():
        raise ValueError("targets must have support under the base model")
    if preserve_mass:
        if (q.sum(1) == 0).any():
            raise ValueError("empty base support")
        log_q = log_q - torch.logsumexp(log_q, 1, keepdim=True)
        log_other.fill_(-torch.inf)
        mass = p.sum(1)
    else:
        mass = q.new_ones(n)
    theta = X.new_zeros(X.size(-1))

    def cost(t):
        delta = X @ t
        lz = torch.logaddexp(log_other, torch.logsumexp(log_q + delta, 1))
        return (mass * lz - (p * delta).sum(1)).mean() + 0.5 * ridge * t.square().sum()

    for done in range(steps + 1):
        z = log_q + X @ theta
        lz = torch.logaddexp(log_other, torch.logsumexp(z, 1))
        r = (z - lz[:, None]).exp()
        weighted = r * mass[:, None]
        g = ((weighted - p).flatten() @ X.flatten(0, 1)) / n + ridge * theta
        if g.abs().max() <= tol:
            break
        if done == steps:
            warnings.warn(
                f"fit_prefix stopped after {steps} Newton steps with gradient "
                f"{float(g.abs().max()):.3g} above tol={tol:g}",
                RuntimeWarning,
                stacklevel=2,
            )
            break
        mean = (r[:, None, :] @ X).squeeze(1) * mass.sqrt()[:, None]
        A = (weighted.sqrt()[..., None] * X).flatten(0, 1)
        h = (A.T @ A - mean.T @ mean) / n
        h.diagonal().add_(ridge)
        step = torch.linalg.solve(h, g)
        value = cost(theta)
        for k in range(24):
            scale = 0.5**k
            candidate = theta - scale * step
            if cost(candidate) <= value - 1e-4 * scale * (g @ step):
                theta = candidate
                break
        else:
            raise RuntimeError("Newton line search did not descend")
    if not torch.isfinite(theta).all():
        raise RuntimeError("failed to fit finite coefficients")
    return theta


def prefix_step(
    tokens: Tensor,
    states: Tensor,
    logits: Tensor,
    observed_logp: Tensor,
    coefficients: Tensor,
    *,
    preserve_mass: bool = False,
) -> Tensor:
    """Correct next-token logits without a full prefix-by-prefix feature table.

    tokens[B,T], causal final states[B,T,D] and base logits[B,V] refer to
    one unpadded prefix per batch row. observed_logp[B,T-1] holds the base
    log probabilities of tokens[:,1:] at the preceding positions. Retain
    only this scalar per old position in addition to the hidden states.
    Sorting uses O(T log T) work with O(T) slots per row.
    """
    if (
        tokens.ndim != 2
        or not tokens.numel()
        or tokens.dtype != torch.long
        or states.ndim != 3
        or states.shape[:2] != tokens.shape
        or logits.ndim != 2
        or logits.size(0) != len(tokens)
        or observed_logp.shape != tokens[:, 1:].shape
        or any(
            x.device != tokens.device or not x.is_floating_point()
            for x in (states, logits, observed_logp)
        )
        or tokens.min() < 0
        or tokens.max() >= logits.size(-1)
    ):
        raise ValueError("invalid prefix-step inputs")
    B, T = tokens.shape
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    pos = torch.arange(T, device=tokens.device)
    # In sorted order, propagate the first index of each equal-ID run.
    keys, ix = tokens.sort(stable=True)
    start = F.pad(keys[:, 1:] != keys[:, :-1], (1, 0), value=True)
    run = torch.where(start, pos, 0).cummax(-1).values
    first = torch.zeros_like(ix).scatter(1, ix, ix.gather(1, run))
    mask = first[:, None, :] == pos
    base = logits.to(dtype).log_softmax(-1).gather(-1, tokens)[:, None, :]
    lag = T - 1 - pos[None, :]
    valid = torch.ones_like(mask)
    unit = F.normalize(states.to(dtype), dim=-1)
    sim = F.pad((unit[:, -1:] @ unit[:, :-1].mT), (1, 0), value=-torch.inf)
    novelty = F.pad((-observed_logp.to(dtype) / 10).clamp(0, 3), (1, 0), value=1.0)
    suffix = []
    same = valid
    for n in range(1, 5):
        same = same & (pos >= n) & (tokens.roll(n, -1) == tokens[:, (T - n) % T, None])[:, None, :]
        suffix.append(same)
    features = _features(base, mask, first[:, None], lag, valid, sim, novelty, suffix)
    d = PrefixDesign(tokens[:, None], mask, features, base, sim, first)
    return d.apply(logits[:, None], coefficients, preserve_mass=preserve_mass).squeeze(1)

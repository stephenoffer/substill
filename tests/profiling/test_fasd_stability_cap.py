"""Stability-adjusted rank caps behavioral rank when bootstrap bases disagree."""

from __future__ import annotations

import torch

from substill.profiling.stability import stability_adjusted_rank


def test_stability_cap_unstable_bases_produce_lower_rank():
    torch.manual_seed(0)
    C = 8
    # Two bases that agree on the first 2 directions but disagree
    # badly beyond that.
    Q1, _ = torch.linalg.qr(torch.randn(C, C))
    # Keep first two columns and reverse the rest, so no leading span past 2 is shared up to
    # the proposed rank (a random permutation can share one, which is then stable).
    Q2 = Q1.clone()
    Q2[:, 2:] = Q1[:, 2:].flip(1)
    k_stable, ang = stability_adjusted_rank([Q1, Q2], proposed_rank=6, angle_cap_deg=5.0)
    assert k_stable == 2
    assert ang < 1.0


def test_stability_cap_keeps_the_largest_stable_rank_past_a_swap():
    # Two splits whose top two directions swap order (near-equal variance): k=1 is unstable,
    # but every k >= 2 spans the same subspace in both, so the stable rank is the full 6.
    A = torch.eye(8)
    B = A[:, [1, 0, 2, 3, 4, 5, 6, 7]]
    k_stable, ang = stability_adjusted_rank([A, B], proposed_rank=6, angle_cap_deg=15.0)
    assert k_stable == 6
    assert ang < 1.0


def test_stability_cap_perfect_bases():
    torch.manual_seed(1)
    Q, _ = torch.linalg.qr(torch.randn(6, 6))
    k_stable, ang = stability_adjusted_rank([Q, Q.clone()], proposed_rank=6, angle_cap_deg=5.0)
    assert k_stable == 6
    assert ang < 1.0


def test_stability_cap_single_basis():
    torch.manual_seed(2)
    Q, _ = torch.linalg.qr(torch.randn(4, 4))
    k, ang = stability_adjusted_rank([Q], proposed_rank=4)
    assert k == 4

"""Structural, exact-objective and causality tests for the new routes."""

import pytest
import torch

from substill.compression.capacity import SharedQuery, route_budget, synthesize_routes
from substill.compression.prefix import fit_prefix, prefix_design, sparse_gain


def sample():
    g = torch.Generator().manual_seed(42)
    ids = torch.tensor([[1, 3, 1, 3, 1, 2, 1], [6, 6, 6, 6, 6, 6, 6]])
    h = torch.randn(2, 7, 4, generator=g, dtype=torch.double)
    z = torch.randn(2, 7, 11, generator=g, dtype=torch.double)
    teacher = torch.randn(z.shape, generator=g, dtype=z.dtype)
    return ids, h, z, teacher


def test_no_future_leakage_and_duplicate_slots():
    ids, h, z, _ = sample()
    d = prefix_design(ids, h, z)
    beta = torch.linspace(-0.1, 0.2, d.features.size(-1), dtype=h.dtype)
    corrected = d.apply(z, beta)
    for i in range(1, ids.size(1) + 1):
        xi, hi, zi = ids[:, :i], h[:, :i], z[:, :i]
        a = prefix_design(xi, hi, zi)
        torch.testing.assert_close(a.apply(zi, beta), corrected[:, :i])
        for b in range(len(ids)):
            active = a.ids[b, -1][a.mask[b, -1]]
            assert sorted(active.tolist()) == sorted(set(xi[b].tolist()))
            unobserved = ~torch.isin(torch.arange(z.size(-1)), active)
            assert torch.equal(zi[b, -1, unobserved], corrected[b, i - 1, unobserved])


def test_suffix_matches_brute_force():
    ids, h, z, _ = sample()
    d = prefix_design(ids, h, z)
    for b, toks in enumerate(ids.tolist()):
        for i in range(len(toks)):
            for token in set(toks[: i + 1]):
                j = toks.index(token)
                for length in range(1, 5):
                    n = sum(
                        toks[k] == token and toks[k - length : k] == toks[i + 1 - length : i + 1]
                        for k in range(length, i + 1)
                    )
                    assert float(d.features[b, i, j, 3 + length].expm1()) == pytest.approx(n)


def test_full_distribution_against_sparse_identity():
    ids, h, z, t = sample()
    d = prefix_design(ids, h, z)
    v = d.features.new_tensor([0.13] * d.features.size(-1))
    q = z.softmax(-1).gather(-1, d.ids) * d.mask
    p = t.softmax(-1).gather(-1, d.ids) * d.mask
    dense = ((d.apply(z, v).log_softmax(-1) - z.log_softmax(-1)) * t.softmax(-1)).sum(-1)
    torch.testing.assert_close(sparse_gain(q, p, d.correction(v)), dense, atol=1e-12, rtol=1e-11)
    assert (sparse_gain(q, q, d.correction(v)) <= 1e-12).all()


def test_newton_stationarity_in_dense_problem():
    ids, h, z, t = sample()
    d = prefix_design(ids, h, z)
    q = z.softmax(-1).gather(-1, d.ids) * d.mask
    p = t.softmax(-1).gather(-1, d.ids) * d.mask
    ridge = 0.002
    v = fit_prefix(d.features, q, p, ridge=ridge, tol=1e-10).requires_grad_()
    loss = (
        -(t.softmax(-1) * d.apply(z, v).log_softmax(-1)).sum(-1).mean()
        + ridge * v.square().sum() / 2
    )
    assert torch.autograd.grad(loss, v)[0].abs().max() < 1.0e-8
    assert loss < -(t.softmax(-1) * z.log_softmax(-1)).sum(-1).mean()


def test_context_and_coefficient_gradients():
    ids, h, z, _ = sample()
    h.requires_grad_()
    z.requires_grad_()
    d = prefix_design(ids, h, z)
    v = torch.ones(d.features.size(-1), dtype=z.dtype, requires_grad=True)
    loss = d.apply(z, v)[:, 3].sum()
    loss.backward()
    for x in (z, h, v):
        assert torch.isfinite(x.grad).all()
    assert not z.grad[:, 4:].any() and not h.grad[:, 4:].any()


def test_output_rank_witness():
    n, d = 34, 8
    g = torch.Generator().manual_seed(7)
    ids = torch.arange(n)[:, None]
    h = torch.randn(n, 1, d, generator=g, dtype=torch.double)
    w = torch.randn(d, n + 1, generator=g, dtype=torch.double)
    z = h @ w
    correction = prefix_design(ids, h, z)
    theta = torch.zeros(correction.features.size(-1), dtype=z.dtype)
    theta[0] = 0.4
    y = correction.apply(z, theta)

    def contrasts(x):
        return x[:, 0, :n] - x[:, 0, n : n + 1]

    assert torch.linalg.matrix_rank(contrasts(z)) == d
    torch.testing.assert_close(contrasts(y) - contrasts(z), torch.eye(n, dtype=z.dtype) * 0.4)
    assert torch.linalg.matrix_rank(contrasts(y)) >= n - d
    assert torch.linalg.svdvals(contrasts(y))[d:].square().sum() >= 0.4**2 * (n - 2 * d) - 1e-10


def test_invalid_sparse_input():
    ids, h, z, _ = sample()
    with pytest.raises(ValueError):
        prefix_design(ids + 70, h, z)
    with pytest.raises(ValueError):
        sparse_gain(torch.tensor([0.8, 0.4]), torch.tensor([0.4, 0.3]), torch.ones(2))
    with pytest.raises(ValueError):
        fit_prefix(torch.ones(2, 2), torch.ones(2), torch.ones(2), ridge=0)
    q = torch.tensor([[0.6, 0.4]], dtype=torch.double)
    torch.testing.assert_close(
        sparse_gain(q, q, torch.zeros_like(q)), torch.zeros(1, dtype=q.dtype)
    )


@pytest.mark.parametrize("match, expected", [(True, 69), (False, 137)])
def test_budget(match, expected):
    a = route_budget(720, 64, 10, 15, key_length=177, match_macs=match)
    assert a.rank == expected
    assert a.parameters <= a.reference_parameters and (a.macs <= a.reference_macs) == match
    if match:
        assert a.macs + 1680 > a.reference_macs
    else:
        assert a.parameters + 1680 > a.reference_parameters


@pytest.mark.parametrize("rank", [1, 4, 7])
def test_rank_fit_optimal_and_balanced(rank):
    g = torch.Generator().manual_seed(400)
    X = torch.randn(40, 7, generator=g, dtype=torch.double)
    W = torch.randn(12, 7, generator=g, dtype=torch.double)
    f = synthesize_routes(W, X.T @ X / len(X), rank, ridge=0.0)
    A = X @ W.T
    e = (f(X) - A).norm()
    torch.testing.assert_close(e, torch.linalg.svdvals(A)[rank:].norm(), rtol=1e-8, atol=1e-10)
    torch.testing.assert_close(f.expand.T @ f.expand, f.weight @ f.weight.T)
    assert sum(p.numel() for p in f.parameters()) == 19 * rank
    f(X).square().sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in f.parameters())


def test_indefinite_moment_and_impossible_budget():
    with pytest.raises(ValueError):
        synthesize_routes(torch.ones(3, 4), -torch.eye(4), 2)
    with pytest.raises(ValueError):
        route_budget(40, 8, 2, 4, key_length=18)
    with pytest.raises(ValueError):
        SharedQuery(torch.ones(2, 5), torch.ones(4, 3))


def test_rank_one_queries_many_independent_routes():
    # Scalar query, one KV group, 2 keys with logits +/- a_i x.
    # The varying head slopes are linearly independent after softmax.
    x = torch.linspace(-3, 3, 60, dtype=torch.double)[:, None]
    m = SharedQuery(torch.ones((1, 1), dtype=x.dtype), torch.arange(1, 6, dtype=x.dtype)[:, None])
    q = m(x)
    logits = torch.stack([q, -q], -1)
    weights = logits.softmax(-1)
    y = weights[..., 0] - weights[..., 1]
    torch.testing.assert_close(y, q.tanh())
    assert torch.linalg.matrix_rank(q) == 1
    assert torch.linalg.matrix_rank(y - y.mean(0)) == 5


@pytest.mark.parametrize("protect", [False, True])
def test_step_matches_full_for_every_prefix(protect):
    from substill.compression.prefix import prefix_step

    ids, h, z, _ = sample()
    d = prefix_design(ids, h, z)
    v = torch.linspace(-0.5, 0.7, d.features.size(-1), dtype=h.dtype)
    pred = d.apply(z, v, preserve_mass=protect)
    obs = z[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    for i in range(ids.size(1)):
        step = prefix_step(
            ids[:, : i + 1], h[:, : i + 1], z[:, i], obs[:, :i], v, preserve_mass=protect
        )
        torch.testing.assert_close(step, pred[:, i])


def test_mass_preservation_and_exact_conditional_fit():
    ids, h, z, t = sample()
    d = prefix_design(ids, h, z)
    q = z.softmax(-1).gather(-1, d.ids) * d.mask
    p = t.softmax(-1).gather(-1, d.ids) * d.mask
    ridge = 1e-3
    coef = fit_prefix(d.features, q, p, ridge=ridge, preserve_mass=True).requires_grad_()
    out = d.apply(z, coef, preserve_mass=True)
    active = torch.zeros_like(z).scatter_add(-1, d.ids, d.mask.double()).bool()
    torch.testing.assert_close(
        out.softmax(-1)[~active], z.softmax(-1)[~active], rtol=1e-12, atol=1e-14
    )
    torch.testing.assert_close(out[:, 0], z[:, 0])
    loss = -(t.softmax(-1) * out.log_softmax(-1)).sum(-1).mean() + ridge * coef.square().sum() / 2
    assert torch.autograd.grad(loss, coef)[0].abs().max() < 1e-7
    assert not fit_prefix(d.features, q, torch.zeros_like(p), preserve_mass=True).any()
    with pytest.raises(ValueError):
        fit_prefix(d.features, torch.zeros_like(q), p, preserve_mass=True)


def test_two_sided_optimum_and_budget_allocation():
    from substill.compression.capacity import allocate_ranks, route_spectrum

    g = torch.Generator().manual_seed(729)
    A, W, X = [
        torch.randn(*shape, generator=g, dtype=torch.double) for shape in [(11, 9), (9, 6), (19, 6)]
    ]
    s = route_spectrum(W, X.T @ X, ridge=0.0, output_metric=A.T @ A)
    for r in (1, 3, 5, 6):
        y = A @ (X @ W.T).T
        yp = A @ s.factor(r)(X).T
        torch.testing.assert_close(
            (yp - y).square().sum(), torch.linalg.svdvals(y)[r:].square().sum()
        )
        torch.testing.assert_close((yp - y).square().sum(), s.energy[r:].sum())
    t = route_spectrum(W * 2, X.T @ X, ridge=0.0, output_metric=A.T @ A)
    for k in range(2, 13):
        a, b = allocate_ranks([s, t], k)
        assert a + b == k
        expected = min(
            s.energy[i:].sum() + t.energy[k - i :].sum() for i in range(1, 7) if 1 <= k - i <= 6
        )
        torch.testing.assert_close(s.energy[a:].sum() + t.energy[b:].sum(), expected)
    with pytest.raises(ValueError):
        route_spectrum(W, X.T @ X, output_metric=torch.zeros(9, 9))
    with pytest.raises(ValueError):
        allocate_ranks([s, t], 5, floor=3)


def test_rollout_adjoint_metric_matches_full_autograd():
    from substill.compression.capacity import euler_adjoint_metric

    g = torch.Generator().manual_seed(347)
    lin = torch.nn.Linear(4, 4, bias=False).double()
    with torch.no_grad():
        lin.weight.copy_(torch.randn(4, 4, generator=g, dtype=torch.double))
    x0 = torch.randn(3, 4, generator=g, dtype=torch.double, requires_grad=True)
    u = torch.randn(3, 4, generator=g, dtype=torch.double)
    qs = []
    lin.register_forward_hook(lambda _m, _a, y: qs.append(y))
    states = [x0]
    for _ in range(10):
        states.append(states[-1] - 0.1 * lin(states[-1]).tanh())
    *dq, dx0 = torch.autograd.grad(states[-1], [*qs, x0], u)
    lin._forward_hooks.clear()
    expected = sum(d.T @ d for d in dq)
    (metric,), adj = euler_adjoint_metric(
        lambda k, x: lin(x).tanh(), [s.detach() for s in states[:-1]], u, [lin], dt=-0.1
    )
    torch.testing.assert_close(metric, expected)
    torch.testing.assert_close(adj, dx0)
    with pytest.raises(ValueError):
        euler_adjoint_metric(lambda k, x: lin(lin(x)), states[:1], u, [lin], dt=-0.1)


def test_set_prefix_mass_controls_total_and_keeps_both_conditionals():
    from substill.compression.prefix import preserve_prefix_mass, set_prefix_mass

    ids, h, z, _ = sample()
    d = prefix_design(ids, h, z)
    shift = d.correction(torch.linspace(-0.4, 0.6, d.features.size(-1), dtype=z.dtype))
    goal = torch.linspace(-2.0, 1.5, ids.numel(), dtype=z.dtype).view(ids.shape)
    b = set_prefix_mass(d.log_base, d.mask, shift, goal)
    out = z.scatter_add(-1, d.ids, b).softmax(-1)
    base = z.softmax(-1)
    active = torch.zeros_like(z).scatter_add(-1, d.ids, d.mask.double()).bool()
    torch.testing.assert_close((out * active).sum(-1), goal.sigmoid())
    inside = (d.log_base + shift).masked_fill(~d.mask, -torch.inf).softmax(-1)
    torch.testing.assert_close(out.gather(-1, d.ids) * d.mask / goal.sigmoid()[..., None],
                               inside * d.mask)
    outside = base * ~active
    torch.testing.assert_close(out * ~active, outside / outside.sum(-1, keepdim=True)
                               * (1 - goal.sigmoid())[..., None])
    m = (base * active).sum(-1)
    torch.testing.assert_close(set_prefix_mass(d.log_base, d.mask, shift, (m / (1 - m)).log()),
                               preserve_prefix_mass(d.log_base, d.mask, shift))


def test_fit_prefix_warns_when_steps_run_out():
    ids, h, z, t = sample()
    d = prefix_design(ids, h, z)
    q = z.softmax(-1).gather(-1, d.ids) * d.mask
    p = t.softmax(-1).gather(-1, d.ids) * d.mask
    with pytest.warns(RuntimeWarning, match="stopped after 1 Newton steps"):
        fit_prefix(d.features, q, p, steps=1)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit_prefix(d.features, q, p, ridge=0.002, tol=1e-10)

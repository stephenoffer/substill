"""Check conditional exchanges against direct least squares on small problems."""

import itertools

import pytest
import torch
from torch import nn

from substill import energy_units, exchange_units, narrow_mlp, refit_writer
from substill.compression.exchange import _pair_gains, _propose


def _oracle(x, w, s, lam):
    # Augment the design with one prior pseudo-observation per selected unit.
    a = torch.cat([x[:, s], lam[s].sqrt().diag()])
    y = torch.cat([x @ w.T, lam[s, None].sqrt() * w[:, s].T])
    u = torch.linalg.lstsq(a, y).solution
    return ((a @ u - y) ** 2).sum(), u.T


@pytest.mark.parametrize("diagonal", [True, False])
def test_all_pair_gains(diagonal):
    gen = torch.Generator().manual_seed(330)
    for loop in range(20):
        x = torch.randn(13, 8, dtype=torch.double, generator=gen)
        if loop % 2 == 0:
            x[:, 1] = x[:, 0]
        g = x.T @ x
        w = torch.randn(4, 8, dtype=torch.double, generator=gen)
        kept = energy_units(g, w, 4)
        out = torch.tensor(sorted(set(range(8)) - set(kept.tolist())))
        lam = 0.04 * (g.diag() if diagonal else g.diag()[kept].mean().expand(8))
        k = g + lam.diag()
        c = k @ w.T
        v, base = _oracle(x, w, kept, lam)
        chol = torch.linalg.cholesky(k[kept][:, kept])
        gains = _pair_gains(
            k, c, lam * w.square().sum(0), kept, out, base.T, torch.cholesky_inverse(chol)
        )
        for i, j in itertools.product(range(4), repeat=2):
            s = kept.clone()
            s[i] = out[j]
            val, _ = _oracle(x, w, s, lam)
            torch.testing.assert_close(v - val, gains[i, j], atol=2e-10, rtol=2e-10)
        result = exchange_units(
            g,
            w,
            4,
            ridge=0.04,
            damping="channel" if diagonal else "fixed",
            initial="energy",
            rounds=1,
            batch=1,
        )
        assert result.objectives[-1] == pytest.approx(
            float(v) - max(0.0, float(gains.max())), abs=2e-10
        )


def test_correlated_duplicates_and_baseline():
    x = torch.tensor([[1.0, 1.0, 1.0], [1, 1, -1], [-1, -1, 1], [-1, -1, -1]], dtype=torch.double)
    w = torch.tensor([[1.0, 1, 0], [0, 0, 0.9]], dtype=torch.double)
    g = x.T @ x
    old = {"damping": "fixed", "initial": "energy"}  # the energy refit, then swaps from it
    base = exchange_units(g, w, 2, rounds=0, **old)
    assert base.units.tolist() == [0, 1]
    torch.testing.assert_close(base.writer, refit_writer(g, w, base.units))
    out = exchange_units(g, w, 2, **old)
    assert 2 in out.units and out.swaps == (1,)
    assert ((x[:, out.units] @ out.writer.T - x @ w.T) ** 2).sum(1).mean() < 0.0001


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64])
def test_nonincreasing_after_cast(dtype):
    torch.manual_seed(72)
    for _ in range(5):
        x = torch.randn(9, 24, dtype=torch.double)
        g = x.T @ x
        w = torch.randn(5, 24).to(dtype)
        result = exchange_units(g, w, 13, batch=8, rounds=4, damping="fixed", initial="energy")
        assert all(
            a > b for a, b in zip(result.objectives[:-1], result.objectives[1:], strict=True)
        )
        assert result.writer.dtype == dtype
        assert result.units.unique().numel() == 13
        lam = 0.01 * g.diag()[energy_units(g, w, 13)].mean()
        value = (x[:, result.units] @ result.writer.double().T - x @ w.double().T).square().sum()
        value += lam * (w.double()[:, result.units] - result.writer.double()).square().sum()
        assert float(value) == pytest.approx(result.objectives[-1])


def test_channel_rescaling():
    torch.manual_seed(16)
    x = torch.randn(18, 14, dtype=torch.double)
    w = torch.randn(6, 14, dtype=torch.double)
    scale = torch.logspace(-2, 2, 14, dtype=x.dtype)
    a = exchange_units(x.T @ x, w, 7, damping="channel")
    b = exchange_units((x * scale).T @ (x * scale), w / scale, 7, damping="channel")
    assert a.units.tolist() == b.units.tolist()
    torch.testing.assert_close(a.writer, b.writer * scale[b.units])


def test_zero_support_and_full_width():
    w = torch.randn(5, 8)
    for g, k in ((torch.zeros(8, 8), 4), (torch.eye(8), 8)):
        out = exchange_units(g, w, k)
        assert torch.equal(out.writer, w[:, out.units])
        assert out.objectives == (0.0,)
    g = torch.eye(8)
    g[0, 0] = 0
    assert torch.isfinite(exchange_units(g, w, 5, damping="channel").writer).all()


def test_apply_swiglu():
    torch.manual_seed(12)
    m = nn.Module()
    m.gate_proj = nn.Linear(6, 10)
    m.up_proj = nn.Linear(6, 10)
    m.down_proj = nn.Linear(10, 6)
    m.requires_grad_(False).eval()
    x = torch.randn(12, 6)
    a = torch.nn.functional.silu(m.gate_proj(x)) * m.up_proj(x)
    s = exchange_units(a.T @ a, m.down_proj.weight, 5)
    expected = a[:, s.units] @ s.writer.T + m.down_proj.bias
    narrow_mlp(m, s.units, s.writer)
    actual = m.down_proj(torch.nn.functional.silu(m.gate_proj(x)) * m.up_proj(x))
    torch.testing.assert_close(expected, actual)
    assert not m.gate_proj.training and not m.down_proj.weight.requires_grad


def test_accepts_rounding_in_a_nearly_cancelling_pair():
    # Units 0 and 1 are almost uncorrelated: their entry is rounding noise and differs from
    # its mirror by more than its own size.
    g = torch.diag(torch.tensor([100.0, 80.0, 60.0], dtype=torch.double))
    g[0, 1], g[1, 0] = 2e-5, -1e-5
    assert exchange_units(g, torch.ones(2, 3), 2).units.tolist() == [0, 1]
    g[0, 1] = 1.0  # far beyond rounding
    with pytest.raises(ValueError, match="symmetric"):
        exchange_units(g, torch.ones(2, 3), 2)


def test_defaults_are_the_measured_setting():
    torch.manual_seed(5)
    x = torch.randn(30, 12, dtype=torch.double)
    g, w = x.T @ x, torch.randn(4, 12, dtype=torch.double)
    a = exchange_units(g, w, 6)
    b = exchange_units(g, w, 6, initial="greedy", damping="shrinkage", ridge=0.01, rounds=3)
    assert torch.equal(a.units, b.units) and torch.equal(a.writer, b.writer)


def test_invalid():
    for kw in (
        {"rounds": -1},
        {"batch": 0},
        {"ridge": 0},
        {"ridge": float("nan")},
        {"damping": "bad"},
    ):
        with pytest.raises(ValueError):
            exchange_units(torch.eye(3), torch.ones(1, 3), 2, **kw)
    for g in (
        torch.eye(2),
        torch.zeros(3, 3).fill_(float("nan")),
        torch.eye(3).tril() + torch.ones(3, 3).triu(),
    ):
        with pytest.raises(ValueError):
            exchange_units(g, torch.ones(1, 3), 2)


@pytest.mark.parametrize("mode", ["fixed", "channel", "shrinkage"])
def test_weighted_swap_against_lstsq(mode):
    torch.manual_seed(816)
    for _ in range(6):
        x = torch.randn(11, 7, dtype=torch.double)
        g = x.T @ x
        w = torch.randn(3, 7, dtype=torch.double)
        metric = torch.tensor([0.0, 0.25, 3.0], dtype=torch.double)
        wm = w * metric.sqrt()[:, None]
        initial = energy_units(g, wm, 4)
        lam = 0.3 * (g.diag()[initial].mean().expand(7) if mode == "fixed" else g.diag())

        def objective(s, x=x, wm=wm, lam=lam):
            val, _ = _oracle(x, wm, s, lam)
            if mode == "shrinkage":
                complement = sorted(set(range(7)) - set(s.tolist()))
                val += (wm[:, complement].square() * lam[complement]).sum()
            return float(val)

        opt = objective(initial)
        for i in range(4):
            for j in set(range(7)) - set(initial.tolist()):
                s = initial.clone()
                s[i] = j
                opt = min(opt, objective(s))
        out = exchange_units(
            g,
            w,
            4,
            rounds=1,
            batch=1,
            ridge=0.3,
            damping=mode,
            initial="energy",
            sensitivity=metric,
        )
        assert out.objectives[-1] == pytest.approx(opt, abs=1e-10)
        assert objective(out.units) == pytest.approx(opt, abs=1e-10)
        torch.testing.assert_close(out.writer, _oracle(x, w, out.units, lam)[1])


def test_shrinkage_is_a_full_gram():
    torch.manual_seed(100)
    x = torch.randn(12, 10, dtype=torch.double)
    w = torch.randn(5, 10, dtype=torch.double)
    g = x.T @ x
    out = exchange_units(g, w, 5, damping="shrinkage", ridge=0.2)
    # From the same (energy) start, the two damping modes fit the same writer.
    other = exchange_units(g, w, 5, damping="channel", ridge=0.2, rounds=0, initial="energy")
    same = exchange_units(g, w, 5, damping="shrinkage", ridge=0.2, rounds=0, initial="energy")
    torch.testing.assert_close(other.writer, same.writer)
    err = w.clone()
    err[:, out.units] -= out.writer
    assert out.objectives[-1] == pytest.approx(
        float(((err @ (g + 0.2 * g.diag().diag())) * err).sum())
    )
    for s in [torch.zeros(5), torch.ones(5, 1), torch.full((5,), float("nan")), -torch.ones(5)]:
        with pytest.raises(ValueError, match="sensitiv"):
            exchange_units(g, w, 5, sensitivity=s)


def test_tiled_proposals_and_dead_channel():
    torch.manual_seed(921)
    x = torch.randn(31, 52, dtype=torch.double)
    k = x.T @ x + torch.eye(52, dtype=torch.double)
    c = k @ torch.randn(52, 5, dtype=torch.double)
    kept, out = torch.arange(26), torch.arange(26, 52)
    chol = torch.linalg.cholesky(k[:26, :26])
    u = torch.cholesky_solve(c[:26], chol)
    args = (k, c, torch.zeros(52), kept, out, u, chol, 6)
    torch.testing.assert_close(_propose(*args, tile=3), _propose(*args, tile=100))
    g = torch.diag(torch.tensor([1.0, 2.0, 3.0, 0.0]))
    w = torch.tensor([[1.0, 1.0, 1.0, 1.0e6]])
    chosen = exchange_units(g, w, 2, damping="shrinkage")
    assert chosen.units.tolist() == [1, 2]
    assert chosen.objectives[-1] == pytest.approx(1.01)


def test_heterogeneous_llama_roundtrip():
    from transformers import LlamaConfig, LlamaForCausalLM

    from substill import GramRecorder

    torch.manual_seed(184)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = LlamaForCausalLM(cfg).eval()
    tokens = torch.randint(0, 64, (2, 16))
    mlps = [layer.mlp for layer in model.model.layers]
    widths = [8, 16, 24]
    with torch.no_grad(), GramRecorder([m.down_proj for m in mlps]) as rec:
        model(tokens, use_cache=False)
    for m, g, k in zip(mlps, rec.gram, widths, strict=True):
        fit = exchange_units(g, m.down_proj.weight, k, damping="shrinkage", ridge=0.2)
        narrow_mlp(m, fit.units, fit.writer)
    # Restore the original configuration, reshape first, then load every tensor.
    other = LlamaForCausalLM(cfg).eval()
    for layer, k in zip(other.model.layers, widths, strict=True):
        narrow_mlp(layer.mlp, torch.arange(k))
    other.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(
            model(tokens, use_cache=False).logits,
            other(tokens, use_cache=False).logits,
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize("mode", ["fixed", "channel", "shrinkage"])
def test_single_deletion_ranking(mode):
    torch.manual_seed(901)
    x = torch.randn(23, 11, dtype=torch.double)
    g = x.T @ x
    w = torch.randn(6, 11, dtype=torch.double)
    lam = 0.2 * (g.diag()[energy_units(g, w, 6)].mean().expand(11) if mode == "fixed" else g.diag())
    scores = []
    for i in range(11):
        rest = torch.tensor([j for j in range(11) if j != i])
        loss, _ = _oracle(x, w, rest, lam)
        if mode == "shrinkage":
            loss += lam[i] * w[:, i].square().sum()
        scores.append(loss)
    keep = torch.stack(scores).topk(6).indices.sort().values
    result = exchange_units(g, w, 6, initial="obs", ridge=0.2, damping=mode, rounds=0)
    assert torch.equal(result.units, keep)
    torch.testing.assert_close(result.writer, _oracle(x, w, keep, lam)[1])
    assert not result.swaps
    with pytest.raises(ValueError, match="ranking"):
        exchange_units(g, w, 6, initial="invalid")


@pytest.mark.parametrize("mode", ["fixed", "channel", "shrinkage"])
def test_greedy_elimination_against_brute_force(mode):
    # Unit 1 nearly copies unit 0: from full support each looks free to drop, so the one-shot
    # ranking drops both and loses what they carry. One-at-a-time elimination keeps one.
    torch.manual_seed(7)
    x = torch.randn(200, 10, dtype=torch.double)
    x[:, 1] = x[:, 0] + 0.01 * torch.randn(200, dtype=torch.double)
    g, w = x.T @ x, torch.randn(3, 10, dtype=torch.double)
    w[:, :2] *= 3  # what the twins carry matters
    scale = g.diag()[energy_units(g, w, 4)].mean().expand(10)
    lam = 0.01 * (scale if mode == "fixed" else g.diag())

    def loss(units):
        value = _oracle(x, w, torch.tensor(units), lam)[0]
        if mode == "shrinkage":  # the prior is charged on omitted units too
            value += sum(lam[j] * w[:, j].square().sum() for j in range(10) if j not in units)
        return float(value)

    greedy = exchange_units(g, w, 4, damping=mode, rounds=0, initial="greedy")
    obs = exchange_units(g, w, 4, damping=mode, rounds=0, initial="obs")
    assert not {0, 1} & set(obs.units.tolist())  # the failure this fixes
    assert len({0, 1} & set(greedy.units.tolist())) == 1
    # With six units to drop, each step drops one, and here that finds the best set of four.
    best = min(itertools.combinations(range(10), 4), key=loss)
    assert greedy.units.tolist() == list(best)
    assert loss(greedy.units.tolist()) < loss(obs.units.tolist())
    torch.testing.assert_close(greedy.writer, _oracle(x, w, greedy.units, lam)[1])


def test_greedy_blocks_and_sensitivity():
    torch.manual_seed(8)
    x = torch.randn(300, 40, dtype=torch.double)
    g, w = x.T @ x, torch.randn(5, 40, dtype=torch.double)
    sens = torch.rand(5, dtype=torch.double)
    for keep in (1, 17, 39):  # 39 drops one unit; 17 drops 23 in blocks of one
        r = exchange_units(g, w, keep, initial="greedy", sensitivity=sens, rounds=0)
        assert len(r.units) == keep and r.units.unique().numel() == keep
    # The elimination's updated inverse gives the same set as recomputing from scratch.
    left = list(range(40))
    k = g + 0.01 * torch.diag(g.diag())
    while len(left) > 17:
        s = torch.tensor(left)
        h = torch.linalg.inv(k[s][:, s])
        u = h @ (k @ (w * sens.sqrt()[:, None]).T)[s]
        cost = u.square().sum(1) / h.diag()
        left.pop(int(cost.argmin()))
    r = exchange_units(g, w, 17, initial="greedy", sensitivity=sens, rounds=0)
    assert r.units.tolist() == left


def test_greedy_drops_several_units_per_block_like_a_fresh_recompute():
    # Every real model drops more than 64 units, so each block removes several at once.
    from substill.compression.exchange import _eliminate

    torch.manual_seed(0)
    n, keep = 200, 50
    x = torch.randn(400, n, dtype=torch.double) @ torch.randn(n, n, dtype=torch.double) * 0.1
    g, w = x.T @ x, torch.randn(n, 6, dtype=torch.double)
    k = g + torch.diag(0.01 * g.diag())
    step = -(-(n - keep) // 64)
    assert step == 3
    left = torch.arange(n)
    while len(left) > keep:
        h = torch.linalg.inv(k[left][:, left])
        u = h @ (k @ w)[left]
        drop = (u.square().sum(1) / h.diagonal()).topk(min(step, len(left) - keep), largest=False)
        stay = torch.ones(len(left), dtype=torch.bool)
        stay[drop.indices] = False
        left = left[stay]
    got = _eliminate(k, w, torch.zeros(n, dtype=torch.double), keep, step)
    assert torch.equal(got, left)

"""The topology experiment's pruning criteria (experiments/topology/criteria.py)."""

import torch
from torch import nn

from experiments.topology.criteria import (
    MomentRecorder,
    OutputSensitivity,
    covariance,
    dense_bias,
    dense_target,
    layer_sparsities,
    loss_saliency,
    prune_centered,
    prune_weighted,
)
from substill.compression.weight_prune import prune_refit


def _data(seed=0, rows=24, cols=64, n=4000):
    g = torch.Generator().manual_seed(seed)
    mix = torch.randn(cols, cols, generator=g) / cols**0.5
    x = torch.randn(n, cols, generator=g) @ mix + 2.0 * torch.randn(cols, generator=g)  # offsets
    w = torch.randn(rows, cols, generator=g)
    return w, x


def _err(w, new, x, bias=None):
    y = x @ w.T
    out = x @ new.T + (0 if bias is None else bias)
    return (y - out).square().mean().item()


def test_per_row_unweighted_is_exactly_substills_refit():
    w, x = _data()
    gram = x.T @ x / len(x)
    ours = prune_weighted(w, gram, 0.5, per_row=True, block=16)
    assert torch.allclose(ours, prune_refit(w, gram, 0.5, block=16), atol=1e-5)


def test_centered_pruning_with_bias_never_does_worse_on_the_layer_output():
    for seed in range(3):
        w, x = _data(seed)
        second, mean = x.T @ x / len(x), x.mean(0)
        plain = prune_weighted(w, second, 0.6, per_row=True, block=16)
        new, delta = prune_centered(w, second, mean, 0.6, per_row=True, block=16)
        assert (new == 0).sum() == (plain == 0).sum()
        assert _err(w, new, x, delta) < _err(w, plain, x)


def test_a_weight_on_a_constant_input_moves_into_the_bias_exactly():
    w, x = _data()
    x[:, 5] = 3.0  # this input never changes
    w[:, 5] = 10.0  # and carries the largest weights in every row
    second, mean = x.T @ x / len(x), x.mean(0)
    new, delta = prune_centered(w, second, mean, 0.0, per_row=True, block=16)
    assert (new[:, 5] == 0).all()
    assert _err(w, new, x, delta) < 1e-6


def test_block_masks_meet_the_layer_sparsity_and_spare_rows_that_matter():
    w, x = _data()
    gram = x.T @ x / len(x)
    weight = torch.ones(len(w))
    weight[:4] = 100.0  # the first four outputs matter far more downstream
    new = prune_weighted(w, gram, 0.5, weight, block=64)
    assert (new == 0).sum().item() == w.numel() // 2
    assert (new[:4] == 0).float().mean() < (new[4:] == 0).float().mean()


def test_covariance_is_the_centred_second_moment():
    _, x = _data()
    second, mean = x.T.double() @ x.double() / len(x), x.double().mean(0)
    ref = torch.cov(x.double().T, correction=0)
    assert torch.allclose(covariance(second, mean), ref, atol=1e-8)


def test_recorders_match_direct_computation():
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(6, 5), nn.Tanh(), nn.Linear(5, 3))
    x = torch.randn(7, 6)
    with MomentRecorder([net[2]]) as rec, OutputSensitivity([net[0]]) as sens:
        net(x).square().sum().backward()
    h = torch.tanh(net[0](x)).detach()
    second, mean = rec.moments(0)
    assert torch.allclose(second.float(), h.T @ h / 7, atol=1e-6)
    assert torch.allclose(mean.float(), h.mean(0), atol=1e-6)
    pre = net[0](x).detach().requires_grad_(True)
    net[2](torch.tanh(pre)).square().sum().backward()
    assert torch.allclose(sens.sensitivity(0).float(), pre.grad.square().mean(0), atol=1e-6)
    assert torch.allclose(sens.input_energy(0).float(), x.square().mean(0), atol=1e-6)


def _moments(x):
    return x.T.double() @ x.double() / len(x), x.double().mean(0)


def test_with_no_upstream_damage_the_dense_target_is_the_weight_itself():
    w, x = _data()
    second, mean = _moments(x)
    for centered in (False, True):
        wc, _ = dense_target(w, second, mean, second, mean, centered=centered)
        assert torch.allclose(wc, w, atol=1e-4)


def test_fitting_the_dense_output_repairs_upstream_damage():
    for seed in range(3):
        w, x = _data(seed)
        g = torch.Generator().manual_seed(seed + 10)
        damaged = x + 0.3 * torch.randn(x.shape, generator=g) @ torch.randn(64, 64, generator=g) / 8
        second, mean = _moments(damaged)
        cross = x.T.double() @ damaged.double() / len(x)
        own = prune_weighted(w, second, 0.5, per_row=True, block=16)
        wc, h = dense_target(w, second, mean, cross, x.double().mean(0), centered=False)
        fit = prune_weighted(wc, h, 0.5, per_row=True, block=16)
        assert (fit == 0).sum() == (own == 0).sum()
        target = x @ w.T
        assert (target - damaged @ fit.T).square().mean() < (
            target - damaged @ own.T
        ).square().mean()


def test_a_shift_in_the_inputs_is_absorbed_by_the_centred_bias():
    w, x = _data()
    shifted = x + 1.5  # the layers above moved every input by a constant
    second, mean = _moments(shifted)
    dense_mean = x.double().mean(0)
    cross = x.T.double() @ shifted.double() / len(x)
    wc, h = dense_target(w, second, mean, cross, dense_mean, centered=True, damp=0.0)
    new = prune_weighted(wc, h, 0.0, per_row=True, block=16, damp=0.0)
    bias = dense_bias(w, new, mean, dense_mean)
    assert (x @ w.T - (shifted @ new.T + bias)).abs().max() < 1e-2


def test_the_recorder_pairs_dense_and_pruned_inputs():
    lin = nn.Linear(4, 2)
    d, q = torch.randn(5, 4), torch.randn(5, 4)
    with MomentRecorder([lin]) as rec:
        rec.capture = True
        lin(d)
        rec.capture = False
        lin(q)
    cross, dense_mean = rec.dense_moments(0)
    assert torch.allclose(cross.float(), d.T @ q / 5, atol=1e-6)
    assert torch.allclose(dense_mean.float(), d.mean(0), atol=1e-6)
    assert torch.allclose(rec.moments(0)[0].float(), q.T @ q / 5, atol=1e-6)


def test_loss_saliency_is_half_sensitivity_times_energy_times_weight_squared():
    w = torch.tensor([[1.0, -2.0], [3.0, 0.5]])
    sal = loss_saliency(w, torch.tensor([2.0, 1.0]), torch.tensor([1.0, 4.0]))
    assert torch.allclose(sal, 0.5 * torch.tensor([[2.0, 32.0], [9.0, 1.0]]))


def test_layer_sparsities_meet_the_target_and_spare_layers_that_matter():
    g = torch.Generator().manual_seed(0)
    samples = {
        "quiet": torch.rand(10_000, generator=g),  # saliencies 10x below the others
        "busy": 10 * torch.rand(10_000, generator=g),
        "mid": 5 * torch.rand(10_000, generator=g),
    }
    sizes = {"quiet": 1000, "busy": 3000, "mid": 2000}
    sp = layer_sparsities(samples, sizes, 0.5, spread=0.1)
    removed = sum(sizes[n] * sp[n] for n in sp) / sum(sizes.values())
    assert abs(removed - 0.5) < 1e-3
    assert sp["quiet"] == 0.6  # capped at target + spread
    assert sp["busy"] < sp["mid"] <= sp["quiet"]  # mid reaches the cap too here
    assert all(0.4 <= v <= 0.6 for v in sp.values())


def test_event_mask_keeps_the_most_active_and_regrows_where_the_gradient_is_largest():
    from experiments.topology.grow import event_mask

    mask = torch.tensor([[True, True, True, False, False]])
    activity = torch.tensor([[3.0, 1.0, 2.0, 9.0, 9.0]])  # absent connections are ignored
    grad = torch.tensor([[0.0, 0.0, 0.0, 0.1, -5.0]])
    assert event_mask(mask, activity, None, 2, 0).tolist() == [[True, False, True, False, False]]
    new = event_mask(mask, activity, grad, 2, 1)  # keep the most active, regrow at column 4
    assert new.tolist() == [[True, False, False, False, True]]


def test_pruner_reaches_the_target_and_cut_weights_stay_zero_under_adam():
    from types import SimpleNamespace

    from experiments.topology.grow import Pruner, cubic

    assert cubic(0, 10, 0.5, 0.7) == 0.5 and cubic(10, 10, 0.5, 0.7) == 0.7
    torch.manual_seed(0)
    lin = torch.nn.Linear(20, 8, bias=False)
    with torch.no_grad():
        lin.weight[:, :10] = 0  # the one-shot cut: half of each row
    args = SimpleNamespace(steps=40, ramp=0.5, every=5, start=0.5, target=0.8, swap=0.2)
    for arm in ("oneshot", "gradual", "rewire"):
        w0 = lin.weight.detach().clone()
        pruner = Pruner([lin], args, arm)
        opt = torch.optim.AdamW(lin.parameters(), lr=1e-2, weight_decay=0.0)
        for step in range(args.steps):
            opt.zero_grad()
            lin(torch.randn(16, 20)).square().mean().backward()
            opt.step()
            pruner(step, opt)
            assert (lin.weight[~pruner.masks[0]] == 0).all()  # cut stays zero; regrown start at 0
        pruner.remove()
        zeros = (lin.weight == 0).sum(1)
        assert zeros.tolist() == [10 if arm == "oneshot" else 16] * 8, arm
        if arm == "rewire":
            assert sum(e["regrown"] for e in pruner.log) > 0
        with torch.no_grad():
            lin.weight.copy_(w0)


def test_squarehead_is_zero_on_a_match_and_scale_free():
    from scripts.junk.recover import squarehead

    t = [torch.randn(2, 5, 4), 100 * torch.randn(2, 5, 4)]
    assert squarehead(t, t) == 0
    off = [x + x.std() for x in t]  # the same relative error in both layers
    assert torch.isclose(squarehead(off[:1], t[:1]), squarehead(off[1:], t[1:]), rtol=0.3)

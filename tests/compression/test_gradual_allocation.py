import argparse

import pytest
import torch
from torch import nn

from substill.compression.allocation import OutputSensitivity, layer_sparsities, loss_saliency
from substill.compression.gradual import GradualPruner, cubic_sparsity
from substill.compression.weight_prune import kept_per_row, prune_weights


def _model(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 8))


def _train(model, steps, on_step, seed=1):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(steps):
        x = torch.randn(8, 16, generator=g)
        loss = model(x).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        on_step(opt)
    return opt


def _start(model, sparsity):
    with torch.no_grad():
        for lin in (model[0], model[2]):
            lin.weight.copy_(prune_weights(lin.weight, None, sparsity, how="magnitude"))


def test_matches_the_experiment_it_came_from():
    # the research code this came from lives outside the package; skip where it is absent
    Pruner = pytest.importorskip("experiments.topology.grow").Pruner

    # A target whose schedule never keeps exactly half a weight: there the experiment rounds
    # to even and the library rounds up, as prune_weights counts (see the next test).
    a, b = _model(), _model()
    _start(a, 0.5)
    _start(b, 0.5)
    lib = GradualPruner([a[0], a[2]], 0.7, steps=60, ramp=0.5, every=5, start=0.5)
    args = argparse.Namespace(
        target=0.7, start=0.5, ramp=0.5, every=5, steps=60, swap=0.0, develop_every=0
    )
    ref = Pruner([b[0], b[2]], args, "gradual")
    step = [0]

    def ref_step(opt):
        ref(step[0], opt)
        step[0] += 1

    _train(a, 60, lib.step)
    _train(b, 60, ref_step)
    for la, lb in ((a[0], b[0]), (a[2], b[2])):
        assert torch.equal(la.weight, lb.weight)
    assert all(torch.equal(m, n) for m, n in zip(lib.masks, ref.masks, strict=True))


def test_a_row_keeping_half_a_weight_keeps_the_larger_count():
    # as prune_weights always has at half: 4 of 9 cut, 5 kept
    assert [kept_per_row(0.5, c) for c in (9, 25, 49)] == [5, 13, 25]
    lin = nn.Linear(9, 4)
    with GradualPruner([lin], 0.5, steps=1, ramp=1, every=1, start=0.0) as pruner:
        pruner.step()
    assert ((lin.weight != 0).sum(1) == 5).all()


def test_reaches_each_layers_target_and_cut_weights_stay_zero():
    m = _model()
    _start(m, 0.25)
    lins = [m[0], m[2]]
    pruner = GradualPruner(lins, [0.5, 0.75], steps=40, ramp=0.5, every=4)
    assert pruner.starts == pytest.approx([0.25, 0.25])
    seen = []
    _train(m, 40, lambda opt: (pruner.step(opt), seen.append([w.weight.clone() for w in lins])))
    assert (m[0].weight == 0).float().mean().item() == pytest.approx(0.5)
    assert (m[2].weight == 0).float().mean().item() == pytest.approx(0.75)
    final = [lin.weight == 0 for lin in lins]
    # once cut, a weight never comes back, through Adam's momentum included
    for snap in seen[20:]:
        for w, z in zip(snap, final, strict=True):
            assert (w[z] == 0).all()
    assert [e["step"] for e in pruner.log] == [4, 8, 12, 16, 20]
    pruner.remove()
    assert not m[0]._forward_pre_hooks


def test_rejects_bad_targets():
    m = _model()
    _start(m, 0.5)
    with pytest.raises(ValueError, match="start"):
        GradualPruner([m[0]], 0.25, steps=10)
    with pytest.raises(ValueError, match="one value per layer"):
        GradualPruner([m[0], m[2]], [0.7], steps=10)


def test_cubic_schedule():
    assert cubic_sparsity(0, 10, 0.5, 0.7) == 0.5
    assert cubic_sparsity(10, 10, 0.5, 0.7) == pytest.approx(0.7)
    assert cubic_sparsity(20, 10, 0.5, 0.7) == pytest.approx(0.7)
    assert cubic_sparsity(5, 10, 0.5, 0.7) == pytest.approx(0.7 - 0.2 / 8)


def test_output_sensitivity_and_saliency_match_autograd():
    torch.manual_seed(0)
    lin = nn.Linear(5, 3, bias=False)
    xs = [torch.randn(4, 5) for _ in range(3)]
    with OutputSensitivity([lin]) as rec:
        for x in xs:
            lin(x).pow(3).sum().backward()
    want = torch.cat([3 * lin(x).detach().square() for x in xs]).square().mean(0)
    assert torch.allclose(rec.sensitivity(0).float(), want, rtol=1e-5)
    energy = torch.cat(xs).square().mean(0)
    assert torch.allclose(rec.input_energy(0).float(), energy, rtol=1e-5)
    sal = loss_saliency(lin.weight, rec.sensitivity(0), rec.input_energy(0))
    assert torch.allclose(sal, 0.5 * want[:, None] * energy[None] * lin.weight.detach() ** 2)


def test_output_sensitivity_says_when_nothing_was_recorded():
    rec = OutputSensitivity([nn.Linear(2, 2)])
    with pytest.raises(ValueError, match="no gradient"):
        rec.sensitivity(0)


def test_layer_sparsities_hits_the_target_and_respects_the_spread():
    torch.manual_seed(0)
    sal = [torch.rand(100, 50), torch.rand(50, 50) * 10, torch.rand(200, 10) * 0.1]
    sizes = [s.numel() for s in sal]
    for spread in (0.0, 0.1, 0.5):
        sp = layer_sparsities(sal, 0.6, spread=spread)
        assert sum(n * f for n, f in zip(sizes, sp, strict=True)) / sum(sizes) == pytest.approx(
            0.6, abs=2e-3
        )
        assert all(0.6 - spread - 1e-9 <= f <= 0.6 + spread + 1e-9 for f in sp)
    sp = layer_sparsities(sal, 0.6, spread=0.5)
    assert sp[2] > sp[0] > sp[1]  # the least salient layer loses the most


def test_layer_sparsities_takes_a_generator():
    torch.manual_seed(0)
    sal = [torch.rand(100, 50), torch.rand(50, 50) * 10, torch.rand(200, 10) * 0.1]
    assert layer_sparsities(iter(sal), 0.6, spread=0.5) == layer_sparsities(sal, 0.6, spread=0.5)
    with pytest.raises(ValueError, match="at least one saliency"):
        layer_sparsities(iter([]), 0.6)


def test_layer_sparsities_matches_the_experiment_it_came_from():
    ref = pytest.importorskip("experiments.topology.criteria").layer_sparsities

    torch.manual_seed(1)
    sal = [torch.rand(30, 20), torch.rand(10, 20) * 3]
    got = layer_sparsities(sal, 0.5)
    want = ref({"a": sal[0], "b": sal[1]}, {"a": 600, "b": 200}, 0.5)
    assert got == pytest.approx([want["a"], want["b"]])

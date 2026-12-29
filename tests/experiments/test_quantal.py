import torch

from experiments.quantal.run import bits_per_weight, fake_quant


def test_fake_quant_keeps_zeros_uses_the_grid_and_passes_gradients_straight():
    torch.manual_seed(0)
    w = torch.randn(8, 256)
    w[w.abs() < 0.5] = 0
    w.requires_grad_(True)
    q = fake_quant(w, 4, 128)
    assert torch.equal(q[w == 0], torch.zeros_like(q[w == 0]))
    for g in q.detach().reshape(8, 2, 128).unbind(1):
        for row in g:
            assert row.unique().numel() <= 15  # -7..7
    assert (q - w).abs().max() <= w.abs().max() / 7 / 2 + 1e-6
    q.sum().backward()
    assert torch.equal(w.grad, torch.ones_like(w))


def test_bits_per_weight():
    assert bits_per_weight(0.0, None, 128, False)["total"] == 16.0
    assert bits_per_weight(0.0, 4, 128, False)["total"] == 4.125
    assert bits_per_weight(1e-4, 4, 128, False)["mask"] == 0.0  # stray exact zeros: no mask
    # Every original group keeps its fp16 scale, however many of its weights were pruned.
    assert abs(bits_per_weight(0.7, 4, 128, True)["total"] - (0.3 * 4 + 16 / 128 + 1)) < 1e-12
    assert bits_per_weight(0.5, 4, 128, True)["total"] == (64 * 4 + 16 + 128) / 128


def test_fake_quant_pads_a_partial_last_group():
    w = torch.randn(3, 200)
    q = fake_quant(w, 4, 128)
    assert q.shape == w.shape
    assert torch.allclose(q[:, :128], fake_quant(w[:, :128], 4, 128))
    assert torch.allclose(q[:, 128:], fake_quant(w[:, 128:], 4, 72))

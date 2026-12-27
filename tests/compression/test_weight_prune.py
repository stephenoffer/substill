import pytest
import torch

from substill.compression.weight_prune import prune_weights, weight_energy


def data(seed=0, rows=4096, cols=64, out=32):
    g = torch.Generator().manual_seed(seed)
    mix = torch.randn(cols, cols, generator=g) / cols**0.5
    x = torch.randn(rows, cols, generator=g) @ mix + 0.3 * torch.randn(rows, cols, generator=g)
    x[:, :8] *= 4  # some inputs carry far more signal than others
    w = torch.randn(out, cols, generator=g)
    return x, w, x.T @ x / rows


def error(x, w, new):
    return ((x @ (w - new).T) ** 2).mean().item()


@pytest.mark.parametrize("how", ["refit", "energy", "magnitude", "random"])
def test_every_row_meets_the_sparsity(how):
    x, w, gram = data()
    new = prune_weights(w, gram, 0.5, how=how)
    assert ((new == 0).sum(1) == 32).all()


def test_two_four_pattern():
    x, w, gram = data()
    new = prune_weights(w, gram, n=2, m=4)
    assert ((new.reshape(32, -1, 4) != 0).sum(-1) <= 2).all()


def test_refit_beats_choice_alone_and_magnitude():
    x, w, gram = data()
    errs = {
        h: error(x, w, prune_weights(w, gram, 0.5, how=h))
        for h in ("refit", "energy", "magnitude", "random")
    }
    assert errs["refit"] < errs["energy"] < errs["magnitude"] < errs["random"]


@pytest.mark.parametrize("pattern", [{"sparsity": 0.5}, {"n": 2, "m": 4}])
def test_a_singular_gram_does_not_leave_the_refit_worse_than_a_plain_cut(pattern):
    # A LayerNorm with zero bias centres its output: every input vector sums to zero and the
    # Gram matrix is singular. The block's mask, chosen before the updates, then fit the
    # updated weights badly enough to lose to a magnitude cut.
    g = torch.Generator().manual_seed(0)
    x = torch.randn(80, 16, generator=g) @ torch.randn(16, 16, generator=g)
    x = x - x.mean(1, keepdim=True)
    w = torch.randn(48, 16, generator=g)
    gram = x.T @ x
    refit = prune_weights(w, gram, how="refit", **pattern)
    plain = prune_weights(w, gram, how="energy", **pattern)
    magnitude = prune_weights(w, gram, how="magnitude", **pattern)
    damped = gram + 0.01 * gram.diagonal().mean() * torch.eye(16)

    def cost(new):
        d = new - w
        return ((d @ damped) * d).sum(1)

    assert (cost(refit) <= cost(plain) * (1 + 1e-5)).all()
    assert error(x, w, refit) < error(x, w, magnitude)


def test_weights_on_a_dead_input_go_first():
    x, w, gram = data()
    x[:, 10] = 0
    gram = x.T @ x / len(x)
    w[:, 10] = 100.0  # large, but its input never fires
    assert (weight_energy(w, gram)[:, 10] == 0).all()
    for how in ("refit", "energy"):
        assert (prune_weights(w, gram, 0.1, how=how)[:, 10] == 0).all()
    assert (prune_weights(w, gram, 0.1, how="magnitude")[:, 10] != 0).all()


def test_rejects_bad_arguments():
    x, w, gram = data()
    with pytest.raises(ValueError):
        prune_weights(w, gram, 1.0)
    with pytest.raises(ValueError):
        prune_weights(w, gram, n=2, m=5)
    with pytest.raises(ValueError):
        prune_weights(w, gram, how="nope")


def test_rank_deficient_gram():
    x, w, _ = data(rows=16)  # fewer calibration rows than inputs: the Gram matrix is singular
    gram = x.T @ x / len(x)
    new = prune_weights(w, gram, 0.5)
    assert torch.isfinite(new).all() and ((new == 0).sum(1) == 32).all()

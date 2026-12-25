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

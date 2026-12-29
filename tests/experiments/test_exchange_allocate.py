"""experiments/exchange: per-layer widths maximize the additive score under the budget."""

import itertools

import pytest
import torch

from experiments.exchange.allocate import allocate_neurons


def test_allocate_neurons():
    torch.manual_seed(1)
    scores = torch.rand(4, 8)
    out = allocate_neurons(scores, 4, alignment=2, spread=0.25)
    assert sum(out) == 16 and set(out) <= {2, 4, 6}

    def objective(ks):
        return sum(float(row.topk(k).values.sum()) for row, k in zip(scores, ks, strict=True))

    assert objective(out) == max(
        objective(ks) for ks in itertools.product([2, 4, 6], repeat=4) if sum(ks) == 16
    )
    assert allocate_neurons(torch.ones(3, 8), 4, alignment=2, spread=1) == [4] * 3
    assert allocate_neurons(scores, 4, spread=0) == [4] * 4
    for args in [{"keep": 3, "alignment": 2}, {"keep": 0}, {"keep": 4, "spread": -1}]:
        with pytest.raises(ValueError):
            allocate_neurons(scores, **args)
    with pytest.raises(ValueError):
        allocate_neurons(-scores, 4)

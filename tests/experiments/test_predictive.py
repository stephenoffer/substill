import torch
from torch import nn

from experiments.predictive.run import attach, rank_for, split


def test_split_beats_sparse_alone_and_keeps_its_budget():
    torch.manual_seed(0)
    lowrank = torch.randn(32, 4) @ torch.randn(4, 48)
    w = lowrank + 0.1 * torch.randn(32, 48)
    x = torch.randn(500, 48) * torch.linspace(0.2, 2, 48)
    gram = (x.T @ x).double()
    a, b, s = split(w, gram, len(x), rank=4, sparsity=0.75)
    assert a.shape == (32, 4) and b.shape == (4, 48)
    assert ((s == 0).sum(1) == 36).all()  # 75% of each row's 48 inputs
    from substill.compression.weight_prune import prune_weights

    alone = prune_weights(w, gram, 0.75, how="refit").float()
    err = lambda m: ((x @ (w - m).T) ** 2).mean()  # noqa: E731
    assert err(a @ b + s) < 0.1 * err(alone)


def test_attach_adds_the_low_rank_path_and_rank_matches_the_budget():
    lin = nn.Linear(6, 4, bias=False)
    a, b = torch.randn(4, 2), torch.randn(2, 6)
    attach(lin, a, b)
    x = torch.randn(3, 6)
    assert torch.allclose(lin(x), x @ (lin.weight + a @ b).T, atol=1e-5)
    assert {n for n, _ in lin.named_parameters()} == {"weight", "lr_a", "lr_b"}
    big = nn.Linear(8192, 2048, bias=False)
    assert rank_for(big, 0.2, 0.3) == round(0.2 * 0.3 * 2048 * 8192 / (2048 + 8192))

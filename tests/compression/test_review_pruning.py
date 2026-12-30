"""Review fixes to the pruning stack: precision, damping, nested blocks and padding."""

import copy

import pytest
import torch
from torch import nn

from substill.compression.recipe import prune
from substill.compression.weight_prune import prune_refit, prune_weights


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def _bf16_autocast():
    return torch.autocast("cpu", dtype=torch.bfloat16)


# -- full precision under autocast ----------------------------------------------------------


def test_prune_refit_runs_at_full_precision_under_autocast():
    x = torch.randn(1024, 256) @ torch.randn(256, 256) / 16 + 3.0
    gram, w = x.T @ x, torch.randn(32, 256)
    plain = prune_refit(w, gram, 0.5)
    with _bf16_autocast():
        assert torch.equal(prune_refit(w, gram, 0.5), plain)


def test_prune_measures_and_refits_at_full_precision_under_autocast():
    # The first matrix reads the raw input, so autocast changes nothing it should see: its Gram
    # and refit must come out as they do without autocast. The last matrix is the head.
    model = nn.Sequential(nn.Linear(256, 8), nn.ReLU(), nn.Linear(8, 4))
    calib = [torch.randn(512, 256) + 3.0 for _ in range(2)]
    a, b = copy.deepcopy(model), copy.deepcopy(model)
    prune(a, calib, 0.5)
    with _bf16_autocast():
        prune(b, calib, 0.5)
    assert torch.equal(a[0].weight, b[0].weight)


# -- damping from the inputs that fired -----------------------------------------------------


def test_prune_refit_does_not_depend_on_the_grams_scale_when_inputs_never_fired():
    # A Gram given as a mean over many rows of small activations, rather than a sum, must not
    # change the cut. A power of two scales every floating-point step exactly.
    x = torch.randn(4096, 64) @ torch.randn(64, 64) * 0.1
    x[:, :16] = 0  # inputs that never fire
    gram, w = x.T @ x, torch.randn(32, 64)
    for pattern in ({"sparsity": 0.5}, {"n": 2, "m": 4}):
        assert torch.equal(
            prune_weights(w, gram, **pattern), prune_weights(w, gram * 2.0**-24, **pattern)
        )


@pytest.mark.parametrize("pattern", [{"sparsity": 0.75}, {"n": 2, "m": 4}])
def test_the_row_guard_judges_on_the_damping_the_refit_used(pattern):
    # Centred inputs (a LayerNorm with zero bias) give a singular Gram, where a refitted row can
    # lose to the plain cut; half the inputs never fire. Each row must end as whichever of the
    # two does better on the damped objective the refit minimizes, with the damping taken over
    # the inputs that fired.
    g = torch.Generator().manual_seed(6)
    x = torch.randn(80, 16, generator=g) @ torch.randn(16, 16, generator=g)
    x = x - x.mean(1, keepdim=True)
    x[:, :8] = 0
    w = torch.randn(48, 16, generator=g)
    gram = x.T @ x
    refit = prune_weights(w, gram, how="refit", **pattern)
    plain = prune_weights(w, gram, how="energy", **pattern)
    diag = gram.diagonal()
    damped = (gram + 0.01 * diag[diag > 0].mean() * torch.eye(16)).double()

    def cost(new):
        d = (new - w).double()
        return ((d @ damped) * d).sum(1)

    assert (cost(refit) <= cost(plain) * (1 + 1e-6)).all()

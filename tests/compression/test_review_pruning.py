"""Review fixes to the pruning stack: precision, damping, nested blocks and padding."""

import copy

import pytest
import torch
from torch import nn

from substill.compression.recipe import prune
from substill.compression.weight_prune import prune_refit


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

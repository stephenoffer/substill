"""Teacher correction reduces LM loss on a tiny corpus."""

from __future__ import annotations

from functools import partial

import pytest
import torch

from substill.training.teacher_correction import correct_teacher
from tests.helpers import tiny_gpt2

_toy_gpt2 = partial(tiny_gpt2, vocab=40, n_embd=16, n_head=2, n_inner=32, pad_token_id=None)


def test_correct_teacher_reduces_loss():
    model = _toy_gpt2()
    torch.manual_seed(0)
    B = 2
    T = 8
    # Same tokens repeated — easy to memorize.
    tokens = torch.randint(5, 30, (B, T))
    loader = [{"input_ids": tokens, "labels": tokens}] * 20
    before_params = [p.detach().clone() for p in model.parameters()]
    stats = correct_teacher(model, loader, steps=10, lr=1e-3)
    assert stats["steps"] > 0
    assert stats["final_loss"] <= stats["initial_loss"] + 1e-3
    # Teacher weights changed in place.
    changed = any(
        not torch.equal(b, a) for b, a in zip(before_params, model.parameters(), strict=False)
    )
    assert changed


def test_a_short_loader_is_cycled_to_the_requested_steps():
    """Asking for more steps than the loader holds runs them all, re-reading the loader."""
    model = _toy_gpt2()
    torch.manual_seed(0)
    tokens = torch.randint(5, 30, (2, 8))
    loader = [{"input_ids": tokens}] * 3
    assert correct_teacher(model, loader, steps=7, lr=1e-4)["steps"] == 7
    assert correct_teacher(model, loader, steps=4, lr=1e-4, grad_accum=2)["steps"] == 4


def test_a_frozen_teacher_is_corrected_and_stays_frozen():
    """A teacher is usually frozen; correcting it must still train it, then leave it frozen."""
    model = _toy_gpt2().requires_grad_(False)
    torch.manual_seed(0)
    tokens = torch.randint(5, 30, (2, 8))
    before = [p.detach().clone() for p in model.parameters()]
    stats = correct_teacher(model, [{"input_ids": tokens}] * 2, steps=2, lr=1e-3)
    assert stats["steps"] == 2
    assert any(not torch.equal(b, p) for b, p in zip(before, model.parameters(), strict=True))
    assert not any(p.requires_grad for p in model.parameters())
    assert all(p.grad is None for p in model.parameters())


def test_an_empty_loader_is_an_error():
    with pytest.raises(ValueError, match="no batches"):
        correct_teacher(_toy_gpt2(), [], steps=3)

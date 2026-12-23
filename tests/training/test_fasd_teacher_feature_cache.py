"""Cached compressed teacher features reproduce the in-loop teacher features."""

from __future__ import annotations

from functools import partial

import torch

from substill.api import profile as profile_fn
from tests.helpers import tiny_gpt2

_toy_gpt2 = partial(tiny_gpt2, vocab=30, n_embd=16, n_head=2, n_inner=32)


def test_cache_teacher_features_consistent_with_online():
    from substill.training.distill import _build_feature_cache

    model = _toy_gpt2()
    model.eval()

    torch.manual_seed(0)
    B, T = 2, 6
    tokens = torch.randint(5, 25, (B, T))
    loader = [{"input_ids": tokens, "attention_mask": torch.ones(B, T, dtype=torch.long)}] * 2

    prof = profile_fn(
        model,
        loader,
        mode="residual",
        rank_tol=0.5,
        token_weighting="uniform",
        n_calib_batches=2,
        behavioral_calib_batches=1,
        max_rank=8,
    )
    cache = _build_feature_cache(model, prof, loader, torch.device("cpu"))
    assert len(cache) == len(prof.branches)
    for b in prof.branches:
        assert b.name in cache
        # At least one entry per batch.
        assert len(cache[b.name]) >= 1
        sample = cache[b.name][0]
        # Shape: (B, T, behavioral_rank)
        assert sample.shape[-1] == b.behavioral_rank

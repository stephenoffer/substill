"""Small models and batches shared by the test suite.

Each builder draws from the global RNG exactly as the per-file copies it replaced did, so a
seeded test builds the same model and data as before.
"""

from __future__ import annotations

import pytest
import torch


def tiny_gpt2(*, vocab=64, positions=16, n_embd=32, n_layer=2, n_head=4, n_inner=None,
              pad_token_id=0):
    """A small ``GPT2LMHeadModel``; skips the calling test when transformers is missing."""
    transformers = pytest.importorskip("transformers")
    cfg = transformers.GPT2Config(vocab_size=vocab, n_positions=positions, n_embd=n_embd,
                                  n_layer=n_layer, n_head=n_head,
                                  n_inner=4 * n_embd if n_inner is None else n_inner)
    if pad_token_id is not None:
        cfg.pad_token_id = pad_token_id
    return transformers.GPT2LMHeadModel(cfg)


def lm_batches(n=8, B=2, T=8, vocab=64, *, labels=False):
    """``n`` dict batches of random token ids, seeded; ``labels`` repeats the ids if asked."""
    torch.manual_seed(0)
    out = []
    for _ in range(n):
        tok = torch.randint(5, vocab - 1, (B, T))
        batch = {"input_ids": tok, "attention_mask": torch.ones(B, T, dtype=torch.long)}
        if labels:
            batch["labels"] = tok
        out.append(batch)
    return out


def orthonormal(d, k):
    """A random ``(d, k)`` matrix with orthonormal columns."""
    return torch.linalg.qr(torch.randn(d, k))[0]

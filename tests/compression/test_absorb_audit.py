"""CPI's head geometry and calibration statistics (substill.compression.cpi)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")

from substill.compression.cpi import (  # noqa: E402
    _accumulate_group_covariances,
    cpi_rank_map,
)


def test_cpi_rank_map_shrinks_the_teachers_own_head_width():
    """Qwen3 and Mistral-Nemo set ``head_dim`` apart from ``hidden_size / H``; the ratio applies
    to that head width (16 here), not to 32 / 4 = 8. The residual (and the q rank that drives
    the residual fallback) shrinks by the same ratio, 32 -> 16, which is how the width pruner
    reads the 8-wide head back."""
    cfg = SimpleNamespace(
        num_attention_heads=4,
        num_key_value_heads=2,
        hidden_size=32,
        intermediate_size=64,
        head_dim=16,
    )
    kinds = ("attn.q", "attn.k", "ffn.up")
    profile = SimpleNamespace(branches=[SimpleNamespace(name=k, kind=k) for k in kinds])
    rm = cpi_rank_map(SimpleNamespace(config=cfg), profile, head_dim_ratio=0.5)
    assert rm == {"attn.q": 32 * 8 // 16, "attn.k": 2 * 8, "ffn.up": 32}


def test_group_covariances_skip_padding():
    """A right-padded batch gives the covariances of its real tokens alone: the same as the
    unpadded sequences."""
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )
    teacher = LlamaForCausalLM(cfg).eval()
    ids = torch.randint(0, 60, (2, 12))
    mask = torch.ones_like(ids)
    mask[1, 5:] = 0
    padded = _accumulate_group_covariances(teacher, [{"input_ids": ids, "attention_mask": mask}])
    split = _accumulate_group_covariances(
        teacher, [{"input_ids": ids[:1]}, {"input_ids": ids[1:, :5]}]
    )
    for p, s in zip(padded, split, strict=True):  # the joint moment, then the value moment
        for i in p:
            assert torch.allclose(p[i], s[i], rtol=1e-4, atol=1e-5), i


def test_ov_align_init_skips_padding(monkeypatch):
    """`apply_ov_align_init` decomposes the value covariance of the real tokens alone. Its
    eigenvectors are not compared: with fewer tokens than a head is wide they are arbitrary."""
    import copy

    from transformers import LlamaConfig, LlamaForCausalLM

    import substill
    from substill.compression.cpi import apply_ov_align_init
    from tests.helpers import lm_batches

    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    teacher = LlamaForCausalLM(cfg).eval()
    pipe = substill.FSDPipeline(teacher, config=substill.FSDConfig(template="llama"))
    pipe.run_profile(lm_batches())
    pipe.config.rank_map = cpi_rank_map(teacher, pipe.profile, head_dim_ratio=0.5)
    student = pipe.build()

    decomposed: list[torch.Tensor] = []
    eigh = torch.linalg.eigh
    monkeypatch.setattr(torch.linalg, "eigh", lambda A: decomposed.append(A.clone()) or eigh(A))

    def covariances(batches):
        decomposed.clear()
        apply_ov_align_init(copy.deepcopy(student), teacher, pipe.profile, batches)
        return list(decomposed)

    ids = torch.randint(0, 60, (2, 12))
    mask = torch.ones_like(ids)
    mask[1, 5:] = 0
    padded = covariances([{"input_ids": ids, "attention_mask": mask}])
    split = covariances([{"input_ids": ids[:1]}, {"input_ids": ids[1:, :5]}])
    assert len(padded) == len(split) > 0
    for a, b in zip(padded, split, strict=True):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-5)

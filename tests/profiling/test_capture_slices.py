"""capture() on a profile made from sliced branches the caller supplied.

Autodetected fused slices (GPT-2 ``c_attn`` q/k/v) follow the captured model's own layout;
every other slice is captured at the offsets it was profiled at.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

import substill
from substill.autodetect import BranchSpec
from tests.helpers import tiny_gpt2


class _FusedQKV(nn.Module):
    """A model no detector recognises, with a fused projection."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(50, 16)
        self.qkv = nn.Linear(16, 48)
        self.head = nn.Linear(48, 50)

    def forward(self, input_ids):
        return self.head(torch.tanh(self.qkv(self.emb(input_ids))))


def _captured(model, profile, batch):
    """What capture() hands back, next to the hooked modules' full outputs."""
    outputs = {}
    handles = [
        model.get_submodule(b.module_path).register_forward_hook(
            lambda _m, _i, out, path=b.module_path: outputs.__setitem__(path, out)
        )
        for b in profile.branches
    ]
    try:
        with torch.no_grad(), substill.capture(model, profile) as hidden:
            model(**batch)
    finally:
        for h in handles:
            h.remove()
    return hidden, outputs


def test_custom_slices_on_an_unrecognised_model_are_captured_at_their_offsets():
    torch.manual_seed(0)
    model = _FusedQKV().eval()
    batch = {"input_ids": torch.randint(0, 50, (2, 8))}
    specs = [
        BranchSpec("q", "qkv", "attn.q", slice=(0, 16)),
        BranchSpec("v", "qkv", "attn.v", slice=(32, 48)),
    ]
    prof = substill.profile(model, [batch], branches=specs, max_rank=4)
    hidden, outputs = _captured(model, prof, batch)
    torch.testing.assert_close(hidden["q"], outputs["qkv"][..., 0:16])
    torch.testing.assert_close(hidden["v"], outputs["qkv"][..., 32:48])


def test_a_custom_named_slice_on_gpt2_is_captured_at_its_offsets():
    torch.manual_seed(0)
    model = tiny_gpt2(n_layer=1).eval()
    batch = {"input_ids": torch.randint(5, 60, (2, 8))}
    spec = BranchSpec("my_k", "transformer.h.0.attn.c_attn", "attn.k", slice=(32, 64))
    prof = substill.profile(model, [batch], branches=[spec], max_rank=4)
    hidden, outputs = _captured(model, prof, batch)
    torch.testing.assert_close(hidden["my_k"], outputs["transformer.h.0.attn.c_attn"][..., 32:64])


@pytest.mark.parametrize("width", [32, 16])
def test_autodetected_gpt2_slices_still_follow_the_captured_models_layout(width):
    torch.manual_seed(0)
    batch = {"input_ids": torch.randint(5, 60, (2, 8))}
    prof = substill.profile(tiny_gpt2(n_layer=1).eval(), [batch], max_rank=4)
    model = tiny_gpt2(n_layer=1, n_embd=width).eval()
    hidden, outputs = _captured(model, prof, batch)
    fused = outputs["transformer.h.0.attn.c_attn"]
    for i, part in enumerate("qkv"):
        torch.testing.assert_close(
            hidden[f"transformer.h.0.attn.{part}"], fused[..., i * width : (i + 1) * width]
        )

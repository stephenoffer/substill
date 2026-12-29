"""The junk survey rebuilds fused MoE experts from per-expert linear layers to prune them; the
rebuilt model must compute exactly what the original does."""

from __future__ import annotations

import pytest
import torch

transformers = pytest.importorskip("transformers")
from scripts.junk.llm_weights import LinearExperts, linears, unfuse_experts  # noqa: E402

SMALL = {
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 16,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "max_position_embeddings": 32,
}


@pytest.mark.parametrize(
    "config",
    [
        lambda: transformers.OlmoeConfig(**SMALL, num_experts=6, num_experts_per_tok=2),
        lambda: transformers.MixtralConfig(**SMALL, num_local_experts=6, num_experts_per_tok=2),
        lambda: transformers.Qwen2MoeConfig(
            **SMALL,
            num_experts=6,
            num_experts_per_tok=2,
            moe_intermediate_size=8,
            shared_expert_intermediate_size=16,
        ),
    ],
)
def test_unfused_experts_compute_the_same_model(config):
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(config()).eval()
    fused = any(
        isinstance(getattr(m, "gate_up_proj", None), torch.nn.Parameter)
        and m.gate_up_proj.dim() == 3
        for m in model.modules()
    )
    if not fused:  # transformers before 5 keeps each expert as its own linear layers
        pytest.skip("this transformers version does not fuse experts: nothing to unfuse")
    x = torch.randint(0, 64, (2, 12))
    with torch.no_grad():
        want = model(x).logits
        assert unfuse_experts(model) == 2
        got = model(x).logits
    torch.testing.assert_close(got, want)
    layer = model.model.layers[0]
    experts = next(m for m in layer.modules() if isinstance(m, LinearExperts))
    pruned = {id(m) for m in linears(layer)}
    assert all(id(m) in pruned for m in [*experts.gate_up, *experts.down])
    assert not any(m.out_features == 1 for m in linears(layer))

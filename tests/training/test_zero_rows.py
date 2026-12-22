"""All-zero embedding rows must not overflow the step (llama-160m's BOS row is all zero)."""

import pytest
import torch

transformers = pytest.importorskip("transformers")

from substill.util.zero_rows import freeze_zero_embedding_rows  # noqa: E402


def _model():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=50,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=4,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
    )
    m = LlamaForCausalLM(cfg)
    with torch.no_grad():
        m.model.embed_tokens.weight[1] = 0.0
    return m


def _grads(m):
    ids = torch.tensor([[1, 5, 7, 9, 11, 13], [1, 2, 3, 4, 5, 6]])
    target = torch.randn(2, 6, 50, generator=torch.Generator().manual_seed(1)).softmax(-1)
    loss = -(target * m(ids).logits.log_softmax(-1)).sum(-1).mean()
    loss.backward()
    return {n: p.grad.clone() for n, p in m.named_parameters()}


def test_zero_row_gradient_explodes_without_the_guard_and_is_held_with_it():
    plain = _grads(_model())
    row = plain["model.embed_tokens.weight"][1].norm()
    others = plain["model.embed_tokens.weight"][2:].norm(dim=1).median()
    assert row > 1e6 * others, (row, others)  # the mechanism the guard exists for

    m = _model()
    with pytest.warns(RuntimeWarning, match="token 1"):
        assert freeze_zero_embedding_rows(m) is not None
    held = _grads(m)
    assert not held["model.embed_tokens.weight"][1].any()
    for name, g in plain.items():
        if name == "model.embed_tokens.weight":
            torch.testing.assert_close(held[name][2:], g[2:])
            torch.testing.assert_close(held[name][0], g[0])
        else:
            torch.testing.assert_close(held[name], g)


def test_no_zero_rows_means_no_hook():
    m = _model()
    with torch.no_grad():
        m.model.embed_tokens.weight[1] = 1.0
    assert freeze_zero_embedding_rows(m) is None


def test_lrd_keeps_a_zero_teacher_row_zero():
    from transformers import LlamaConfig, LlamaForCausalLM

    import substill

    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=8,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    teacher = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():
        teacher.model.embed_tokens.weight[1] = 0.0
    gen = torch.Generator().manual_seed(2)
    data = []
    for _ in range(6):
        ids = torch.randint(2, 64, (2, 12), generator=gen)
        ids[:, 0] = 1
        data.append({"input_ids": ids})
    config = substill.LRDConfig.for_ratio(
        teacher, width_ratio=0.5, steps=6, calib_batches=2, device="cpu"
    )
    with pytest.warns(RuntimeWarning, match="token 1"):
        result = substill.learned_restriction_distill(teacher, data, config=config)
    assert not result.student.model.embed_tokens.weight[1].any()
    assert all(torch.isfinite(torch.tensor(h["kd"])) for h in result.history)

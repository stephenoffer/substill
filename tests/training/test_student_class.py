"""A student is the teacher's own class, with the teacher's non-size settings."""

from __future__ import annotations

import pytest
import torch

transformers = pytest.importorskip("transformers")

from substill import LearnedRestriction, LRDConfig, build_student, profile  # noqa: E402


def _batches(vocab=61, n=4):
    torch.manual_seed(1)
    return [{"input_ids": torch.randint(0, vocab, (2, 12))} for _ in range(n)]


def _mistral(**kw):
    torch.manual_seed(0)
    cfg = transformers.MistralConfig(
        **kw,
        vocab_size=61,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        sliding_window=8,
        bos_token_id=3,
        eos_token_id=4,
        tie_word_embeddings=False,
    )
    return transformers.MistralForCausalLM(cfg).eval()


def test_lrd_gives_a_mistral_teacher_a_mistral_student_that_folds_exactly():
    t = _mistral()
    lrd = LearnedRestriction(t, LRDConfig.for_ratio(t, 0.5, steps=2, calib_batches=3, device="cpu"))
    lrd.prepare(_batches()).fit(_batches())
    student = lrd.fold()
    assert type(student) is transformers.MistralForCausalLM
    assert student.config.sliding_window == 8 and student.config.eos_token_id == 4
    ids = _batches()[0]["input_ids"]
    with torch.no_grad():
        a, b = lrd.restricted(ids).logits, student(input_ids=ids).logits
    assert torch.allclose(a, b, atol=1e-4, rtol=1e-4), (a - b).abs().max()


def test_build_student_keeps_the_teacher_s_class_and_settings():
    t = _mistral()
    prof = profile(
        t,
        _batches(),
        rank_tol=0.5,
        n_calib_batches=2,
        behavioral_calib_batches=1,
        max_rank=16,
    )
    student = build_student(t, prof, arch_multiplier=0.5)
    assert type(student) is transformers.MistralForCausalLM
    assert student.config.sliding_window == 8 and student.config.bos_token_id == 3


@pytest.mark.parametrize("attn", [None, "eager", "sdpa"])
def test_a_student_runs_the_teacher_s_attention_implementation(attn):
    from substill.util.hf import student_like

    t = _mistral() if attn is None else _mistral(attn_implementation=attn)
    student = student_like(t, hidden_size=16, head_dim=8)
    assert student.config._attn_implementation == t.config._attn_implementation


def test_a_qwen2_student_keeps_its_attention_biases():
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(
        vocab_size=61,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    t = transformers.Qwen2ForCausalLM(cfg).eval()
    for layer in t.model.layers:
        layer.self_attn.q_proj.bias.data.normal_()
    prof = profile(
        t,
        _batches(),
        rank_tol=0.5,
        n_calib_batches=2,
        behavioral_calib_batches=1,
        max_rank=16,
    )
    student = build_student(t, prof, arch_multiplier=0.5)
    assert type(student) is transformers.Qwen2ForCausalLM
    assert student.model.layers[0].self_attn.q_proj.bias.abs().sum() > 0  # absorbed, not dropped


def test_lrd_refuses_gemma_rather_than_mis_restricting_it():
    cfg = transformers.GemmaConfig(
        vocab_size=61,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    with pytest.raises(NotImplementedError, match="Gemma"):
        LRDConfig.for_ratio(transformers.GemmaForCausalLM(cfg), 0.5)

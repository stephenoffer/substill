"""Correctness of the Llama absorb path (substill.compression.llama_absorb).

This path exists to falsify the GPT-2 residual-basis finding on a model with RMSNorm and
untied embeddings, so its own correctness has to be beyond doubt: if the gamma fold
changed the teacher's function, or full-width absorption did not reproduce it, the
comparison it supports would be meaningless.
"""

from __future__ import annotations

import pytest
import torch

transformers = pytest.importorskip("transformers")
# Qwen3 arrived in transformers 4.51; the oldest version the package supports predates it.
QWEN3 = ["qwen3"] if hasattr(transformers, "Qwen3Config") else []

from substill.compression.llama_absorb import (  # noqa: E402
    absorb_llama,
    build_narrow_llama,
    gamma_fold_llama,
    llama_residual_second_moment,
    rms_gain,
)


@pytest.fixture(scope="module")
def tiny():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=32,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(cfg).eval()
    # Non-trivial RMSNorm gains, else the fold is vacuous.
    for layer in model.model.layers:
        layer.input_layernorm.weight.data.normal_(1.0, 0.2)
        layer.post_attention_layernorm.weight.data.normal_(1.0, 0.2)
    model.model.norm.weight.data.normal_(1.0, 0.2)
    calib = [{"input_ids": torch.randint(0, 60, (2, 16))} for _ in range(2)]
    return model, calib


def test_gamma_fold_preserves_logits(tiny):
    model, calib = tiny
    folded = gamma_fold_llama(model)
    ids = calib[0]["input_ids"]
    with torch.no_grad():
        a, b = model(input_ids=ids).logits, folded(input_ids=ids).logits
    assert torch.allclose(a, b, atol=1e-4), (a - b).abs().max()
    for layer in folded.model.layers:
        assert torch.allclose(
            layer.input_layernorm.weight, torch.ones_like(layer.input_layernorm.weight)
        )
        assert torch.allclose(
            layer.post_attention_layernorm.weight,
            torch.ones_like(layer.post_attention_layernorm.weight),
        )
    assert torch.allclose(folded.model.norm.weight, torch.ones_like(folded.model.norm.weight))


def test_gamma_fold_does_not_mutate_the_original(tiny):
    model, calib = tiny
    before = model.model.layers[0].input_layernorm.weight.detach().clone()
    gamma_fold_llama(model)
    assert torch.equal(model.model.layers[0].input_layernorm.weight, before)


def _family(name):
    """A tiny random teacher of a Llama-family class, with every part `absorb_llama` must carry:
    Qwen2's q/k/v biases, Qwen3's per-head q_norm/k_norm, and Llama's optional biases."""
    import transformers

    cls, extra = {
        "llama": ("Llama", {}),
        "llama_biased": ("Llama", {"attention_bias": True, "mlp_bias": True}),
        "qwen2": ("Qwen2", {}),
        "qwen3": ("Qwen3", {}),
    }[name]
    torch.manual_seed(0)
    cfg = getattr(transformers, f"{cls}Config")(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=32,
        tie_word_embeddings=False,
        **extra,
    )
    model = getattr(transformers, f"{cls}ForCausalLM")(cfg).eval()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith("bias"):
                p.normal_(0.0, 0.5)
            elif "norm" in n:
                p.normal_(1.0, 0.3)
    return model


@pytest.mark.parametrize("family", ["llama", "llama_biased", "qwen2", *QWEN3])
def test_full_width_absorb_reproduces_the_teacher(tiny, family):
    """k == hidden and interm == intermediate: every basis is the identity, so the
    absorbed student must be the folded teacher bit-for-bit.

    Qwen2's q/k/v biases and Qwen3's q_norm/k_norm used to be left at their initial values:
    the student was off by 0.47 and 0.11 in the logits at full width."""
    model, calib = tiny
    if family != "llama":
        model = _family(family)
    folded = gamma_fold_llama(model)
    d, di = folded.config.hidden_size, folded.config.intermediate_size
    student = build_narrow_llama(
        folded, d, di, folded.config.num_attention_heads, folded.config.num_key_value_heads
    )
    assert type(student) is type(model)
    absorb_llama(
        folded,
        student,
        torch.eye(d),
        [torch.eye(di)] * folded.config.num_hidden_layers,
        norm_gain=1.0,
    )
    ids = calib[0]["input_ids"]
    with torch.no_grad():
        a, b = folded(input_ids=ids).logits, student.eval()(input_ids=ids).logits
    assert torch.allclose(a, b, atol=1e-4), (a - b).abs().max()


@pytest.mark.parametrize("family", ["llama_biased", "qwen2", *QWEN3])
def test_narrow_absorb_keeps_the_leading_heads_extras(family):
    """At fewer heads a q/k/v bias keeps exactly the rows of the kept heads, and Qwen3's
    per-head norms (shared by every head) are copied as they are."""
    folded = gamma_fold_llama(_family(family))
    d, di = folded.config.hidden_size, folded.config.intermediate_size
    student = build_narrow_llama(folded, d // 2, di // 2, 2, 1)
    absorb_llama(folded, student, torch.eye(d)[:, : d // 2], [torch.eye(di)[:, : di // 2]] * 2)
    ta, sa = folded.model.layers[0].self_attn, student.model.layers[0].self_attn
    if family == "qwen3":
        assert torch.equal(sa.q_norm.weight, ta.q_norm.weight)
        assert torch.equal(sa.k_norm.weight, ta.k_norm.weight)
    else:
        assert torch.equal(sa.q_proj.bias, ta.q_proj.bias[:16])
        assert torch.equal(sa.k_proj.bias, ta.k_proj.bias[:8])
    with torch.no_grad():
        out = student.eval()(input_ids=torch.randint(0, 60, (2, 8))).logits
    assert torch.isfinite(out).all()


def test_statistics_read_the_mask_of_a_batch_encoding(tiny):
    """A tokenizer returns a BatchEncoding, a Mapping but not a dict; its padding must not be
    pooled either. Right padding: the same statistics as the unpadded sequences."""
    from transformers import BatchEncoding

    from substill.compression.llama_absorb import llama_norm_input_second_moments

    model, calib = tiny
    folded = gamma_fold_llama(model)
    ids = calib[0]["input_ids"]
    mask = torch.ones_like(ids)
    mask[1, 4:] = 0
    padded = [BatchEncoding({"input_ids": ids, "attention_mask": mask})]
    split = [{"input_ids": ids[:1]}, {"input_ids": ids[1:, :4]}]
    for stat in (llama_residual_second_moment, llama_norm_input_second_moments):
        a, b = stat(folded, padded, device="cpu"), stat(folded, split, device="cpu")
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-5), (stat.__name__, (a - b).abs().max())


def test_rms_gain_is_unity_at_full_width(tiny):
    model, calib = tiny
    folded = gamma_fold_llama(model)
    S = llama_residual_second_moment(folded, calib, device="cpu")
    assert rms_gain(S, torch.eye(folded.config.hidden_size)) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("basis", ["identity", "random_sel", "select", "pca"])
def test_narrow_absorb_is_finite_for_every_basis(tiny, basis):
    from substill.compression.seq_absorb import residual_basis

    model, calib = tiny
    folded = gamma_fold_llama(model)
    d, di = folded.config.hidden_size, folded.config.intermediate_size
    S = llama_residual_second_moment(folded, calib, device="cpu")
    V = residual_basis(S, d // 2, method=basis)
    student = build_narrow_llama(folded, d // 2, di // 2, 2, 1)
    absorb_llama(folded, student, V, [torch.eye(di)[:, : di // 2]] * 2, norm_gain=rms_gain(S, V))
    with torch.no_grad():
        out = student.eval()(input_ids=calib[0]["input_ids"]).logits
    assert torch.isfinite(out).all()


def test_student_keeps_the_teachers_head_dim(tiny):
    model, _ = tiny
    folded = gamma_fold_llama(model)
    student = build_narrow_llama(folded, 16, 32, 2, 1)
    t_hd = folded.config.hidden_size // folded.config.num_attention_heads
    assert student.config.head_dim == t_hd
    assert student.config.tie_word_embeddings is False


def test_hidden_states_last_is_post_final_norm(tiny):
    """As for GPT-2: `hidden_states[-1]` is `model.norm(...)` applied to the last layer's
    output. A fit that needs the last block's raw output must take it from a layer hook, not
    from there, or block L-1 is asked to emit a normalized state."""
    model, calib = tiny
    ids = calib[0]["input_ids"]
    with torch.no_grad():
        out = model(input_ids=ids, output_hidden_states=True)
    assert torch.allclose(model.lm_head(out.hidden_states[-1]), out.logits, atol=1e-4)
    assert len(out.hidden_states) == model.config.num_hidden_layers + 1

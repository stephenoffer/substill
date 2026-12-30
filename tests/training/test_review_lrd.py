"""Review fixes in Learned Restriction Distillation: which teachers it accepts, and its edges."""

from __future__ import annotations

import pytest
import torch

transformers = pytest.importorskip("transformers")

from substill.lrd import LearnedRestriction, LRDConfig  # noqa: E402

SMALL = {
    "vocab_size": 61,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 64,
    "tie_word_embeddings": False,
    "pad_token_id": 0,
}


def _tiny(family: str, **kw):
    """A small from-scratch ``<family>ForCausalLM`` with random norm gains; skips if absent."""
    model_cls = getattr(transformers, f"{family}ForCausalLM", None)
    if model_cls is None:
        pytest.skip(f"transformers {transformers.__version__} has no {family}")
    torch.manual_seed(0)
    model = model_cls(getattr(transformers, f"{family}Config")(**{**SMALL, **kw})).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name and name.endswith("weight"):
                p.uniform_(0.5, 1.5)
    return model


def _data(n=4):
    g = torch.Generator().manual_seed(1)
    return [{"input_ids": torch.randint(0, 61, (2, 12), generator=g)} for _ in range(n)]


def _full_width(teacher, steps=0):
    c = teacher.config
    cfg = LRDConfig(
        hidden=c.hidden_size,
        intermediate=c.intermediate_size,
        n_head=c.num_attention_heads,
        n_kv=c.num_key_value_heads,
        steps=steps,
        calib_batches=2,
        device="cpu",
    )
    return LearnedRestriction(teacher, cfg).prepare(_data())


@pytest.mark.parametrize(
    ("family", "kw", "match"),
    [
        # Divides its logits by logits_scaling, which the restricted module's head skips: KD
        # trains logits 8x too large and the folded student divides them again.
        ("Granite", {"logits_scaling": 8.0}, "logits_scaling"),
        # LayerNorm with a bias and centering: the gamma fold changes the teacher's output.
        ("StableLm", {}, "input_layernorm.bias"),
        # Parallel attention and MLP behind one LayerNorm: no post_attention_layernorm.
        ("Cohere", {}, "post_attention_layernorm"),
        # A LayerNorm with no weight at all.
        ("Olmo", {}, "input_layernorm"),
        # Norms after each sublayer instead of before it, and per-head q/k norms.
        ("Olmo2", {}, "q_norm"),
        # A norm inside the attention and the MLP that the restriction does not carry.
        ("BitNet", {}, "attn_sub_norm"),
    ],
)
def test_teachers_the_restriction_mishandles_are_refused_clearly(family, kw, match):
    teacher = _tiny(family, **kw)
    with pytest.raises(NotImplementedError, match=match):
        LRDConfig.for_ratio(teacher, 0.5)
    with pytest.raises(NotImplementedError, match=match):
        LearnedRestriction(teacher, LRDConfig(hidden=16, intermediate=32, n_head=2, n_kv=1))


def test_a_centering_norm_without_a_bias_is_refused():
    """Same parameter names as a Llama norm, but it subtracts the mean, which the fold drops."""
    teacher = _tiny("Llama")
    for layer in teacher.model.layers:
        layer.input_layernorm = torch.nn.LayerNorm(32, bias=False)
        layer.post_attention_layernorm = torch.nn.LayerNorm(32, bias=False)
    with pytest.raises(NotImplementedError, match="LayerNorm"):
        LRDConfig.for_ratio(teacher, 0.5)


@pytest.mark.parametrize(
    ("pool", "per_norm", "want"),
    [
        ("balanced", True, ["norm"]),  # the default: one pass serves the basis and the gains
        ("balanced", False, ["norm", "residual"]),
        ("pooled", True, ["norm", "residual"]),
        ("pooled", False, ["residual"]),
    ],
)
def test_prepare_measures_each_second_moment_once(monkeypatch, pool, per_norm, want):
    """The default measured the per-norm moments twice and the pooled one it did not use."""
    import substill.lrd as lrd_mod

    calls = []
    for name, tag in (
        ("llama_norm_input_second_moments", "norm"),
        ("llama_residual_second_moment", "residual"),
    ):
        real = getattr(lrd_mod, name)

        def counted(*a, _real=real, _tag=tag, **k):
            calls.append(_tag)
            return _real(*a, **k)

        monkeypatch.setattr(lrd_mod, name, counted)
    teacher = _tiny("Llama")
    cfg = LRDConfig.for_ratio(
        teacher,
        0.5,
        steps=0,
        calib_batches=2,
        device="cpu",
        basis_pool=pool,
        per_norm_gain=per_norm,
    )
    lrd = LearnedRestriction(teacher, cfg).prepare(_data())
    assert sorted(calls) == sorted(want)
    assert lrd.restricted.per_norm == per_norm


def test_write_back_without_a_free_residual_is_a_clear_error():
    """It raised AttributeError on the missing D."""
    teacher = _tiny("Llama")
    cfg = LRDConfig.for_ratio(teacher, 0.5, steps=0, calib_batches=2, device="cpu", free_core=False)
    lrd = LearnedRestriction(teacher, cfg).prepare(_data())
    with pytest.raises(ValueError, match="free=True"):
        lrd.restricted.write_back(lrd.fold())


@pytest.mark.parametrize(
    ("family", "kw"),
    [
        ("Llama", {}),
        ("Mistral", {}),
        ("SmolLM3", {}),
        # Granite's embedding, residual and attention multipliers live in its decoder code,
        # which the restricted module runs as its skeleton, so they carry over exactly.
        (
            "Granite",
            {
                "embedding_multiplier": 12.0,
                "residual_multiplier": 0.22,
                "attention_multiplier": 0.1,
            },
        ),
    ],
)
def test_supported_teachers_restrict_exactly_at_full_width(family, kw):
    teacher = _tiny(family, **kw)
    LRDConfig.for_ratio(teacher, 0.5)  # accepted
    lrd = _full_width(teacher)
    ids = _data()[0]["input_ids"]
    with torch.no_grad():
        want = teacher(input_ids=ids).logits
        got = lrd.restricted(ids).logits
        folded = lrd.fold()(input_ids=ids).logits
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4), (got - want).abs().max()
    assert torch.allclose(folded, got, atol=1e-4, rtol=1e-4), (folded - got).abs().max()

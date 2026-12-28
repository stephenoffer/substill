"""FSDPipeline: config checks before profiling, template dispatch, optimizer and RRNorm."""

from __future__ import annotations

import warnings

import pytest
import torch

import substill
from substill.compression.factored_linear import TeacherFactoredLinear
from tests.helpers import lm_batches, tiny_gpt2

transformers = pytest.importorskip("transformers")


@pytest.mark.parametrize(
    "bad",
    [
        {"use_diff_rank": True},  # without use_cpsd_factored
        {"generative_kd": "typo"},
        {"template": "typo"},
        {"depth_policy": "typo"},
    ],
)
def test_a_bad_config_fails_when_created(bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        substill.FSDConfig(**bad)


class _MyLM(transformers.GPT2LMHeadModel):
    """A GPT-2 whose class name doesn't say so."""


class _QwenStyleForCausalLM(transformers.LlamaForCausalLM):
    """A Llama-family class that build_student's name rule reads as 'llama'."""


def _qwen_style():
    cfg = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )
    return _QwenStyleForCausalLM(cfg)


@pytest.mark.parametrize(
    ("make", "template"),
    [(lambda: _MyLM(tiny_gpt2().config), "gpt2"), (_qwen_style, "auto")],
)
def test_cpsd_conversion_follows_the_template_the_student_was_built_with(make, template):
    torch.manual_seed(0)
    teacher = make().eval()
    config = substill.FSDConfig(arch_multiplier=0.5, template=template, use_cpsd_factored=True)
    pipe = substill.FSDPipeline(teacher, config=config)
    pipe.run_profile(lm_batches(n=2))
    student = pipe.build()
    assert any(isinstance(m, TeacherFactoredLinear) for m in student.modules())


def test_train_builds_no_stiefel_optimizer_when_one_is_passed(monkeypatch):
    from substill import pipeline
    from substill.training import stiefel_optim

    def no_stiefel(*_a, **_k):
        raise AssertionError("built a StiefelAdam the caller had replaced")

    seen = {}
    monkeypatch.setattr(stiefel_optim, "StiefelAdam", no_stiefel)
    monkeypatch.setattr(pipeline, "distill", lambda *a, **k: seen.update(k))
    torch.manual_seed(0)
    pipe = substill.FSDPipeline(
        tiny_gpt2().eval(),
        config=substill.FSDConfig(arch_multiplier=0.5, use_cpsd_factored=True),
    )
    pipe.run_profile(lm_batches(n=2))
    student = pipe.build()
    mine = torch.optim.SGD(student.parameters(), lr=0.1)
    pipe.train(lm_batches(n=1), optimizer=mine)
    assert seen["optimizer"] is mine


@pytest.mark.parametrize("pretrained_gains", [True, False])
def test_use_rr_norm_says_when_it_replaced_no_norm(pretrained_gains):
    torch.manual_seed(0)
    teacher = tiny_gpt2().eval()
    if pretrained_gains:  # as every trained model has: no norm is left with unit gains
        with torch.no_grad():
            for m in teacher.modules():
                if isinstance(m, torch.nn.LayerNorm):
                    m.weight.uniform_(0.5, 1.5)
    pipe = substill.FSDPipeline(
        teacher, config=substill.FSDConfig(arch_multiplier=0.5, use_rr_norm=True)
    )
    pipe.run_profile(lm_batches(n=2))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipe.build()
    said = [w for w in caught if "use_rr_norm" in str(w.message)]
    assert len(said) == int(pretrained_gains)

"""The public surface: exports, documentation, inputs, option checks and output."""

from __future__ import annotations

import inspect
import logging
import re
from pathlib import Path

import pytest
import torch
from torch import nn

import substill
import substill.experimental
import substill.vision

ROOT = Path(__file__).parents[1]
PUBLIC_MODULES = [substill, substill.vision, substill.experimental]
IDS = [torch.randint(0, 64, (2, 16), generator=torch.Generator().manual_seed(i)) for i in range(4)]
DICTS = [{"input_ids": ids} for ids in IDS]


@pytest.fixture(scope="module")
def teacher():
    tf = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = tf.LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )
    return tf.LlamaForCausalLM(config).eval()


@pytest.fixture(scope="module")
def profile(teacher):
    return substill.profile(teacher, DICTS)


def lrd_config(teacher, **kwargs):
    return substill.LRDConfig.for_ratio(teacher, 0.5, **{"steps": 2, "calib_batches": 2, **kwargs})


# -- exports -----------------------------------------------------------


@pytest.mark.parametrize("module", PUBLIC_MODULES)
def test_all_lists_real_names_once(module):
    assert len(module.__all__) == len(set(module.__all__))
    assert [n for n in module.__all__ if not hasattr(module, n)] == []


def test_api_reference_lists_exactly_the_public_names():
    text = (ROOT / "docs" / "api.md").read_text()
    for prefix, module in [
        ("substill", substill),
        ("substill.experimental", substill.experimental),
    ]:
        listed = re.findall(rf"^   {re.escape(prefix)}\.(\w+)$", text, re.MULTILINE)
        assert sorted(listed) == sorted(module.__all__)


def test_experimental_names_stay_out_of_the_stable_namespace():
    assert not set(substill.experimental.__all__) & set(substill.__all__)


def _public_functions():
    for module in PUBLIC_MODULES:
        for name in module.__all__:
            obj = getattr(module, name)
            if inspect.isfunction(obj):
                yield name, obj
            elif inspect.isclass(obj):
                for method, f in vars(obj).items():
                    f = getattr(f, "__func__", f)  # unwrap classmethods
                    if inspect.isfunction(f) and (method == "__init__" or method[0] != "_"):
                        yield f"{name}.{method}", f


def test_public_functions_are_fully_annotated():
    missing = []
    for name, f in _public_functions():
        sig = inspect.signature(f)
        empty = inspect.Signature.empty
        missing += [
            f"{name}({p.name})"
            for p in sig.parameters.values()
            if p.annotation is empty and p.name not in ("self", "cls")
        ]
        if sig.return_annotation is empty and not name.endswith("__init__"):
            missing.append(f"{name} ->")
    assert missing == []


# -- batches -----------------------------------------------------------


def test_hugging_face_batches_are_accepted(teacher, profile):
    from transformers import BatchEncoding

    batches = [BatchEncoding(d) for d in DICTS]
    from_hf = substill.learned_restriction_distill(teacher, batches, config=lrd_config(teacher))
    from_dict = substill.learned_restriction_distill(teacher, DICTS, config=lrd_config(teacher))
    assert from_hf.history == from_dict.history

    hf_profile = substill.profile(teacher, batches)
    assert [b.behavioral_rank for b in hf_profile.branches] == [
        b.behavioral_rank for b in profile.branches
    ]
    student = substill.build_student(teacher, profile, arch_multiplier=0.5)
    result = substill.distill(teacher, student, batches, profile=profile, total_steps=1)
    assert result.history[-1]["task_loss"] > 0


@pytest.mark.parametrize("calib_batches", [2, 16])
def test_a_generator_trains_on_every_batch(teacher, calib_batches):
    config = lrd_config(teacher, steps=4, calib_batches=calib_batches)
    from_list = substill.learned_restriction_distill(teacher, DICTS, config=config)
    from_generator = substill.learned_restriction_distill(teacher, iter(DICTS), config=config)
    assert from_generator.history == from_list.history


# -- option checks -----------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        {"kd": "typo"},
        {"basis": "typo"},
        {"basis_pool": "typo"},
        {"aux_stream": "typo"},
        {"steps": -1},
        {"lr": float("nan")},
        {"warmup_frac": 5.0},
        {"calib_batches": 0},
    ],
)
def test_lrd_config_rejects_bad_values_when_created(teacher, bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        lrd_config(teacher, **bad)


@pytest.mark.parametrize("option", ["mode", "search", "token_weighting", "pca_backend"])
def test_profile_rejects_unknown_options(teacher, option):
    with pytest.raises(ValueError, match=option):
        substill.profile(teacher, DICTS, **{option: "typo"})


@pytest.mark.parametrize(
    "bad",
    [
        {"n_calib_batches": 0},
        {"behavioral_calib_batches": 0},
        {"max_rank": 0},
        {"variance_threshold": 95},
        {"variance_threshold": 0.0},
        {"rank_tol": -1.0},
        {"rank_tol": float("nan")},
    ],
)
def test_profile_rejects_out_of_range_values(teacher, bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        substill.profile(teacher, DICTS, **bad)


def test_profile_rejects_a_branch_that_collects_nothing():
    class OnePath(nn.Module):
        def __init__(self):
            super().__init__()
            self.used, self.unused = nn.Linear(4, 4), nn.Linear(4, 4)

        def forward(self, x):
            return self.used(x)

    branches = [
        substill.BranchSpec("used", "used", "ffn.up"),
        substill.BranchSpec("unused", "unused", "ffn.up"),
    ]
    with pytest.raises(ValueError, match="'unused'"):
        substill.profile(
            OnePath(), [torch.randn(2, 5, 4)], branches=branches, token_weighting="uniform"
        )


def test_ignored_options_warn_that_they_are_deprecated(teacher):
    with pytest.warns(DeprecationWarning, match="pca_backend"):
        substill.profile(teacher, DICTS, pca_backend="randomized")
    with pytest.warns(DeprecationWarning, match="power_iter"):
        substill.StreamingPCA(channels=8, k=2, backend="randomized", power_iter=2)


def test_profile_says_when_it_cannot_weight_tokens(teacher):
    with pytest.warns(UserWarning, match="weighted uniformly"):
        substill.profile(teacher, DICTS, token_weighting="completion")


@pytest.mark.parametrize(
    "bad",
    [
        {"generative_kd": "typo"},
        {"loss_objective": "typo"},
        {"temperature": 0.0},
        {"total_steps": -1},
        {"quantize": True, "quantize_bits": 0},
    ],
)
def test_distill_rejects_bad_values_before_training(teacher, profile, bad):
    student = substill.build_student(teacher, profile, arch_multiplier=0.5)
    with pytest.raises(ValueError):
        substill.distill(teacher, student, DICTS, profile=profile, **{"total_steps": 1, **bad})


@pytest.mark.parametrize(
    ("bad", "error"),
    [
        ({"template": "typo"}, ValueError),
        ({"depth_policy": "typo"}, ValueError),
        ({"depth_policy": "contiguous_tail"}, ValueError),  # no depth_keep
        ({"depth_policy": "contiguous_tail", "depth_keep": 0}, ValueError),
        ({"depth_policy": "contiguous_middle", "depth_keep": 1}, NotImplementedError),
    ],
)
def test_build_student_rejects_what_it_cannot_do(teacher, profile, bad, error):
    with pytest.raises(error):
        substill.build_student(teacher, profile, **bad)


def test_build_student_is_the_plain_function():
    # A stray @torch.no_grad() once wrapped it.
    assert inspect.unwrap(substill.build_student) is substill.build_student


@pytest.mark.parametrize("bad", [{"scheme": "typo"}, {"bits": 0}, {"group_size": 0}])
def test_quantize_rejects_bad_values_and_leaves_the_model_alone(bad):
    model = nn.Sequential(nn.Linear(4, 4))
    with pytest.raises(ValueError, match=next(iter(bad))):
        substill.quantize_student(model, **bad)
    assert type(model[0]) is nn.Linear


@pytest.mark.parametrize("loss", [substill.forward_kl, substill.reverse_kl, substill.skew_kl])
def test_kd_losses_reject_a_zero_temperature(loss):
    x = torch.randn(1, 2, 4)
    with pytest.raises(ValueError, match="temperature"):
        loss(x, x, temperature=0.0)


def test_schedule_rejects_an_unknown_objective():
    with pytest.raises(ValueError, match="gramm"):
        substill.ScheduleStage(0.0, 1.0, {"gramm": 1.0})


def test_narrow_mlp_leaves_the_module_alone_on_a_bad_weight():
    mlp = nn.Module()
    mlp.fc1, mlp.fc2 = nn.Linear(4, 8), nn.Linear(8, 4)
    with pytest.raises(ValueError, match="writer_weight"):
        substill.narrow_mlp(mlp, torch.arange(3), writer_weight=torch.zeros(4, 1))
    assert mlp.fc1.out_features == 8


# -- output ------------------------------------------------------------


def test_progress_is_logged_not_printed(teacher, profile, capsys, caplog):
    student = substill.build_student(teacher, profile, arch_multiplier=0.5)
    with caplog.at_level(logging.INFO, logger="substill"):
        substill.learned_restriction_distill(
            teacher, DICTS, config=lrd_config(teacher, log_every=1)
        )
        substill.distill(teacher, student, DICTS, profile=profile, total_steps=1, log_every=1)
    assert {r.name for r in caplog.records} == {"substill.lrd", "substill.training.distill"}
    assert capsys.readouterr().out == ""

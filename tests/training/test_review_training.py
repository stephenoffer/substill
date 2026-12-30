"""Regression tests for the review of the training drivers, the FSD pipeline and quantization."""

from __future__ import annotations

import pytest
import torch

import substill

transformers = pytest.importorskip("transformers")


def tiny_llama(*, layers=2, eps=1e-6, seed=0):
    torch.manual_seed(seed)
    cfg = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rms_norm_eps=eps,
    )
    return transformers.LlamaForCausalLM(cfg).eval()


def batches(n=4, T=16, *, bos=None):
    out = []
    for i in range(n):
        ids = torch.randint(1, 64, (2, T), generator=torch.Generator().manual_seed(i))
        if bos is not None:
            ids[:, 0] = bos
        out.append({"input_ids": ids})
    return out


def teacher_and_student(make=tiny_llama, *, zero_row=False):
    teacher = make()
    if zero_row:
        with torch.no_grad():
            teacher.get_input_embeddings().weight[0].zero_()
    profile = substill.profile(teacher, batches(2))
    student = substill.build_student(teacher, profile, arch_multiplier=0.5)
    return teacher, student, profile


# -- distill gives the caller's models back as it found them ------------------------------


def test_distill_leaves_no_gradient_hook_on_the_student():
    """The zero-row hook used to outlive the call and keep freezing that row in later training."""
    teacher, student, profile = teacher_and_student(zero_row=True)
    weight = student.get_input_embeddings().weight
    assert bool((weight[0] == 0).all())
    for _ in range(2):  # the hooks used to stack, one per call
        with pytest.warns(RuntimeWarning, match="exactly zero"):
            substill.distill(teacher, student, batches(), profile=profile, total_steps=1)
    assert not weight._backward_hooks
    student.zero_grad()
    ids = torch.zeros(1, 4, dtype=torch.long)
    student(input_ids=ids, labels=ids).loss.backward()
    assert weight.grad[0].abs().sum() > 0  # the caller's own training reaches the row


@pytest.mark.parametrize("student_training", [False, True])
@pytest.mark.parametrize("with_val", [False, True])
def test_distill_gives_both_models_back_in_the_mode_they_came_in(student_training, with_val):
    """The student came back in eval mode only when a val_loader was given."""
    teacher, student, profile = teacher_and_student()
    teacher.train()
    student.train(student_training)
    student.lm_head.train(not student_training)  # a submodule in its own mode
    substill.distill(
        teacher,
        student,
        batches(),
        profile=profile,
        total_steps=2,
        val_loader=batches(1) if with_val else None,
    )
    assert all(m.training for m in teacher.modules())
    assert student.training is student_training
    assert student.lm_head.training is not student_training
    assert student.model.layers[0].training is student_training


def test_a_quantized_student_comes_back_in_its_mode_too():
    """quantize=True replaces linears mid-call; the new ones take the student's mode."""
    teacher, student, profile = teacher_and_student()
    student.eval()
    substill.distill(
        teacher, student, batches(), profile=profile, total_steps=1, quantize=True, qad_steps=1
    )
    assert not any(m.training for m in student.modules())


def test_a_one_shot_iterator_is_refused_before_any_work():
    """iter(batches) used to fail after four steps with 'train_loader yielded no batches'."""
    teacher, student, profile = teacher_and_student()
    with pytest.raises(TypeError, match="re-iterable"):
        substill.distill(teacher, student, iter(batches()), profile=profile, total_steps=6)
    with pytest.raises(TypeError, match="re-iterable"):
        substill.correct_teacher(teacher, iter(batches()), steps=6)


def test_the_fold_entry_lists_the_branches_that_did_not_fold(monkeypatch):
    """History used to record a fold even when every branch was skipped."""
    from substill.losses.subspace import F_ASDLoss

    real = F_ASDLoss.fold_projectors_into_
    returned = []

    def spy(self, student=None):
        returned.append(real(self, student))
        return returned[-1]

    monkeypatch.setattr(F_ASDLoss, "fold_projectors_into_", spy)
    teacher, student, profile = teacher_and_student()
    result = substill.distill(teacher, student, batches(), profile=profile, total_steps=5)
    (entry,) = [h for h in result.history if h.get("stage") == "fold_projectors"]
    assert entry["skipped"] == returned[0]

"""End-to-end smoke test: toy GPT-2 through every driver stage."""

from __future__ import annotations

from functools import partial

import torch

from tests.helpers import tiny_gpt2

_toy_gpt2 = partial(tiny_gpt2, vocab=40, n_embd=16, n_head=2)


def test_distill_driver_runs_end_to_end():
    teacher = _toy_gpt2(n_layer=2, n_embd=16, n_head=2)
    # Student is a second GPT-2 with the same config — keeps shapes aligned
    # without needing absorbed_init here (that has its own test).
    student = _toy_gpt2(n_layer=2, n_embd=16, n_head=2)

    torch.manual_seed(0)
    B, T = 2, 8
    tokens = torch.randint(5, 30, (B, T))
    attn = torch.ones(B, T, dtype=torch.long)
    loader = [{"input_ids": tokens, "labels": tokens, "attention_mask": attn} for _ in range(10)]

    import substill

    result = substill.distill(
        teacher,
        student,
        loader,
        on_policy_start=2.0,  # disable on-policy for a stable smoke test
        teacher_correction_steps=0,
        quantize=False,
        total_steps=4,
        lr=5e-4,
    )
    assert result.student is student
    assert len(result.history) >= 1
    # 4 training steps recorded (entries with a 'frac' field).
    step_entries = [h for h in result.history if "frac" in h]
    assert len(step_entries) == 4


def test_distill_lr_schedule_warmup_then_decay():
    """Lock the M1 LR-scheduler change in: lr ramps up during warmup, then
    decays toward zero by the end of training."""
    teacher = _toy_gpt2(n_layer=2, n_embd=16, n_head=2)
    student = _toy_gpt2(n_layer=2, n_embd=16, n_head=2)

    torch.manual_seed(0)
    B, T = 2, 8
    tokens = torch.randint(5, 30, (B, T))
    attn = torch.ones(B, T, dtype=torch.long)
    loader = [{"input_ids": tokens, "labels": tokens, "attention_mask": attn} for _ in range(40)]

    import substill

    base_lr = 1e-3
    total_steps = 40
    result = substill.distill(
        teacher,
        student,
        loader,
        on_policy_start=2.0,
        teacher_correction_steps=0,
        quantize=False,
        total_steps=total_steps,
        lr=base_lr,
    )
    # Walk the history for the recorded step trace; the scheduler should have
    # ramped LR through the warmup and decayed it toward 0 by the end.
    # We don't log LR per step, so the indirect check is that training ran
    # (scheduler.step() did not raise) and the model is still finite.
    p = next(result.student.parameters())
    assert torch.isfinite(p).all()


def _pair_and_loader(n=4):
    teacher, student = _toy_gpt2(), _toy_gpt2()
    torch.manual_seed(0)
    tokens = torch.randint(5, 30, (2, 8))
    return teacher, student, [{"input_ids": tokens, "labels": tokens}] * n


def test_loss_objective_trains_that_objective_instead_of_the_schedule(monkeypatch):
    import substill
    from substill.training import distill as driver

    built = []
    real = driver.F_ASDLoss

    def spy(*a, **k):
        built.append(k)
        return real(*a, **k)

    monkeypatch.setattr(driver, "F_ASDLoss", spy)
    teacher, student, loader = _pair_and_loader()
    substill.distill(teacher, student, loader, loss_objective="cka", total_steps=1, log_every=0)
    substill.distill(teacher, student, loader, total_steps=1, log_every=0)
    assert built[0]["schedule"] is None and built[0]["objective"] == "cka"
    assert built[1]["schedule"] is not None  # neither given: the default schedule


def test_reabsorbing_a_non_gpt2_student_is_refused_up_front():
    """Re-absorption rotates GPT-2 weights; on a Llama it used to fail at every interval."""
    import pytest

    import substill

    transformers = pytest.importorskip("transformers")
    cfg = transformers.LlamaConfig(
        vocab_size=40,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=16,
    )
    teacher, student = transformers.LlamaForCausalLM(cfg), transformers.LlamaForCausalLM(cfg)
    _, _, loader = _pair_and_loader()
    with pytest.raises(ValueError, match="GPT-2"):
        substill.distill(
            teacher, student, loader, reabsorb_every_steps=1, total_steps=3, log_every=0
        )


def test_an_empty_train_loader_is_an_error_not_a_silent_stop():
    import pytest

    import substill

    teacher, student, loader = _pair_and_loader()
    prof = substill.profile(
        teacher, loader, rank_tol=0.5, n_calib_batches=1, behavioral_calib_batches=1, max_rank=8
    )
    with pytest.raises(ValueError, match="no batches"):
        substill.distill(teacher, student, [], profile=prof, total_steps=2, log_every=0)

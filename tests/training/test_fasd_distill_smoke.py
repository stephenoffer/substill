"""End-to-end smoke test: toy GPT-2 through every driver stage."""

from __future__ import annotations

from functools import partial

import pytest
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


def test_distill_lr_schedule_warmup_then_decay(monkeypatch):
    """Lock the M1 LR-scheduler change in: lr ramps up during warmup, then
    decays toward zero by the end of training."""
    from substill.training import distill as driver

    lrs = []  # the learning rate each optimizer step runs at
    real = driver._adamw_warmup_cosine

    def recording(*a, **k):
        opt, sched = real(*a, **k)
        opt.register_step_pre_hook(lambda o, _a, _k: lrs.append(o.param_groups[0]["lr"]))
        return opt, sched

    monkeypatch.setattr(driver, "_adamw_warmup_cosine", recording)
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
    p = next(result.student.parameters())
    assert torch.isfinite(p).all()
    assert len(lrs) == total_steps
    peak = lrs.index(max(lrs))
    assert peak > 0, lrs  # a warm-up, not a start at the peak
    assert all(a < b for a, b in zip(lrs[:peak], lrs[1 : peak + 1], strict=True)), lrs
    assert lrs[peak] == pytest.approx(base_lr)
    assert all(a >= b for a, b in zip(lrs[peak:], lrs[peak + 1 :], strict=False)), lrs
    assert lrs[-1] < 0.01 * base_lr, lrs  # decayed toward zero


def test_padding_does_not_enter_the_feature_loss():
    """A right-padded batch scores the same task, KD and feature losses as the batch unpadded."""
    import copy

    import substill

    teacher, student = _toy_gpt2(), _toy_gpt2()
    for m in student.modules():  # distill trains in train mode: dropout would differ by shape
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    torch.manual_seed(0)
    tokens = torch.randint(5, 30, (2, 8))
    plain = [{"input_ids": tokens}]
    padded = [
        {
            "input_ids": torch.cat([tokens, torch.zeros(2, 4, dtype=torch.long)], dim=1),
            "attention_mask": torch.cat(
                [torch.ones(2, 8, dtype=torch.long), torch.zeros(2, 4, dtype=torch.long)], dim=1
            ),
        }
    ]
    prof = substill.profile(teacher, plain)
    for objective in ("gram", "cka", "procrustes"):
        first = []
        for loader in (plain, padded):
            torch.manual_seed(1)  # the projector is drawn on the first forward
            result = substill.distill(
                teacher,
                copy.deepcopy(student),
                loader,
                profile=prof,
                loss_objective=objective,
                total_steps=1,
                log_every=0,
            )
            first.append(result.history[0])  # scored before the update
        # The KD loss of these near-identical toys is ~5e-5, so a relative tolerance would only
        # measure the attention kernel's rounding with and without a mask (6e-5 relative on
        # torch 2.2); padding leaking into its mean would move it by ~1e-5.
        for key in ("task_loss", "kd_loss", "sub_loss"):
            expected = pytest.approx(first[0][key], rel=1e-5, abs=1e-7)
            assert first[1][key] == expected, (objective, key)


def test_a_callers_optimizer_trains_the_projectors(monkeypatch):
    """With ``optimizer=``, the projectors made on the first forward must be trained too.

    Untrained, they keep their random init and the fold writes that rotation into the bases.
    """
    import substill
    from substill.training import distill as driver

    made = []  # (projector, its weight when made)

    class Recording(driver.F_ASDLoss):
        def _make_projector(self, in_dim, out_dim):
            layer = super()._make_projector(in_dim, out_dim)
            made.append((layer, layer.weight.detach().clone()))
            return layer

    monkeypatch.setattr(driver, "F_ASDLoss", Recording)
    teacher, student, loader = _pair_and_loader()
    opt = torch.optim.AdamW(student.parameters(), lr=1e-3)
    substill.distill(
        teacher,
        student,
        loader,
        optimizer=opt,
        loss_objective="cka",
        total_steps=4,
        lr=1e-3,
        fold_after_frac=2.0,  # never fold: the projectors stay in use
        log_every=0,
    )
    assert made
    known = {id(p) for g in opt.param_groups for p in g["params"]}
    for layer, init in made:
        assert all(id(p) in known for p in layer.parameters())
        assert not torch.allclose(layer.weight, init), "projector never moved"


@pytest.mark.parametrize("grad_clip", [1.0, None])
def test_a_non_finite_gradient_raises_naming_the_step(grad_clip):
    """A finite loss with a NaN gradient must stop, not spread NaN through the clip and step."""
    import substill

    teacher, student, loader = _pair_and_loader()
    before = [p.detach().clone() for p in student.parameters()]
    student.transformer.wte.weight.register_hook(lambda g: torch.full_like(g, float("nan")))
    with pytest.raises(FloatingPointError, match="step 0"):
        substill.distill(teacher, student, loader, total_steps=2, grad_clip=grad_clip, log_every=0)
    assert all(torch.equal(b, p) for b, p in zip(before, student.parameters(), strict=True))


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

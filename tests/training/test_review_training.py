"""Regression tests for the review of the training drivers, the FSD pipeline and quantization."""

from __future__ import annotations

import warnings

import pytest
import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook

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


def _agreement(bf16, fp32, init):
    """Share of weights where the bf16 run lands on the fp32 run's value, and update sizes."""
    after, ref = bf16.state_dict(), fp32.state_dict()
    bf = torch.bfloat16  # a quantized layer keeps its fp_weight in float32 either way
    same = sum(int((after[k].to(bf) == ref[k].to(bf)).sum()) for k in init)
    size = [
        sum(float((m[k].float() - init[k].float()).square().sum()) for k in init) ** 0.5
        for m in (after, ref)
    ]
    return same / sum(v.numel() for v in init.values()), size[0] / size[1]


def test_distill_trains_a_bf16_student_as_far_as_fp32_would():
    """AdamW stepped bf16 weights in place: at lr=5e-5, 23% landed where fp32 did, now 96%."""
    import copy

    teacher, student, profile = teacher_and_student()
    bf16 = student.to(torch.bfloat16)
    fp32 = copy.deepcopy(bf16).float()  # the same start
    init = {k: v.clone() for k, v in bf16.state_dict().items()}
    for model in (bf16, fp32):
        substill.distill(teacher, model, batches(), profile=profile, total_steps=20)
    assert next(bf16.parameters()).dtype == torch.bfloat16
    same, size = _agreement(bf16, fp32, init)
    assert same > 0.9 and abs(size - 1) < 0.05
    assert all(p.grad is None for p in bf16.parameters())


def test_distill_keeps_the_rotation_re_absorption_writes_into_a_bf16_student(monkeypatch):
    """Stale float32 copies would write the pre-rotation weights back on the next step."""
    from substill.training import distill as distill_module

    teacher, student, profile = teacher_and_student(tiny_gpt2)
    student.to(torch.bfloat16)
    weight = student.transformer.h[0].mlp.c_fc.weight  # what re-absorption rotates here
    seen, real = [], distill_module.reabsorb_gpt2

    def spy(*args, **kwargs):
        before = weight.detach().float()
        out = real(*args, **kwargs)
        seen.append((before, weight.detach().float()))
        return out

    monkeypatch.setattr(distill_module, "reabsorb_gpt2", spy)
    # Training rows unlike the profile's, so the refreshed basis differs from the old one.
    substill.distill(
        teacher, student, batches(8)[4:], profile=profile, total_steps=4, reabsorb_every_steps=1
    )
    (before, rotated), *_ = seen
    end = weight.detach().float()
    assert (rotated - before).norm() > 0.5 * before.norm()
    assert (end - rotated).norm() < 0.01 * (end - before).norm()


def test_distill_warns_when_the_callers_optimizer_steps_bf16_weights():
    teacher, student, profile = teacher_and_student()
    student.to(torch.bfloat16)
    own = torch.optim.AdamW(student.parameters())  # the caller's choice, used as is
    with pytest.warns(UserWarning, match="steps bfloat16 weights in place"):
        substill.distill(
            teacher, student, batches(1), profile=profile, total_steps=0, optimizer=own
        )
    student.float()
    for kwargs in ({"optimizer": torch.optim.AdamW(student.parameters())}, {}):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            substill.distill(teacher, student, batches(1), profile=profile, total_steps=0, **kwargs)
        assert not [w for w in seen if "in place" in str(w.message)]


def test_qad_runs_its_steps_and_moves_bf16_weights_as_fp32_would():
    """It read its loader once, so four batches gave four of twenty steps; and it stepped bf16
    weights in place, where at lr=5e-6 half the moves fp32 makes never happened."""
    import copy

    from substill.compression.quantization import qad_finetune, quantize_student

    teacher = tiny_llama()
    bf16 = copy.deepcopy(teacher).to(torch.bfloat16)
    quantize_student(bf16, bits=8, group_size=16)
    fp32 = copy.deepcopy(bf16).float()
    half = [k for k, v in bf16.state_dict().items() if v.dtype == torch.bfloat16]
    init = {k: bf16.state_dict()[k].clone() for k in half}
    for model in (bf16, fp32):
        assert qad_finetune(model, teacher, batches(), steps=20)["steps"] == 20
    after, ref = bf16.state_dict(), fp32.state_dict()
    moved = sum(int((after[k] != init[k]).sum()) for k in half)
    ref_moved = sum(int((ref[k].to(torch.bfloat16) != init[k]).sum()) for k in half)
    assert ref_moved > 0 and moved > 0.8 * ref_moved


def test_the_classifier_loop_trains_bf16_weights_as_fp32_would():
    """It stepped bf16 weights in place: at lr=1e-3 no LayerNorm gain near 1 moved."""
    import copy

    from substill.vision import distill_classifier

    class ToBf16(torch.nn.Module):  # the teacher and the data stay float32
        def forward(self, x):
            return x.bfloat16()

    torch.manual_seed(0)
    nn = torch.nn
    net = nn.Sequential(nn.Linear(8, 16), nn.LayerNorm(16), nn.Linear(16, 3))
    bf16 = nn.Sequential(ToBf16(), copy.deepcopy(net).to(torch.bfloat16))
    fp32 = nn.Sequential(nn.Identity(), copy.deepcopy(bf16[1]).float())
    gain = bf16[1][1].weight.detach().float()
    data = [(torch.randn(16, 8), torch.randint(0, 3, (16,))) for _ in range(4)]
    for student in (bf16, fp32):
        distill_classifier(net, student, data, total_steps=40, lr=1e-3)
    moved = (bf16[1][1].weight.detach().float() - gain).norm()
    assert 0.8 < moved / (fp32[1][1].weight.detach() - gain).norm() < 1.2  # was 0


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


def test_a_finite_one_shot_iterator_gets_a_clear_error():
    """iter(batches) used to fail after four steps with 'train_loader yielded no batches'."""
    teacher, student, profile = teacher_and_student()
    with pytest.raises(ValueError, match="ran out after one pass"):
        substill.distill(teacher, student, iter(batches()), profile=profile, total_steps=6)
    with pytest.raises(ValueError, match="ran out after one pass"):
        substill.correct_teacher(teacher, iter(batches()), steps=6)


def test_an_endless_stream_trains():
    """A generator that never runs out is a fine loader; refusing every iterator broke it."""

    def stream():
        while True:
            yield from batches()

    teacher, student, profile = teacher_and_student()
    result = substill.distill(teacher, student, stream(), profile=profile, total_steps=6)
    assert [h["step"] for h in result.history if "total_loss" in h] == list(range(6))
    substill.correct_teacher(teacher, stream(), steps=3)


def test_teacher_correction_moves_a_bf16_teacher_as_far_as_fp32_would():
    """Pure-bf16 AdamW at the default lr=5e-6 moved 7.5% of the weights, fp32 moved half."""
    import copy

    bf16 = tiny_llama().to(torch.bfloat16)
    fp32 = copy.deepcopy(bf16).float()  # the same start
    init = {k: v.clone() for k, v in bf16.state_dict().items()}
    substill.correct_teacher(bf16, batches(), steps=20)
    substill.correct_teacher(fp32, batches(), steps=20)
    assert next(bf16.parameters()).dtype == torch.bfloat16
    after = bf16.state_dict()
    ref = {k: v.to(torch.bfloat16) for k, v in fp32.state_dict().items()}
    n = sum(v.numel() for v in init.values())
    moved = sum(int((after[k] != init[k]).sum()) for k in init) / n
    ref_moved = sum(int((ref[k] != init[k]).sum()) for k in init) / n
    assert ref_moved > 0.3 and moved > 0.8 * ref_moved
    assert all(p.grad is None for p in bf16.parameters())


def test_teacher_correction_keeps_a_zero_embedding_row_at_zero():
    """Without distill's zero-row guard the gradient reached ~1e13 and row 0 left zero."""
    teacher = tiny_llama(layers=12)
    with torch.no_grad():
        teacher.model.embed_tokens.weight[0].zero_()
    before = {k: v.clone() for k, v in teacher.state_dict().items()}
    with pytest.warns(RuntimeWarning, match="exactly zero"):
        substill.correct_teacher(teacher, batches(bos=0), steps=4, lr=1e-3)
    after = teacher.state_dict()
    assert bool((after["model.embed_tokens.weight"][0] == 0).all())
    assert all(torch.isfinite(v).all() for v in after.values())
    assert any(not torch.equal(before[k], after[k]) for k in before)  # it did train
    assert not teacher.model.embed_tokens.weight._backward_hooks


@pytest.mark.parametrize(("t_extra", "s_extra", "s_vocab"), [(1, 2, 5), (0, 0, 6)])
def test_logits_of_different_shapes_raise_a_clear_error(t_extra, s_extra, s_vocab):
    """The guard trimmed both logits to the shorter length but not the labels, and never fixed a
    vocabulary mismatch, so the loss failed with an unrelated shape error."""
    from substill.training.distill import _step_losses

    class Logits(torch.nn.Module):
        def __init__(self, extra, vocab):
            super().__init__()
            self.extra, self.vocab = extra, vocab

        def forward(self, input_ids, **kwargs):
            return torch.zeros(input_ids.shape[0], input_ids.shape[1] + self.extra, self.vocab)

    with pytest.raises(ValueError, match="student logits"):
        _step_losses(
            Logits(t_extra, 5),
            Logits(s_extra, s_vocab),
            {"input_ids": torch.tensor([[1, 2, 3]])},
            substill.TeacherProfile([]),
            lambda *args, **kwargs: torch.tensor(0.0),
            0.0,
            "forward_kl",
            1.0,
            "cpu",
        )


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


# -- the FSD pipeline -------------------------------------------------------------------


def _step_lrs(factored: bool, **train_kwargs) -> list[list[tuple[bool, float]]]:
    """(stiefel?, lr) of every parameter group at every optimizer step of an FSD run."""
    config = substill.FSDConfig(arch_multiplier=0.5, use_cpsd_factored=factored, total_steps=10)
    pipe = substill.FSDPipeline(tiny_llama(), config=config)
    seen = []
    handle = register_optimizer_step_pre_hook(
        lambda opt, args, kwargs: seen.append(
            [(bool(g.get("stiefel")), g["lr"]) for g in opt.param_groups]
        )
    )
    try:
        pipe.run(batches(2), batches(), **train_kwargs)
    finally:
        handle.remove()
    return seen


def test_the_factored_pipeline_trains_at_the_given_lr_on_the_unfactored_schedule():
    """StiefelAdam was built at config.lr whatever lr was passed, and ran with no schedule."""
    plain, factored = _step_lrs(False, lr=1e-3), _step_lrs(True, lr=1e-3)
    assert len(plain) == len(factored) == 10
    for p_step, f_step in zip(plain, factored, strict=True):
        euclidean = [lr for stiefel, lr in f_step if not stiefel]
        assert euclidean == pytest.approx([lr for _, lr in p_step])  # the student, the projectors
        assert [lr for stiefel, lr in f_step if stiefel] == pytest.approx([0.1 * euclidean[0]])
    assert plain[0][0][1] == pytest.approx(1e-3)
    assert plain[-1][0][1] < 1e-4  # cosine decay


def test_cpi_and_factored_conversion_are_refused_together():
    """Conversion rebuilt q/k/v/o from the absorb targets' bases, discarding the CPI init."""
    with pytest.raises(ValueError, match="use_cpi"):
        substill.FSDConfig(use_cpi=True, use_cpsd_factored=True)


def test_distill_takes_a_lambda_scheduler_for_the_optimizer_it_is_given():
    teacher, student, profile = teacher_and_student()
    opt = torch.optim.SGD(student.parameters(), lr=0.1)
    with pytest.raises(ValueError, match="optimizer"):
        substill.distill(
            teacher,
            student,
            batches(),
            profile=profile,
            scheduler=torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0),
        )
    with pytest.raises(TypeError, match="LambdaLR"):
        substill.distill(
            teacher,
            student,
            batches(),
            profile=profile,
            optimizer=opt,
            scheduler=torch.optim.lr_scheduler.StepLR(opt, 1),
        )


# -- on-policy training -------------------------------------------------------------------


def tiny_gpt2(positions=64):
    torch.manual_seed(0)
    cfg = transformers.GPT2Config(
        vocab_size=64, n_embd=32, n_layer=2, n_head=4, n_positions=positions
    )
    return transformers.GPT2LMHeadModel(cfg).eval()


def _record_kd_masks(monkeypatch) -> list:
    """Record the mask of every KD loss distill computes, one per training step."""
    from substill.training import distill as driver

    real, masks = driver.kd_loss, []

    def spy(kind):
        loss = real(kind)

        def recorded(*args, mask=None, **kwargs):
            masks.append(mask)
            return loss(*args, mask=mask, **kwargs)

        return recorded

    monkeypatch.setattr(driver, "kd_loss", spy)
    return masks


def test_on_policy_steps_train_only_the_divergence_on_generated_tokens(monkeypatch):
    """The student's own samples were its cross-entropy targets, and prompt positions entered
    the KD."""
    masks = _record_kd_masks(monkeypatch)
    teacher, student, profile = teacher_and_student()
    prompts = torch.randint(1, 64, (4, 6), generator=torch.Generator().manual_seed(9))
    result = substill.distill(
        teacher,
        student,
        batches(),
        profile=profile,
        total_steps=6,
        on_policy_start=0.0,
        on_policy_ratio=1.0,
        rollout_prompts=prompts,
        generation_max_new_tokens=8,
    )
    steps = [h for h in result.history if "source" in h]
    assert len(steps) == len(masks) == 6
    on = [(h, m) for h, m in zip(steps, masks, strict=True) if h["source"] == "on"]
    assert on
    for h, mask in on:
        assert h["task_loss"] == 0.0
        assert not mask[:, : prompts.shape[1] - 1].any()  # predicting a prompt token
        assert mask[:, prompts.shape[1] - 1].all()  # the first generated token
    off = [h for h in steps if h["source"] == "off"]
    assert all(h["task_loss"] > 0 for h in off)


def test_left_padded_rollout_prompts_take_their_mask(monkeypatch):
    teacher, student, profile = teacher_and_student()
    prompts = torch.randint(1, 64, (4, 6), generator=torch.Generator().manual_seed(9))
    prompt_mask = torch.ones_like(prompts)
    prompt_mask[:2, :3] = 0  # left padding
    seen = []
    real = student.generate

    def generate(*args, **kwargs):
        seen.append(kwargs["attention_mask"])
        return real(*args, **kwargs)

    monkeypatch.setattr(student, "generate", generate)
    kwargs = {"profile": profile, "total_steps": 3, "on_policy_start": 0.0}
    kwargs["rollout_prompts"] = prompts
    with pytest.raises(ValueError, match="rollout_prompt_mask"):
        substill.distill(
            teacher, student, batches(), rollout_prompt_mask=prompt_mask[:, 1:], **kwargs
        )
    substill.distill(teacher, student, batches(), rollout_prompt_mask=prompt_mask, **kwargs)
    assert seen and all(torch.equal(m, prompt_mask) for m in seen)


def test_rollouts_from_a_list_eos_and_no_pad_token():
    """Llama-3-style configs (eos_token_id=[...], pad_token_id=None) passed the list as the pad
    id, and generation raised TypeError."""
    from substill.training.onpolicy import generate_rollouts

    model = tiny_llama()
    for cfg in (model.config, model.generation_config):
        cfg.pad_token_id, cfg.eos_token_id = None, [5, 6]
    out = generate_rollouts(model, torch.tensor([[1, 2, 3], [4, 7, 8]]), max_new_tokens=6)
    assert out is not None and out.sequences.shape[0] == 2


def test_distill_refuses_rollouts_from_a_student_that_cannot_generate():
    """It used to fail at the first on-policy step, after the off-policy part of training."""

    class NoGenerate(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Linear(2, 2)

    class Untouched:
        def __iter__(self):
            raise AssertionError("distill started before checking its options")

    teacher, _, profile = teacher_and_student()
    with pytest.raises(TypeError, match="generate"):
        substill.distill(
            teacher, NoGenerate(), Untouched(), profile=profile, rollout_prompts=torch.ones(1, 2)
        )


def test_failed_rollouts_are_recorded_and_a_run_that_never_got_one_warns():
    """Prompt + new tokens past GPT-2's position table: every rollout failed, every step ran
    off-policy, and history said nothing."""
    teacher = tiny_gpt2(positions=16)
    profile = substill.profile(teacher, batches(2, T=12))
    student = substill.build_student(teacher, profile, arch_multiplier=0.5)
    with pytest.warns(RuntimeWarning, match="no rollout"):
        result = substill.distill(
            teacher,
            student,
            batches(T=12),
            profile=profile,
            total_steps=10,
            on_policy_start=0.0,
            on_policy_ratio=1.0,
            rollout_prompts=torch.randint(1, 64, (4, 12)),
            generation_max_new_tokens=8,
        )
    failed = [h for h in result.history if h.get("stage") == "rollout_failed"]
    assert [h["step"] for h in failed] == [0, 8]  # the first on-policy step, then every 2 * 4
    assert all("IndexError" in h["error"] for h in failed)


def test_the_profile_refresh_waits_for_enough_rollouts():
    """With fewer prompt rows than on_policy_batch_size the refresh never ran, but was marked
    done."""
    teacher, student, profile = teacher_and_student()
    result = substill.distill(
        teacher,
        student,
        batches(),
        profile=profile,
        total_steps=10,
        on_policy_start=0.0,
        rollout_prompts=torch.randint(1, 64, (2, 6)),
        generation_max_new_tokens=4,
    )
    stages = [(h["stage"], h.get("step")) for h in result.history if "stage" in h]
    assert ("profile_refresh", 8) in stages  # two rows at step 0, two more at step 8


def test_result_profile_is_the_basis_the_student_is_in(monkeypatch):
    """After the on-policy refresh, result.profile was the rollout profile, and re-absorption
    rotated the student out of it although the student was never in it."""
    from substill.training import distill as driver

    olds, news = [], []
    real = driver.reabsorb_gpt2

    def spy(teacher, student, profile_old, *args, **kwargs):
        olds.append(profile_old)
        news.append(real(teacher, student, profile_old, *args, **kwargs))
        return news[-1]

    monkeypatch.setattr(driver, "reabsorb_gpt2", spy)
    teacher, student, profile = teacher_and_student(tiny_gpt2)
    result = substill.distill(
        teacher,
        student,
        batches(),
        profile=profile,
        total_steps=6,
        on_policy_start=0.0,
        rollout_prompts=torch.randint(1, 64, (4, 6)),
        generation_max_new_tokens=4,
        reabsorb_every_steps=2,
        fold_after_frac=1.0,
    )
    stages = [h["stage"] for h in result.history if "stage" in h]
    assert stages.count("profile_refresh") == 1 and stages.count("reabsorb") == 2
    assert len(olds) == 2 and olds[0] is profile and olds[1] is news[0]
    assert result.profile is news[-1]

    teacher, student, profile = teacher_and_student()
    result = substill.distill(
        teacher,
        student,
        batches(),
        profile=profile,
        total_steps=4,
        on_policy_start=0.0,
        rollout_prompts=torch.randint(1, 64, (4, 6)),
        generation_max_new_tokens=4,
    )
    assert any(h.get("stage") == "profile_refresh" for h in result.history)
    assert result.profile is profile


# -- re-absorption and the device rule ------------------------------------------------------


def test_a_failed_reabsorption_leaves_the_student_and_its_optimizer_untouched(monkeypatch):
    """A failure mid-loop left some weights rotated and others not, and training went on."""
    from substill.training import reabsorb

    teacher, student, profile = teacher_and_student(tiny_gpt2)
    opt = torch.optim.AdamW(student.parameters(), lr=1e-3)
    ids = batches(1)[0]["input_ids"]
    student(input_ids=ids, labels=ids).loss.backward()
    opt.step()
    weights = {k: v.clone() for k, v in student.state_dict().items()}
    moments = {id(p): s["exp_avg"].clone() for p, s in opt.state.items()}
    calls, real = [], reabsorb._rotate_2d

    def fails_third(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("third rotation fails")
        return real(*args, **kwargs)

    monkeypatch.setattr(reabsorb, "_rotate_2d", fails_third)
    with pytest.raises(RuntimeError, match="third rotation"):
        reabsorb.reabsorb_gpt2(teacher, student, profile, batches(1), optimizer=opt)
    assert all(torch.equal(weights[k], v) for k, v in student.state_dict().items())
    assert all(torch.equal(moments[id(p)], s["exp_avg"]) for p, s in opt.state.items())


def test_reabsorption_measures_the_teacher_where_it_is(monkeypatch):
    """device=None meant the student's device, and the teacher was moved there."""
    from substill.training import reabsorb

    seen, real = [], reabsorb.recompute_principal_components

    def spy(teacher, profile, calib, *, device=None):
        seen.append(device)
        return real(teacher, profile, calib, device=device)

    monkeypatch.setattr(reabsorb, "recompute_principal_components", spy)
    teacher, student, profile = teacher_and_student(tiny_gpt2)
    reabsorb.reabsorb_gpt2(teacher, student, profile, batches(1))
    assert seen == [None]


def test_distill_classifier_moves_the_student_to_the_teacher():
    """It moved the teacher to the student's device; distill moves the student instead."""
    from substill.vision import distill_classifier

    torch.manual_seed(0)
    teacher, student = torch.nn.Linear(8, 3), torch.nn.Linear(8, 3)
    moves = {"teacher": [], "student": []}
    for name, model in (("teacher", teacher), ("student", student)):
        model.to = lambda *args, name=name, model=model, **kwargs: moves[name].append(args) or model
    loader = [(torch.randn(4, 8), torch.randint(0, 3, (4,)))]
    distill_classifier(teacher, student, loader, total_steps=1)
    assert moves == {"teacher": [], "student": [(torch.device("cpu"),)]}


# -- quantization ---------------------------------------------------------------------------


def test_absmax_is_the_default_scheme_and_minmax_its_deprecated_name():
    """The minmax scheme was symmetric absmax with no zero point; renamed, same numbers."""
    import copy
    import warnings

    from substill.compression.quantization import quantize_student

    torch.manual_seed(0)
    base = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.Linear(16, 8))
    default, absmax, minmax = (copy.deepcopy(base) for _ in range(3))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quantize_student(default, bits=4, group_size=8)
        quantize_student(absmax, scheme="absmax", bits=4, group_size=8)
    with pytest.warns(DeprecationWarning, match="absmax"):
        quantize_student(minmax, scheme="minmax", bits=4, group_size=8)
    x = torch.randn(4, 16)
    assert torch.equal(default(x), absmax(x)) and torch.equal(default(x), minmax(x))


@pytest.mark.parametrize("removed", [{"profile": None}, {"protect_fraction": 0.05}])
def test_quantize_student_s_dead_options_are_removed(removed):
    """profile was never read, and protect_fraction was checked but never used."""
    from substill.compression.quantization import quantize_student

    with pytest.raises(TypeError, match=next(iter(removed))):
        quantize_student(torch.nn.Sequential(torch.nn.Linear(4, 4)), **removed)


def test_quantized_linear_has_no_unreachable_protected_columns():
    from substill.compression.quantization import QuantizedLinear

    with pytest.raises(TypeError, match="protected_idx"):
        QuantizedLinear(8, 8, bits=4, group_size=8, bias=False, protected_idx=torch.tensor([0]))
    layer = QuantizedLinear(8, 8, bits=4, group_size=8, bias=False)
    assert set(layer.state_dict()) == {"fp_weight"}


class _Projections(torch.nn.Module):
    """A model whose linear input and output layers are found through its accessors only."""

    def __init__(self):
        super().__init__()
        self.stem = torch.nn.Sequential(torch.nn.Linear(4, 8))
        self.body = torch.nn.Linear(8, 8)
        self.readout = torch.nn.Linear(8, 10)

    def get_input_embeddings(self):
        return self.stem

    def get_output_embeddings(self):
        return self.readout


class _Classifier(torch.nn.Module):
    """An HF-style classification model: get_output_embeddings() is None, the head is named."""

    def __init__(self, head_name):
        super().__init__()
        self.body = torch.nn.Linear(8, 8)
        setattr(self, head_name, torch.nn.Linear(8, 3))

    def get_output_embeddings(self):
        return None


class _Timm(torch.nn.Module):
    """A timm-style model, whose head get_classifier() returns."""

    def __init__(self):
        super().__init__()
        self.body = torch.nn.Linear(8, 8)
        self.fc_out = torch.nn.Linear(8, 3)

    def get_classifier(self):
        return self.fc_out


@pytest.mark.parametrize(
    ("model", "head"),
    [
        (_Classifier("classifier"), "classifier"),
        (_Classifier("score"), "score"),
        (_Classifier("head"), "head"),
        (_Timm(), "fc_out"),
    ],
)
def test_the_head_is_left_alone_whatever_it_is_called(model, head):
    """Only names containing lm_head or embed were skipped, so a timm head or an HF classifier
    was quantized."""
    from substill.compression.quantization import QuantizedLinear, quantize_student

    report = quantize_student(model, bits=4, group_size=8)
    assert isinstance(model.body, QuantizedLinear) and report.replaced == 1
    assert type(getattr(model, head)) is torch.nn.Linear and report.skipped == [head]


def test_the_layers_the_model_calls_its_embeddings_are_left_alone():
    from substill.compression.quantization import QuantizedLinear, quantize_student

    model = _Projections()
    report = quantize_student(model, bits=4, group_size=4)
    assert isinstance(model.body, QuantizedLinear) and report.replaced == 1
    assert report.skipped == ["stem.0", "readout"]


def test_profiling_from_a_one_shot_stream_is_refused_up_front():
    """distill(profile=None) profiles the loader to its end before training: an endless stream
    never finishes, and a finite one leaves training nothing."""

    def stream():
        while True:
            yield from batches()

    teacher, student, _ = teacher_and_student()
    with pytest.raises(ValueError, match="pass profile="):
        substill.distill(teacher, student, stream(), total_steps=3)

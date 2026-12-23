"""The shared batch helpers, and the loops that used to handle batches their own way."""

from __future__ import annotations

import pytest
import torch

from substill.util.batches import IGNORE_INDEX, labels_of, logits_of, run, to_device


def test_labels_ignore_padding_and_respect_given_labels():
    ids = torch.tensor([[5, 6, 7, 0]])
    mask = torch.tensor([[1, 1, 1, 0]])
    want = [[5, 6, 7, IGNORE_INDEX]]
    assert labels_of({"input_ids": ids, "attention_mask": mask}).tolist() == want
    assert labels_of((ids, mask)).tolist() == want
    given = torch.tensor([[1, 2, 3, 4]])
    assert labels_of({"input_ids": ids, "labels": given}) is given
    assert labels_of(ids) is ids
    assert labels_of({"pixel_values": torch.zeros(1)}) is None


def test_run_passes_a_tuple_s_mask_by_name():
    """GPT-2's second positional argument is past_key_values, so the mask must go by name."""

    def model(input_ids, past_key_values=None, attention_mask=None):
        assert past_key_values is None
        return (input_ids * (1 if attention_mask is None else 10),)

    ids, mask = torch.ones(1, 2), torch.ones(1, 2)
    assert logits_of(run(model, (ids, mask))).sum() == 20
    assert logits_of(run(model, (ids, mask, torch.zeros(1, 2)))).sum() == 20  # labels unused
    assert logits_of(run(model, (ids, torch.tensor([3])))).sum() == 2  # (x, y): not a mask
    assert logits_of(run(model, {"input_ids": ids})).sum() == 2
    assert logits_of(run(model, ids)).sum() == 2
    assert to_device((ids, "meta"), "cpu")[1] == "meta"


def _toy_gpt2():
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.GPT2Config(
        vocab_size=30, n_positions=16, n_embd=16, n_layer=2, n_head=2, n_inner=32
    )
    return transformers.GPT2LMHeadModel(cfg).eval()


def test_profile_reads_a_one_shot_iterator_like_a_list():
    """profile() used to re-read the loader per branch: a generator ranked on nothing."""
    from substill import profile

    model = _toy_gpt2()
    torch.manual_seed(1)
    batches = [{"input_ids": torch.randint(5, 25, (2, 8))} for _ in range(3)]
    kw = {
        "mode": "residual",
        "rank_tol": 0.05,
        "token_weighting": "entropy",
        "n_calib_batches": 3,
        "behavioral_calib_batches": 2,
        "max_rank": 8,
    }
    from_list = profile(model, batches, **kw)
    from_iter = profile(model, iter(batches), **kw)
    assert [b.behavioral_rank for b in from_iter.branches] == [
        b.behavioral_rank for b in from_list.branches
    ]
    assert all(b.calibration_meta["pca_backend"] == "exact" for b in from_list.branches)
    with pytest.raises(ValueError, match="no batches"):
        profile(model, iter([]), **kw)


def test_distill_trains_on_tuple_batches():
    """A TensorDataset-style (input_ids, attention_mask) loader gets a real task loss."""
    from substill import distill

    teacher, student = _toy_gpt2(), _toy_gpt2()
    torch.manual_seed(2)
    ids = torch.randint(5, 25, (2, 8))
    loader = [(ids, torch.ones_like(ids))] * 3
    result = distill(
        teacher,
        student,
        loader,
        total_steps=2,
        alpha=1.0,
        beta=0.0,
        delta=0.0,
        device="cpu",
        log_every=0,
    )
    steps = [h for h in result.history if "task_loss" in h]
    assert steps and all(h["task_loss"] > 0 for h in steps)


def test_distill_trains_the_lazily_built_subspace_projectors():
    """F_ASDLoss creates projectors on the first forward, after the optimizer exists."""
    from substill import distill
    from substill.losses.subspace import F_ASDLoss

    teacher, student = _toy_gpt2(), _toy_gpt2()
    torch.manual_seed(3)
    loader = [{"input_ids": torch.randint(5, 25, (2, 8))}] * 3
    seen = {}
    orig = F_ASDLoss.forward

    def spy(self, *a, **k):
        out = orig(self, *a, **k)
        seen.setdefault("first", {n: p.detach().clone() for n, p in self.named_parameters()})
        seen["module"] = self
        return out

    F_ASDLoss.forward = spy
    try:
        distill(
            teacher,
            student,
            loader,
            total_steps=3,
            beta=1.0,
            device="cpu",
            log_every=0,
            fold_after_frac=2.0,
        )
    finally:
        F_ASDLoss.forward = orig
    now = dict(seen["module"].named_parameters())
    assert seen["first"], "no projector was built"
    assert any(not torch.equal(seen["first"][n], now[n]) for n in seen["first"])


def test_distill_trains_the_student_in_training_mode():
    """A student loaded with from_pretrained arrives in eval mode; dropout must turn on."""
    from substill import distill

    teacher, student = _toy_gpt2(), _toy_gpt2()  # both in eval mode
    modes = []
    student.register_forward_pre_hook(
        lambda m, _a: modes.append(m.training) if torch.is_grad_enabled() else None
    )
    loader = [{"input_ids": torch.randint(5, 25, (2, 8))}] * 2
    distill(teacher, student, loader, total_steps=2, beta=0.0, device="cpu", log_every=0)
    assert modes and all(modes)


def test_a_nonfinite_step_halves_the_scheduled_learning_rate_for_good(monkeypatch):
    """LambdaLR recomputes lr from base_lrs, so halving only the live lr lasted one step."""
    from substill import distill

    schedulers = []
    real = torch.optim.lr_scheduler.LambdaLR

    def spy(*a, **k):
        schedulers.append(real(*a, **k))
        return schedulers[-1]

    monkeypatch.setattr(torch.optim.lr_scheduler, "LambdaLR", spy)
    teacher, student = _toy_gpt2(), _toy_gpt2()
    calls = []

    def poison_first(_m, _i, out):
        if torch.is_grad_enabled():
            calls.append(1)
            if len(calls) == 1:
                return out * float("nan")
        return None

    student.lm_head.register_forward_hook(poison_first)
    loader = [{"input_ids": torch.randint(5, 25, (2, 8))}] * 2
    result = distill(
        teacher, student, loader, total_steps=3, beta=0.0, lr=1e-3, device="cpu", log_every=0
    )
    assert any(h.get("skipped") == "nonfinite_loss" for h in result.history)
    assert schedulers[0].base_lrs[0] == pytest.approx(5e-4)

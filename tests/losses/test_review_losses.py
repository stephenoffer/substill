"""Review fixes in the KD and subspace losses."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from substill.losses.generative_kd import (
    adaptive_skew_kl,
    distillm_skl,
    distillm_srkl,
    forward_kl,
    reverse_kl,
    skew_kl,
)
from substill.losses.procrustes import _inv_sqrt_via_eigh, procrustes_distance

KL_LOSSES = {
    "forward_kl": forward_kl,
    "reverse_kl": reverse_kl,
    "skew_kl_student_to_mix": skew_kl,
    "skew_kl_teacher_to_mix": lambda s, t: skew_kl(s, t, direction="teacher_to_mix"),
    "distillm_skl": distillm_skl,
    "distillm_srkl": distillm_srkl,
    "adaptive_skew_kl_student_to_mix": adaptive_skew_kl,
    "adaptive_skew_kl_teacher_to_mix": lambda s, t: adaptive_skew_kl(
        s, t, direction="teacher_to_mix"
    ),
}


@pytest.mark.parametrize("name", KL_LOSSES)
@pytest.mark.parametrize("side", ["teacher", "student", "both"])
def test_kl_losses_are_finite_with_a_masked_vocabulary_column(name, side):
    """0 * (-inf) is NaN: a -inf logit (a banned or padded token) made the KL NaN."""
    loss_fn = KL_LOSSES[name]
    g = torch.Generator().manual_seed(0)
    s = torch.randn(2, 3, 7, generator=g)
    t = torch.randn(2, 3, 7, generator=g)
    if side in ("teacher", "both"):
        t[..., -1] = float("-inf")
    if side in ("student", "both"):
        s[..., -1] = float("-inf")
    s.requires_grad_()
    loss = loss_fn(s, t)
    if (side, name) in (("student", "forward_kl"), ("teacher", "reverse_kl")):
        # One side puts mass where the other has none: the KL is infinite, and must not be NaN.
        assert float(loss) == float("inf")
        return
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(s.grad).all()
    if side == "both":  # the column carries no mass on either side: as if it were absent
        s2 = s.detach()[..., :-1].clone().requires_grad_()
        ref = loss_fn(s2, t[..., :-1])
        assert float(loss) == pytest.approx(float(ref), rel=1e-5, abs=1e-7)


@pytest.mark.parametrize("direction", ["student_to_mix", "teacher_to_mix"])
def test_adaptive_skew_kl_alpha_carries_no_gradient(direction):
    """alpha depends on the student's entropy; with its gradient kept, the student could lower
    the loss by raising its own entropy instead of matching the teacher."""
    g = torch.Generator().manual_seed(0)
    s = torch.randn(2, 5, 11, generator=g).requires_grad_()
    t = torch.randn(2, 5, 11, generator=g)
    loss, alpha = adaptive_skew_kl(s, t, direction=direction, return_alpha=True)
    assert not alpha.requires_grad
    assert ((alpha > 0.1) & (alpha < 0.9)).all()  # unclamped, so the clamp hides nothing
    (grad,) = torch.autograd.grad(loss, s)

    a = alpha.unsqueeze(-1)  # the same skew KL with the per-token alpha held fixed
    t_logp, s_logp = t.log_softmax(-1), s.log_softmax(-1)
    log_mix = torch.logaddexp(t_logp + a.log(), s_logp + (-a).log1p())
    p_logp = s_logp if direction == "student_to_mix" else t_logp
    ref = (p_logp.exp() * (p_logp - log_mix)).sum(-1).mean()
    (want,) = torch.autograd.grad(ref, s)
    assert torch.allclose(grad, want, atol=1e-7, rtol=1e-5), (grad - want).abs().max()


@pytest.mark.parametrize("student_dtype", [torch.float32, torch.bfloat16])
def test_distill_runs_with_a_bf16_teacher(student_dtype):
    """F_ASDLoss multiplied an fp32 student's coefficients by a bf16 teacher's, and built its
    projector in bf16, where the orthogonal parametrization has no CPU kernel."""
    transformers = pytest.importorskip("transformers")
    import substill

    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(
        vocab_size=61,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    teacher = transformers.LlamaForCausalLM(cfg).eval().to(torch.bfloat16)
    g = torch.Generator().manual_seed(1)
    ids = [torch.randint(0, 61, (2, 16), generator=g) for _ in range(4)]
    loader = [{"input_ids": t, "labels": t} for t in ids]
    prof = substill.profile(teacher, loader, n_calib_batches=2, behavioral_calib_batches=1)
    student = substill.build_student(teacher, prof, arch_multiplier=0.5).to(student_dtype)
    result = substill.distill(
        teacher,
        student,
        loader,
        profile=prof,
        total_steps=3,
        on_policy_start=2.0,
        teacher_correction_steps=0,
        quantize=False,
        log_every=0,
    )
    steps = [h for h in result.history if "sub_loss" in h]
    assert len(steps) == 3
    assert all(torch.isfinite(torch.tensor(h["total_loss"])) for h in steps)


@pytest.mark.parametrize("width", [4, 6])
def test_a_branch_folded_before_its_first_forward_checks_its_width(width):
    """With no projector yet, the fold marked the branch folded without knowing the student's
    width, and the next forward raised if that width was not the retained rank."""
    from substill.api import BranchProfile, TeacherProfile
    from substill.losses.subspace import F_ASDLoss, gram_distance

    bp = BranchProfile(
        name="a",
        kind="block.residual",
        module_path="a",
        principal_components=torch.eye(8),
        eigenvalues=torch.linspace(5.0, 1.0, 8),
        behavioral_rank=4,
        variance_rank=8,
        channels=8,
    )
    loss_fn = F_ASDLoss(TeacherProfile(branches=[bp]), objective="gram", normalize_features=False)
    assert loss_fn.fold_projectors_into_() == []
    g = torch.Generator().manual_seed(0)
    s, t = torch.randn(2, 3, width, generator=g), torch.randn(2, 3, 8, generator=g)
    loss = loss_fn({"a": s}, {"a": t})
    if width == 4:  # the width is the retained rank: compared directly, no projector
        assert "a" not in loss_fn.projectors
        want = gram_distance(s.reshape(-1, 4), t.reshape(-1, 8)[:, :4])
        assert float(loss) == pytest.approx(float(want))
    else:  # it is not: the branch gets a projector, as if it had never been folded
        assert tuple(loss_fn.projectors["a"].weight.shape) == (4, 6)
        assert torch.isfinite(loss)


def _unit_rows(N, k, seed):
    g = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(N, k, generator=g), dim=-1)


def _fully_whitened(Z, eps=1e-5):
    """The whitening before the fix: each side by its own sample second moment."""
    return Z @ _inv_sqrt_via_eigh(Z.T @ Z / (Z.shape[0] - 1), eps)


@pytest.mark.parametrize("N", [8, 32, 64])
def test_whitened_procrustes_does_not_collapse_when_tokens_are_few(N):
    """With N <= k real tokens, whitening each side by its own second moment made both Grams
    (N - 1) I, so some rotation matched any two inputs: the loss and its gradient were ~0."""
    k = 64
    Zs, Zt = _unit_rows(N, k, 0).requires_grad_(), _unit_rows(N, k, 1)
    loss = procrustes_distance(Zs, Zt)
    # At N <= k the whitening is a scale normalization only: unit rows give unwhitened Procrustes.
    assert float(loss) == pytest.approx(float(procrustes_distance(Zs, Zt, whiten=False)), rel=1e-4)
    assert float(loss) > 0.01
    loss.backward()
    assert Zs.grad.norm() > 1e-2


def test_whitened_procrustes_is_unchanged_with_many_tokens():
    k, N = 64, 4096
    Zs, Zt = _unit_rows(N, k, 0), _unit_rows(N, k, 1)
    old = procrustes_distance(_fully_whitened(Zs), _fully_whitened(Zt), whiten=False)
    assert float(procrustes_distance(Zs, Zt)) == pytest.approx(float(old), rel=1e-3)


def test_whitened_procrustes_stays_rotation_invariant():
    k, N = 16, 40  # between the two regimes: partly shrunk
    Zs, Zt = _unit_rows(N, k, 0), _unit_rows(N, k, 1)
    R = torch.linalg.qr(torch.randn(k, k, generator=torch.Generator().manual_seed(2)))[0]
    base = procrustes_distance(Zs, Zt)
    assert float(procrustes_distance(Zs @ R, Zt)) == pytest.approx(float(base), abs=1e-5)
    assert float(procrustes_distance(Zs, Zt @ R)) == pytest.approx(float(base), abs=1e-5)


def test_token_weights_and_eval_kl_are_finite_with_a_masked_vocabulary_column():
    """A -inf logit has p = 0; entropy, disagreement and distill's KL report must not go NaN."""
    from substill.profiling.token_weighting import disagreement_weights, entropy_weights
    from substill.training.distill import _eval_kl

    torch.manual_seed(0)
    t = torch.randn(2, 5, 7)
    s = torch.randn(2, 5, 7)
    t[..., 3] = float("-inf")
    assert torch.isfinite(entropy_weights(t)).all()
    assert torch.isfinite(disagreement_weights(t, s)).all()

    class Fixed(torch.nn.Module):
        def __init__(self, logits):
            super().__init__()
            self.logits = logits
            self.w = torch.nn.Parameter(torch.zeros(()))

        def forward(self, input_ids=None, **_):
            return self.logits + self.w

    batches = [{"input_ids": torch.zeros(2, 5, dtype=torch.long)}]
    assert math.isfinite(_eval_kl(Fixed(t), Fixed(s), batches, "cpu"))
    assert math.isfinite(_eval_kl(Fixed(s), Fixed(t), batches, "cpu", direction="reverse"))

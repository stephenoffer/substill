"""Regressions for the December 2026 math review: each test fails on the code it fixed."""

from __future__ import annotations

import torch
from torch import nn

from substill.compression.factored_linear import FactoredLinear
from substill.losses.subspace import cka_distance
from substill.profiling.behavioral_rank import _weighted_kl
from substill.profiling.functional_score import _GradHook


def test_cka_distance_of_identical_large_activations_is_zero():
    """sqrt(den_s * den_t) overflowed float32 at activation scale 3000, giving distance 1."""
    torch.manual_seed(0)
    Z = torch.randn(8192, 16) * 3000
    assert float(cka_distance(Z, Z)) < 1e-4


def test_factored_linear_from_biased_teacher_with_fewer_output_directions():
    """A k_out < d_out basis used to crash copying a k_out-long bias into a d_out one; the
    output must equal the teacher's projected onto span(V_out)."""
    torch.manual_seed(0)
    lin = nn.Linear(10, 12)
    V_in = torch.linalg.qr(torch.randn(10, 10))[0]
    V_out = torch.linalg.qr(torch.randn(12, 5))[0]
    fl = FactoredLinear.from_teacher(lin, V_in, V_out)
    x = torch.randn(7, 10)
    want = lin(x) @ V_out @ V_out.T
    assert torch.allclose(fl(x), want, atol=1e-5)


def test_grad_hook_captures_the_sliced_branch_gradient():
    """The hook used to sit on a fresh slice nothing downstream read, so it never fired."""
    torch.manual_seed(0)
    lin = nn.Linear(4, 9)
    hook = _GradHook("k", (3, 6))
    hook.install(lin)
    x = torch.randn(2, 4)
    out = lin(x)
    w = torch.randn(9)
    (out @ w).sum().backward()
    assert hook.captured_grad is not None
    assert torch.allclose(hook.captured_grad, w[3:6].expand(2, 3))


def test_behavioral_rank_kl_pools_over_tokens_not_batches():
    """The score averaged per-batch means, so a 1-token batch weighed as much as a 3-token one.
    Pooled, it must equal the plain mean over all four tokens."""
    torch.manual_seed(0)
    ref = [torch.randn(1, 1, 5), torch.randn(1, 3, 5)]
    pat = [r + torch.randn_like(r) for r in ref]
    total = weight = 0.0
    for r, q in zip(ref, pat, strict=True):
        s, n = _weighted_kl(r, q, None)
        total, weight = total + s, weight + n
    per_tok = [
        (r.softmax(-1) * (r.log_softmax(-1) - q.log_softmax(-1))).sum(-1).flatten()
        for r, q in zip(ref, pat, strict=True)
    ]
    assert abs(total / weight - float(torch.cat(per_tok).mean())) < 1e-6


def test_narrow_gpt2_keeps_the_teachers_head_width():
    """Absorbed heads must be whole teacher heads. The old default kept the teacher's head
    count, so a narrower k made every head narrower than the teacher's."""
    from transformers import GPT2Config, GPT2LMHeadModel

    from substill.compression.seq_absorb import build_narrow_gpt2

    teacher = GPT2LMHeadModel(GPT2Config(n_embd=64, n_head=4, n_layer=1, vocab_size=50))
    student = build_narrow_gpt2(teacher, k=32, inner=64)
    assert student.config.n_embd // student.config.n_head == 16


def test_refreshing_a_folded_branch_with_the_same_profile_keeps_the_basis():
    """A fold moves the projector's rotation into V (V @ W). Refreshing with the unchanged
    profile used to overwrite that with the raw PCA columns, dropping the rotation."""
    from substill.api import BranchProfile, TeacherProfile
    from substill.losses.subspace import F_ASDLoss

    torch.manual_seed(0)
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
    prof = TeacherProfile(branches=[bp])
    loss_fn = F_ASDLoss(prof, objective="gram", normalize_features=False)
    s_hid, t_hid = torch.randn(2, 3, 4), torch.randn(2, 3, 8)
    loss_fn({"a": s_hid}, {"a": t_hid})
    with torch.no_grad():
        loss_fn.projectors["a"].weight = torch.linalg.qr(torch.randn(4, 4))[0]
    assert loss_fn.fold_projectors_into_() == []
    folded = loss_fn._get_v("a").clone()
    loss_fn.refresh_from_profile(prof)
    assert torch.allclose(loss_fn._get_v("a"), folded, atol=1e-5)


def test_distillm_divergences_match_their_definitions():
    """DistiLLM (Ko et al., 2024): SKL = KL(p || a p + (1-a) q), SRKL = KL(q || a q + (1-a) p),
    p the teacher, q the student, a = 0.1. `skew_kl`'s default is neither."""
    from substill.losses.generative_kd import kd_loss

    torch.manual_seed(0)
    s, t = torch.randn(2, 3, 11) * 3, torch.randn(2, 3, 11) * 3
    p, q = t.softmax(-1), s.softmax(-1)

    def kl(a, b):
        return (a * (a.log() - b.log())).sum(-1).mean()

    assert torch.allclose(kd_loss("distillm_skl")(s, t), kl(p, 0.1 * p + 0.9 * q), atol=1e-6)
    assert torch.allclose(kd_loss("distillm_srkl")(s, t), kl(q, 0.1 * q + 0.9 * p), atol=1e-6)

"""KD-driven channel selection: the gate must be a faithful, hardenable relaxation.

Two invariants make `substill/vision/gated.py` a valid vision analog of LRD:

1. A fully-open gate reproduces the teacher block, so phase 1 starts at the teacher and the
   budget penalty is the only pressure closing channels.
2. Selection commutes with BatchNorm and ReLU, so a 0/1 gate on exactly the channels a narrow
   student keeps computes that student. Hardening the *learned* gates is still not
   function-preserving, unlike `RestrictedLlama.fold()`: the student is rebuilt from the
   teacher's weights, without the kept gates' soft values or the phase-1 weights (see
   `substill/vision/gated.py`).
"""

from __future__ import annotations

import copy

import pytest
import torch

pytest.importorskip("torchvision")

from torchvision.models.resnet import Bottleneck, ResNet  # noqa: E402

from substill.vision.gated import (  # noqa: E402
    GatedBottleneck,
    distill_gated_then_harden,
    install_channel_gates,
)


def _tiny():
    torch.manual_seed(0)
    m = ResNet(Bottleneck, [1, 1, 1, 1], num_classes=10).eval()
    # give the BNs non-trivial running stats so the gate/ReLU interaction is exercised
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.normal_(0, 0.3)
            mod.running_var.uniform_(0.5, 1.5)
    return m


def test_open_gate_reproduces_the_block():
    """With gate logits at +inf the GatedBottleneck must equal the wrapped block exactly."""
    m = _tiny()
    blk = next(b for b in m.modules() if isinstance(b, Bottleneck))
    g = GatedBottleneck(blk).eval()
    with torch.no_grad():
        g.g1.fill_(50.0)  # sigmoid(50) == 1
        g.g2.fill_(50.0)
        x = torch.randn(2, blk.conv1.in_channels, 8, 8)
        assert torch.allclose(g(x), blk(x), atol=1e-5), (g(x) - blk(x)).abs().max()


def test_hard_gates_on_the_kept_channels_compute_the_narrow_student():
    """Invariant 2, checked where `build_resnet_student` actually narrows: at
    ``width_ratio=1.0`` it copies every block, so the full-width test cannot see the absorbed
    convolutions or the BatchNorm slices."""
    from substill.vision import build_resnet_student, channel_variance_scores

    teacher = _tiny()
    with torch.no_grad():
        for mod in teacher.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.weight.normal_(1.0, 0.2)
                mod.bias.normal_(0.0, 0.2)
    calib = [torch.randn(4, 3, 32, 32) for _ in range(2)]
    scores = channel_variance_scores(teacher, calib, n_batches=2)
    student, info = build_resnet_student(teacher, scores, width_ratio=0.5)

    gated_teacher = copy.deepcopy(teacher)
    for name, g in install_channel_gates(gated_teacher).items():
        k = info[name]["s_width"]
        assert k < info[name]["width"]
        with torch.no_grad():
            for logit, conv in ((g.g1, "conv1"), (g.g2, "conv2")):
                logit.fill_(-float("inf"))  # sigmoid: exactly 0
                logit[scores[name][conv].topk(k).indices] = float("inf")  # exactly 1
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        want, got = gated_teacher(x), student(x)
    assert torch.allclose(got, want, atol=1e-5), (got - want).abs().max()


def test_install_gates_preserves_the_forward():
    """Installing all-open gates across the model must not change its output."""
    m = _tiny()
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        y0 = m(x)
    gated = install_channel_gates(m)
    for g in gated.values():
        with torch.no_grad():
            g.g1.fill_(50.0)
            g.g2.fill_(50.0)
    with torch.no_grad():
        y1 = m(x)
    assert torch.allclose(y0, y1, atol=1e-5), (y0 - y1).abs().max()


def test_gates_receive_gradient_from_kd():
    """The gate logits must get a gradient from the KD loss, or phase 1 learns nothing."""
    import torch.nn.functional as F

    teacher = _tiny()
    student = _tiny()
    gated = install_channel_gates(student)
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        tl = teacher(x)
    loss = F.kl_div(
        F.log_softmax(student(x), -1), F.log_softmax(tl, -1), reduction="batchmean", log_target=True
    )
    loss.backward()
    assert all(g.g1.grad is not None and g.g1.grad.abs().sum() > 0 for g in gated.values())


def test_gates_land_on_the_block_device():
    """Installed gates must share the block's device.

    Regression guard: a CUDA model got CPU gate parameters and only crashed on GPU, which a
    CPU-only smoke test cannot catch. Assert placement matches wherever the block lives.
    """
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = _tiny().to(dev)
    gated = install_channel_gates(m)
    for g in gated.values():
        assert g.g1.device.type == dev and g.g2.device.type == dev
    # and the forward runs on that device without a mismatch
    x = torch.randn(2, 3, 32, 32, device=dev)
    m(x)


def test_pipeline_returns_matched_width_student():
    """The hardened student must have the width the ratio asks for, and run end to end."""
    teacher = _tiny()
    train = [(torch.randn(4, 3, 32, 32), torch.randint(0, 10, (4,))) for _ in range(4)]
    out = distill_gated_then_harden(
        teacher,
        train,
        width_ratio=0.5,
        gate_steps=3,
        finetune_steps=3,
        device="cpu",
        val_loader=train[:1],
    )
    assert out["final_top1"] is not None
    # every compressed bottleneck kept half (rounded) of its inner channels
    narrowed = [i for i in out["info"].values() if i["s_width"] != i["width"]]
    assert narrowed, "no bottleneck was narrowed"
    for info in narrowed:
        assert info["s_width"] == max(1, round(info["width"] * 0.5))


def test_gating_trains_weights_and_leaves_the_teacher_as_it_was():
    """Phase 1 copies a frozen teacher; its copy must still train, and the caller's teacher
    keeps its requires_grad flags."""
    teacher = _tiny()
    teacher.requires_grad_(True)
    train = [(torch.randn(4, 3, 32, 32), torch.randint(0, 10, (4,))) for _ in range(2)]
    out = distill_gated_then_harden(
        teacher, train, width_ratio=0.5, gate_steps=2, finetune_steps=1, device="cpu"
    )
    assert all(p.requires_grad for p in teacher.parameters())
    assert isinstance(out["student"], torch.nn.Module)
    with pytest.raises(ValueError, match="no batches"):
        distill_gated_then_harden(
            teacher, [], width_ratio=0.5, gate_steps=1, finetune_steps=1, device="cpu"
        )


def test_a_resnet_without_bottlenecks_is_an_error_not_a_silent_copy():
    from torchvision.models import resnet18

    from substill.vision import build_resnet_student

    basic = resnet18(num_classes=10)
    with pytest.raises(ValueError, match="Bottleneck"):
        build_resnet_student(basic, {}, width_ratio=0.5)


def test_gating_trains_a_bf16_teachers_copy_as_fp32_would(monkeypatch):
    """Phase 1 stepped a bf16 copy in place: at its lr no batch-norm gain moved in 20 steps."""
    import copy

    from substill.vision import gated

    copies, real = [], gated.install_channel_gates

    def spy(model, **kwargs):
        copies.append((model, model.bn1.weight.detach().float().clone()))
        return real(model, **kwargs)

    monkeypatch.setattr(gated, "install_channel_gates", spy)
    bf16 = _tiny().to(torch.bfloat16)
    x = [torch.randn(4, 3, 32, 32).bfloat16() for _ in range(2)]
    y = [torch.randint(0, 10, (4,)) for _ in range(2)]
    for teacher, dtype in ((bf16, torch.bfloat16), (copy.deepcopy(bf16).float(), torch.float32)):
        train = [(a.to(dtype), b) for a, b in zip(x, y, strict=True)]
        distill_gated_then_harden(
            teacher, train, width_ratio=0.5, gate_steps=20, finetune_steps=1, device="cpu"
        )
    (half, start), (full, _) = copies
    moved = (half.bn1.weight.detach().float() - start).norm()
    assert 0.5 < moved / (full.bn1.weight.detach() - start).norm() < 2  # was 0

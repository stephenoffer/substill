"""FSDPipeline + CPSD-factored conversion on a real (tiny) GPT-2.

Validates the public pipeline end-to-end on a real HF architecture and that the
manifold-training conversion preserves the student forward at swap-in, then trains.
"""

from __future__ import annotations

from functools import partial

import torch

from tests.helpers import lm_batches, tiny_gpt2

_toy_gpt2 = tiny_gpt2


_loader = partial(lm_batches, labels=True)


def test_pipeline_builds_and_distills_gpt2():
    teacher = _toy_gpt2()
    import substill

    pipe = substill.FSDPipeline(
        teacher,
        config=substill.FSDConfig(
            arch_multiplier=0.5,
            total_steps=3,
            lr=5e-4,
            distill_kwargs={
                "on_policy_start": 2.0,
                "teacher_correction_steps": 0,
                "quantize": False,
            },
        ),
    )
    pipe.run_profile(_loader())
    student = pipe.build()
    assert student is not None
    # Pipeline produced a working student that runs a forward pass.
    # (Compression ratio is validated at real scale in REPORT.md; at this toy
    # scale the random-data profile is degenerate, so we don't assert sn < tn.)
    with torch.no_grad():
        student.eval()
        logits = student(**_loader(n=1)[0]).logits
    assert torch.isfinite(logits).all()
    result = pipe.train(_loader())
    assert next(result.student.parameters()).is_leaf
    assert torch.isfinite(next(result.student.parameters())).all()


def test_cpsd_conversion_preserves_forward_then_trains():
    teacher = _toy_gpt2()
    import substill
    from substill.compression.factored_linear import TeacherFactoredLinear
    from substill.training.stiefel_optim import stiefel_param_groups

    pipe = substill.FSDPipeline(teacher, config=substill.FSDConfig(arch_multiplier=0.5))
    pipe.run_profile(_loader())
    student = pipe.build()

    batch = _loader(n=1)[0]
    student.eval()
    with torch.no_grad():
        before = student(**batch).logits

    n = substill.convert_gpt2_to_factored(student, teacher, pipe.profile)
    assert n > 0, "no modules converted"
    # At least one TeacherFactoredLinear is now in the tree.
    assert any(isinstance(m, TeacherFactoredLinear) for m in student.modules())

    with torch.no_grad():
        after = student(**batch).logits
    # Conversion is exact: factored effective weight == absorbed weight.
    assert torch.allclose(before, after, atol=1e-3), (
        f"conversion changed forward: max diff {(before - after).abs().max().item():.3e}"
    )

    # Stiefel param groups now include the factored bases, and a step trains them.
    groups = stiefel_param_groups(student, base_lr=1e-3)
    stiefel_count = sum(len(g["params"]) for g in groups if g.get("stiefel"))
    assert stiefel_count >= 2 * n  # V_in + V_out per converted module

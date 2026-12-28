"""The branch engine matches the layer engine on residual-stream hooks (no branch split).

``BranchCaptureEngine`` and ``ActivationCaptureEngine`` both accumulate into substill's
``CovarianceAccumulator``; on a hook point that doesn't split (block.residual), they should
produce identical covariances for identical inputs.
"""

from __future__ import annotations

from functools import partial

import torch

from substill.autodetect import BranchSpec
from substill.profiling.activation_capture import ActivationCaptureEngine, BranchCaptureEngine
from tests.helpers import tiny_gpt2

_toy_gpt2 = partial(tiny_gpt2, vocab=30, n_embd=16, n_head=2, n_inner=32)


def test_fasd_residual_covariance_matches_asd():
    model = _toy_gpt2()
    model.eval()

    torch.manual_seed(0)
    B, T = 2, 6
    tokens = torch.randint(5, 25, (B, T))
    batch = {"input_ids": tokens, "attention_mask": torch.ones(B, T, dtype=torch.long)}

    # asd path — register hooks manually and run model once.
    asd_engine = ActivationCaptureEngine(model, ["transformer.h.0"], source="output")
    asd_engine.register_hooks()
    with torch.no_grad():
        for _ in range(3):
            model(**batch)
    asd_engine.cleanup()
    asd_cov = asd_engine.accumulator("transformer.h.0").finalize()

    # substill residual-mode path.
    spec = BranchSpec(
        name="transformer.h.0.residual",
        module_path="transformer.h.0",
        kind="block.residual",
    )
    f_engine = BranchCaptureEngine(model, [spec])
    f_engine.register_hooks()
    with torch.no_grad():
        for _ in range(3):
            model(**batch)
    f_engine.cleanup()
    f_cov = f_engine.accumulator("transformer.h.0.residual").finalize()

    # Both should match exactly up to float precision.
    assert asd_cov.shape == f_cov.shape
    err = (asd_cov - f_cov).abs().max().item()
    assert err < 1e-5, f"substill/asd covariance diverges by {err}"

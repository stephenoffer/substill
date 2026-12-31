"""Device handling: models stay where they are unless asked, and measuring leaves them as found."""

from __future__ import annotations

import warnings

import pytest
import torch
from torch import nn

from substill.util.device import accum_device, eval_mode, resolve_device


def test_none_keeps_the_model_where_it_is_and_an_explicit_device_moves_it():
    model = nn.Linear(4, 4)
    assert resolve_device(model) == torch.device("cpu")
    model = model.to(torch.float64)
    assert resolve_device(model, "cpu") == torch.device("cpu")


def test_a_dispatched_model_is_never_moved():
    """A device_map model spans devices; .to() on it would break it."""
    model = nn.Linear(4, 4)
    model.hf_device_map = {"a": 0, "b": 1}  # what accelerate sets when it dispatches
    moved = []
    model.to = lambda *a, **k: moved.append(a)  # would be wrong to call
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert resolve_device(model, "cpu") == torch.device("cpu")  # already its input device
    with pytest.warns(RuntimeWarning, match="dispatched"):
        resolve_device(model, "meta")
    assert moved == []


def test_eval_mode_restores_each_model_s_own_mode():
    a, b = nn.Dropout(), nn.Dropout()
    b.eval()
    with eval_mode(a, b):
        assert not a.training and not b.training
    assert a.training and not b.training


def test_float64_statistics_leave_apple_gpus_for_the_cpu():
    assert accum_device("mps") == torch.device("cpu")
    assert accum_device("cpu") == torch.device("cpu")
    assert accum_device(torch.device("cuda", 1)) == torch.device("cuda", 1)


def test_measuring_a_teacher_leaves_it_in_training_mode():
    transformers = pytest.importorskip("transformers")
    from substill import profile
    from substill.compression.llama_absorb import llama_residual_second_moment

    cfg = transformers.LlamaConfig(
        vocab_size=50,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=16,
    )
    model = transformers.LlamaForCausalLM(cfg).train()
    batches = [{"input_ids": torch.randint(0, 50, (2, 6))}]
    llama_residual_second_moment(model, batches)
    profile(
        model,
        batches,
        mode="residual",
        rank_tol=0.5,
        n_calib_batches=1,
        behavioral_calib_batches=1,
        max_rank=4,
    )
    assert model.training


def test_to_float64_moves_before_it_widens():
    """An Apple GPU tensor can't be cast to float64 where it is, so the helper moves it first."""
    from substill.util.device import to_float64

    x = torch.randn(3, 2)
    y = to_float64(x)
    assert y.dtype == torch.float64 and y.device.type == "cpu" and torch.equal(y.float(), x)
    if torch.backends.mps.is_available():
        try:
            m = torch.randn(3, 2, device="mps")
        except RuntimeError:  # an MPS build that can't run kernels here
            return
        z = to_float64(m)
        assert z.dtype == torch.float64 and z.device.type == "cpu"
        assert torch.equal(z.float(), m.cpu())


def test_the_mlp_refit_takes_an_apple_gpu_writer():
    """refit_writer and energy_units widen an MPS writer to float64 on the CPU, not in place."""
    from substill.compression.mlp_width import energy_units, refit_writer

    if not torch.backends.mps.is_available():
        pytest.skip("needs an Apple GPU")
    try:
        writer = torch.randn(4, 6, device="mps")
    except RuntimeError:
        pytest.skip("this MPS build can't run kernels here")
    x = torch.randn(32, 6)
    gram = (x.T @ x).double()
    units = energy_units(gram, writer, keep=3)
    fit = refit_writer(gram, writer, units)
    ref = refit_writer(gram, writer.cpu(), units)
    assert fit.device.type == "mps" and torch.allclose(fit.cpu(), ref, atol=1e-5)


def test_grams_and_ranks_take_apple_gpu_tensors():
    """The shared Gram helper and the variance rank used to cast or compare across devices."""
    from substill.api import _variance_rank
    from substill.compression.mlp_width import _gram

    if not torch.backends.mps.is_available():
        pytest.skip("needs an Apple GPU")
    try:
        a = torch.randn(8, 4, device="mps")
    except RuntimeError:
        pytest.skip("this MPS build can't run kernels here")
    g = _gram(a)
    assert g.dtype == torch.float64 and torch.allclose(g, (a.cpu().T @ a.cpu()).double(), atol=1e-5)
    eig = torch.tensor([4.0, 2.0, 1.0, 0.5], device="mps")
    assert _variance_rank(eig, 0.9) == _variance_rank(eig.cpu(), 0.9)

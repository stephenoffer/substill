"""Regressions for the December 2026 profiling review: each test fails on the code it fixed."""

from __future__ import annotations

import enum

import pytest
import torch
from torch import nn

from substill.api import TeacherProfile


def test_layer_capture_leaves_no_hook_behind_on_a_bad_layer_name():
    """Hooks went on one module at a time before the try, so a bad later name left the earlier
    hook on the caller's model, still accumulating."""
    from substill.profiling.activation_capture import ActivationCaptureEngine

    net = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    engine = ActivationCaptureEngine(net, ["0", "missing"])
    with pytest.raises(AttributeError):
        engine.run([torch.randn(2, 4)])
    assert not net[0]._forward_hooks


class _Kind(str, enum.Enum):
    A = "a"


@pytest.mark.parametrize("value", ["numpy-float", "str-enum"])
def test_profile_save_refuses_values_the_loader_cannot_read(tmp_path, value):
    """isinstance let float and str subclasses through; the weights-only loader then refused
    their classes, with a message blaming an old pickle."""
    np = pytest.importorskip("numpy")
    v = np.float64(0.5) if value == "numpy-float" else _Kind.A
    prof = TeacherProfile(branches=[], meta={"x": v})
    with pytest.raises(TypeError, match="meta.x"):
        prof.save(tmp_path / "p.pt")


def test_profile_save_still_takes_plain_values(tmp_path):
    meta = {"f": 0.5, "i": 3, "s": "x", "b": True, "n": None, "l": [1, (2, 3)], "t": torch.ones(2)}
    TeacherProfile(branches=[], meta=meta).save(tmp_path / "p.pt")
    back = TeacherProfile.load(tmp_path / "p.pt").meta
    assert {k: v for k, v in back.items() if k != "t"} == {
        k: v for k, v in meta.items() if k != "t"
    }
    assert torch.equal(back["t"], meta["t"])


def _tiny(family):
    """A one-layer BLOOM or GPT-Neo: a `transformer.h` model without the GPT-2 layout."""
    tf = pytest.importorskip("transformers")
    if family == "bloom":
        cfg = tf.BloomConfig(vocab_size=64, hidden_size=32, n_layer=1, n_head=4)
        return tf.BloomForCausalLM(cfg).eval()
    cfg = tf.GPTNeoConfig(
        vocab_size=64, hidden_size=32, num_layers=1, num_heads=4, attention_types=[[["global"], 1]]
    )
    return tf.GPTNeoForCausalLM(cfg).eval()


@pytest.mark.parametrize("family", ["bloom", "gpt_neo"])
def test_gpt2_detector_does_not_claim_other_transformer_h_models(family):
    """Any model with `transformer.h` got GPT-2 branch paths, which profile() then failed on."""
    from substill.autodetect import autodetect_branches

    model = _tiny(family)
    with pytest.raises(NotImplementedError):
        autodetect_branches(model)
    # A residual branch is a whole block, which every `transformer.h` model has.
    assert [b.module_path for b in autodetect_branches(model, mode="residual")] == [
        "transformer.h.0"
    ]


def test_a_registered_detector_runs_before_the_built_ins():
    from substill import autodetect
    from substill.autodetect import BranchSpec, autodetect_branches, register

    mine = [BranchSpec("mlp", "transformer.h.0.mlp.dense_4h_to_h", "ffn.down")]
    before = list(autodetect._DETECTORS)
    register("mine", lambda model, mode: mine)
    try:
        assert autodetect_branches(_tiny("bloom")) == mine
    finally:
        autodetect._DETECTORS[:] = before

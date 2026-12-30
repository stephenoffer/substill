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


def test_bootstrap_angles_compare_every_pair_at_one_common_rank(monkeypatch):
    """With split ranks 10, 10 and 5, the 10-vs-10 pair was compared at rank 10 and cut to its
    five smallest angles. Its top-10 spans match, so that read 0 degrees, though its top-5
    subspaces differ by a 90 degree direction; the reported max was the 45 degrees each makes
    with the third split."""
    from types import SimpleNamespace

    from substill.profiling import stability

    eye = torch.eye(32)
    halfway = (eye[:, 4:5] + eye[:, 5:6]) / 2**0.5
    bases = [
        eye[:, :10],
        eye[:, [0, 1, 2, 3, 5, 4, 6, 7, 8, 9]],  # e4 and e5 swap places across the top-5 edge
        torch.cat([eye[:, :4], halfway], dim=1),
    ]

    class _Analyzer:
        def __init__(self, **kw):
            pass

        def analyze(self, name, cov, source):
            return SimpleNamespace(principal_components=bases.pop(0))

    monkeypatch.setattr(stability, "SVDAnalyzer", _Analyzer)
    data = [(torch.randn(4), torch.zeros(1)) for _ in range(8)]
    out = stability.bootstrap_principal_angles(
        nn.Sequential(nn.Linear(4, 4)), data, ["0"], n_boot=3, batch_size=4, num_workers=0
    )["0"]
    assert out.k == 5
    assert out.max_angle_deg == pytest.approx(90.0, abs=1e-3)

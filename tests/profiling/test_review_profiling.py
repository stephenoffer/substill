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

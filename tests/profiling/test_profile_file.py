"""TeacherProfile files round-trip, and loading one never runs code from it."""

from __future__ import annotations

import pickle

import pytest
import torch

from substill.api import BranchProfile, TeacherProfile

RAN = []


def _record():  # what a malicious pickle would try to call on load
    RAN.append(True)


class _Payload:
    def __reduce__(self):
        return (_record, ())


def _profile():
    b = BranchProfile(
        name="a",
        kind="block.residual",
        module_path="a",
        principal_components=torch.eye(4),
        eigenvalues=torch.arange(4.0),
        behavioral_rank=2,
        variance_rank=3,
        channels=4,
        kl_curve=[(1, 0.5), (2, 0.1)],
        slice=(0, 4),
        calibration_meta={"n_samples": 8, "pca_backend": "exact"},
    )
    return TeacherProfile(branches=[b], meta={"mode": "residual", "rank_tol": 0.02})


def test_profile_round_trips(tmp_path):
    p = _profile()
    p.save(tmp_path / "p.pt")
    q = TeacherProfile.load(tmp_path / "p.pt")
    a, b = p.branches[0], q.branches[0]
    assert torch.equal(a.principal_components, b.principal_components)
    assert torch.equal(a.eigenvalues, b.eigenvalues)
    assert (b.kl_curve, b.slice, b.calibration_meta) == (a.kl_curve, a.slice, a.calibration_meta)
    assert (b.behavioral_rank, b.variance_rank, q.meta) == (2, 3, p.meta)


def test_loading_a_pickle_never_runs_its_code(tmp_path):
    path = tmp_path / "evil.pt"
    path.write_bytes(pickle.dumps(_Payload()))
    with pytest.raises(ValueError, match="re-run substill.profile"):
        TeacherProfile.load(path)
    assert RAN == []


def test_saving_rejects_values_that_would_need_pickle(tmp_path):
    p = _profile()
    p.meta["device"] = torch.device("cpu")
    with pytest.raises(TypeError, match="cannot be saved"):
        p.save(tmp_path / "p.pt")

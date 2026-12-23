"""The shared batch helpers, and the loops that used to handle batches their own way."""

from __future__ import annotations

import pytest
import torch

from substill.util.batches import IGNORE_INDEX, labels_of, logits_of, run, to_device


def test_labels_ignore_padding_and_respect_given_labels():
    ids = torch.tensor([[5, 6, 7, 0]])
    mask = torch.tensor([[1, 1, 1, 0]])
    want = [[5, 6, 7, IGNORE_INDEX]]
    assert labels_of({"input_ids": ids, "attention_mask": mask}).tolist() == want
    assert labels_of((ids, mask)).tolist() == want
    given = torch.tensor([[1, 2, 3, 4]])
    assert labels_of({"input_ids": ids, "labels": given}) is given
    assert labels_of(ids) is ids
    assert labels_of({"pixel_values": torch.zeros(1)}) is None


def test_run_passes_a_tuple_s_mask_by_name():
    """GPT-2's second positional argument is past_key_values, so the mask must go by name."""
    def model(input_ids, past_key_values=None, attention_mask=None):
        assert past_key_values is None
        return (input_ids * (1 if attention_mask is None else 10),)

    ids, mask = torch.ones(1, 2), torch.ones(1, 2)
    assert logits_of(run(model, (ids, mask))).sum() == 20
    assert logits_of(run(model, (ids, mask, torch.zeros(1, 2)))).sum() == 20  # labels unused
    assert logits_of(run(model, (ids, torch.tensor([3])))).sum() == 2   # (x, y): not a mask
    assert logits_of(run(model, {"input_ids": ids})).sum() == 2
    assert logits_of(run(model, ids)).sum() == 2
    assert to_device((ids, "meta"), "cpu")[1] == "meta"


def _toy_gpt2():
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.GPT2Config(vocab_size=30, n_positions=16, n_embd=16, n_layer=2,
                                  n_head=2, n_inner=32)
    return transformers.GPT2LMHeadModel(cfg).eval()


def test_profile_reads_a_one_shot_iterator_like_a_list():
    """profile() used to re-read the loader per branch: a generator ranked on nothing."""
    from substill import profile

    model = _toy_gpt2()
    torch.manual_seed(1)
    batches = [{"input_ids": torch.randint(5, 25, (2, 8))} for _ in range(3)]
    kw = {"mode": "residual", "rank_tol": 0.05, "token_weighting": "entropy",
          "n_calib_batches": 3, "behavioral_calib_batches": 2, "max_rank": 8}
    from_list = profile(model, batches, **kw)
    from_iter = profile(model, iter(batches), **kw)
    assert [b.behavioral_rank for b in from_iter.branches] == \
        [b.behavioral_rank for b in from_list.branches]
    assert all(b.calibration_meta["pca_backend"] == "exact" for b in from_list.branches)
    with pytest.raises(ValueError, match="no batches"):
        profile(model, iter([]), **kw)


def test_distill_trains_on_tuple_batches():
    """A TensorDataset-style (input_ids, attention_mask) loader gets a real task loss."""
    from substill import distill

    teacher, student = _toy_gpt2(), _toy_gpt2()
    torch.manual_seed(2)
    ids = torch.randint(5, 25, (2, 8))
    loader = [(ids, torch.ones_like(ids))] * 3
    result = distill(teacher, student, loader, total_steps=2, alpha=1.0, beta=0.0, delta=0.0,
                     device="cpu", log_every=0)
    steps = [h for h in result.history if "task_loss" in h]
    assert steps and all(h["task_loss"] > 0 for h in steps)

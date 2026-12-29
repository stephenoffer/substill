import argparse

import torch

from experiments.replay import run


def test_batches_draw_from_the_right_sources(monkeypatch):
    args = argparse.Namespace(steps=6, batch=4, seed=0, rescore=3)
    c4 = torch.arange(24 * 2).view(24, 2)  # rows 0..23 hold values < 48
    gen = 1000 + torch.arange(24 * 2).view(24, 2)
    buffer = 5000 + torch.arange(5 * 2).view(5, 2)
    for arm, want in (("c4", (0, 0)), ("replay", (4, 0))):
        got = list(run.batches(arm, args, c4, gen, buffer, None, None))
        assert len(got) == 6 and all(b.shape == (4, 2) for b in got)
        assert all(int((b >= 1000).sum(0)[0]) == want[0] for b in got)
    seen = set()
    for b in run.batches("c4", args, c4, gen, buffer, None, None):
        seen |= {int(v) for v in b[:, 0]}
    assert len(seen) == 24  # every row once
    mixed = list(run.batches("mix", args, c4, gen, buffer, None, None))
    assert all(int((b[:, 0] >= 1000).sum()) == 2 for b in mixed)
    calls = []
    kl = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0])  # only buffer row 3 can be drawn

    def fake_kl(t, s, rows, batch):
        calls.append(1)
        return kl

    monkeypatch.setattr(run, "row_kl", fake_kl)
    prio = list(run.batches("prio", args, c4, gen, buffer, None, None))
    assert len(calls) == 2  # rescored at steps 0 and 3
    assert all((b[2:, 0] == 5006).all() and (b[:2, 0] < 1000).all() for b in prio)

import torch
from torch import nn

from experiments.consolidate.run import consolidating


def _setup():
    torch.manual_seed(0)
    teacher, student = nn.Linear(4, 3, bias=False), nn.Linear(4, 3, bias=False)
    mask = torch.rand(3, 4) > 0.3
    with torch.no_grad():
        student.weight.mul_(mask)
    return teacher, student, mask


class _Pruner:
    def __init__(self, mask):
        self.masks = [mask]

    def __call__(self, step, opt):
        pass


def test_ewc_pulls_survivors_toward_the_teacher_by_lam_f_and_keeps_cuts():
    teacher, student, mask = _setup()
    f = torch.full((3, 4), 2.0)
    f[0, 0] = 1000.0  # lam F above 1: snaps to the teacher
    before = student.weight.detach().clone()
    step = consolidating([student], [teacher], [f], _Pruner(mask), "ewc-0.1")
    step(0, None)
    want = (before - 0.2 * (before - teacher.weight)) * mask
    want[0, 0] = teacher.weight[0, 0] if mask[0, 0] else 0.0
    assert torch.allclose(student.weight, want)


def test_meta_shrinks_each_step_by_one_over_one_plus_alpha_f():
    teacher, student, mask = _setup()
    f = torch.rand(3, 4) * 3
    step = consolidating([student], [teacher], [f], _Pruner(mask), "meta-10")
    start = student.weight.detach().clone()
    with torch.no_grad():
        student.weight.add_(1.0)  # what an optimizer step would do
    step(0, None)
    assert torch.allclose(student.weight, (start + 1 / (1 + 10 * f)) * mask)

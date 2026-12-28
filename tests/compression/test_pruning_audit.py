"""Defects an audit of the pruning recipe found, each pinned by a test that failed before."""

import copy
import warnings

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrizations import weight_norm

from substill.compression.gradual import GradualPruner
from substill.compression.matrices import find, uncovered
from substill.compression.recipe import prune, prune_while_distilling
from substill.compression.weight_prune import prune_weights
from substill.losses.generative_kd import forward_kl
from substill.util.batches import logits_of, run


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def mlp(inputs=6, depth=2):
    mods = [nn.Linear(inputs, 24), nn.ReLU()]
    for _ in range(depth - 1):
        mods += [nn.Linear(24, 24), nn.ReLU()]
    return nn.Sequential(*mods, nn.Linear(24, 3))


def batches(n=4, inputs=6):
    return [torch.randn(16, inputs) for _ in range(n)]


def square(model, x):
    return model(x).square().mean()


# -- the budget's backward passes -----------------------------------------------------------


def test_the_budget_runs_on_a_frozen_model_and_leaves_it_frozen():
    model = mlp().eval().requires_grad_(False)
    report = prune(model, batches(), 0.5, loss=square)
    assert len({round(t, 4) for t in report.targets}) > 1  # the loss gave each its own share
    assert not any(p.requires_grad for p in model.parameters())


def test_the_budget_leaves_no_hook_on_a_partly_frozen_model():
    model = mlp(depth=3).eval()
    model[2].requires_grad_(False)
    prune(model, batches(), 0.5, loss=square)
    model(torch.randn(4, 6)).sum().backward()
    assert model[0].weight.grad is not None and model[4].weight.grad is not None
    assert not model[2].weight.requires_grad


# -- prune_while_distilling's copy ------------------------------------------------------------


@pytest.mark.parametrize(("dtype", "autocast"), [(torch.bfloat16, True), (torch.float16, False)])
def test_a_half_precision_model_is_trained_as_a_float32_copy(dtype, autocast):
    model = mlp().to(dtype).eval()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    calib = [x.to(dtype) for x in batches()]
    seen = {}

    def forward(m, x):
        out = m(x)
        if m.training:  # the student, in training: before its first step, then the last
            seen.setdefault("start", [p.detach().clone() for p in m.parameters()])
            seen["out"] = out.dtype
        return out

    result = prune_while_distilling(
        model, calib, calib, 0.5, steps=4, lr=1e-5, every=2, start_gap=0.0, forward=forward
    )
    params = list(result.student.parameters())
    assert all(p.dtype == torch.float32 for p in params)
    assert seen["out"] == (torch.bfloat16 if autocast else torch.float32)
    for n, p in model.named_parameters():  # the original: untouched, in its own dtype
        assert p.dtype == dtype and torch.equal(p, before[n]), n
    # AdamW's steps of about lr move a float32 weight; in half precision most round away
    kept = torch.cat([(p != 0).flatten() for p in params])
    moved = torch.cat([(p != s).flatten() for p, s in zip(params, seen["start"], strict=True)])
    assert moved[kept].float().mean() > 0.5


def test_a_frozen_original_is_distilled_and_stays_frozen():
    model = mlp().eval().requires_grad_(False)
    calib = batches()
    result = prune_while_distilling(model, calib, calib, 0.5, steps=4, lr=1e-3, every=2)
    assert all(p.requires_grad for p in result.student.parameters())
    assert not any(p.requires_grad for p in model.parameters())


class NoCopy(nn.Sequential):
    def __deepcopy__(self, memo):
        raise AssertionError("copied before the arguments were checked")


@pytest.mark.parametrize(
    "bad",
    [
        {"steps": 0},
        {"every": 0},
        {"ramp": 0.0},
        {"ramp": 1.5},
        {"ramp": float("nan")},
        {"sparsity": 1.0},
        {"sparsity": -0.1},
    ],
)
def test_a_bad_schedule_is_refused_before_the_copy(bad):
    model = NoCopy(nn.Linear(6, 24), nn.ReLU(), nn.Linear(24, 3))
    args = {"sparsity": 0.5, "steps": 4, "every": 2, "ramp": 0.6, **bad}
    with pytest.raises(ValueError, match=next(iter(bad))):
        prune_while_distilling(model, batches(), batches(), lr=1e-3, **args)


def test_no_autocast_is_entered_without_an_amp_dtype(monkeypatch):
    def refuse(*args, **kwargs):  # as torch.autocast("mps") does before torch 2.5
        raise RuntimeError("User specified an unsupported autocast device_type 'mps'")

    monkeypatch.setattr(torch, "autocast", refuse)
    model, calib = mlp().eval(), batches()
    result = prune_while_distilling(model, calib, calib, 0.5, steps=2, lr=1e-3, every=1)
    assert len(result.losses) == 2 and all(map(torch.isfinite, torch.tensor(result.losses)))


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(20, 8)
        self.layers = nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 8)])
        self.head = nn.Linear(8, 20)

    def forward(self, input_ids, attention_mask=None):
        h = self.emb(input_ids)
        for lin in self.layers:
            h = h + torch.tanh(lin(h))
        return self.head(h)


def first_step_logits(model, data):
    """The student's and the teacher's logits on the first training step, and the result."""
    pairs, teacher = [], []

    def forward(m, b):
        out = run(m, b)
        if m is model:
            teacher.append(logits_of(out).detach().float())
        elif m.training:
            pairs.append((logits_of(out).detach().float(), teacher[-1]))
        return out

    result = prune_while_distilling(
        model, data, data, 0.5, steps=1, lr=1e-3, every=1, forward=forward
    )
    return pairs[0], result


def test_the_default_distillation_loss_leaves_out_padding():
    mask = torch.tensor([[1, 1, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1]])
    data = [{"input_ids": torch.randint(20, (2, 6)), "attention_mask": mask}]
    (s, t), result = first_step_logits(TinyLM().eval(), data)
    want = forward_kl(s, t, mask=mask.bool())
    assert result.losses[0] == pytest.approx(float(want), rel=1e-5)
    assert float(want) != pytest.approx(float(forward_kl(s, t)), rel=1e-3)


def test_a_batch_without_a_mask_is_scored_at_every_position_as_before():
    (s, t), result = first_step_logits(TinyLM().eval(), [torch.randint(20, (2, 6))])
    assert result.losses[0] == float(forward_kl(s, t))


# -- what the recipe prunes and how it names it ---------------------------------------------


class WeightNormed(nn.Module):
    """A positional convolution under weight_norm between linear layers, as in wav2vec2."""

    def __init__(self):
        super().__init__()
        self.a = nn.Linear(8, 16)
        self.pos = weight_norm(nn.Conv1d(16, 16, 3, padding=1))
        self.b = nn.Linear(16, 16)
        self.head = nn.Linear(16, 2)

    def forward(self, x):
        h = self.a(x).transpose(1, 2)
        h = h + self.pos(h)
        return self.head(self.b(h.transpose(1, 2))).mean(1)


def test_a_weight_normed_layer_is_left_alone_and_listed_as_uncovered():
    model = WeightNormed().eval()
    before = model.pos.weight.detach().clone()
    report = prune(model, [torch.randn(2, 5, 8) for _ in range(3)], 0.5)
    assert [m.name for m in report.matrices] == ["a.weight", "b.weight"]
    assert torch.equal(model.pos.weight, before)
    names = {f"pos.parametrizations.weight.original{i}" for i in (0, 1)}
    assert names <= dict(report.uncovered).keys()


def test_the_older_weight_norm_is_left_alone_too():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lin = nn.utils.weight_norm(nn.Linear(4, 4))
    assert find(lin) == []
    assert {n for n, _ in uncovered(lin)} == {"weight_g", "weight_v"}


class ConvThenHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3)
        self.head = nn.Linear(8, 4)

    def forward(self, x):
        return self.head(F.relu(self.conv(x)).mean((2, 3)))


def test_the_head_is_kept_dense_before_the_stem():
    model = ConvThenHead().eval()
    report = prune(model, [torch.randn(2, 3, 8, 8) for _ in range(2)], 0.5)
    assert report.dense == ["head.weight"]
    assert [m.name for m in report.matrices] == ["conv.weight"]
    assert (model.head.weight != 0).all()


class Spare(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp()
        self.spare = nn.Linear(6, 6)  # never called

    def forward(self, x):
        return self.net(x)


def test_layers_given_as_modules_are_named_as_in_the_model():
    model = Spare().eval()
    calib = batches()
    report = prune(model, calib, 0.5, layers=[model.net[0], model.net[2], model.spare])
    assert [m.name for m in report.matrices] == ["net.0.weight", "net.2.weight"]
    assert report.unseen == ["spare.weight"]
    result = prune_while_distilling(
        model, calib, calib, 0.5, steps=2, lr=1e-3, every=1, layers=[model.net[0]]
    )
    assert [m.name for m in result.pruned.matrices] == ["net.0.weight"]


def test_n_without_m_is_refused():
    with pytest.raises(ValueError, match="needs m"):
        prune(mlp().eval(), batches(), 0.5, n=2)
    with pytest.raises(ValueError, match="n:m"):
        prune_weights(torch.randn(4, 8), None, 0.5, n=2, how="magnitude")


# -- one count of the weights a row keeps ---------------------------------------------------


@pytest.mark.parametrize("cols", [9, 10, 11, 100])
@pytest.mark.parametrize("target", [0.29, 0.5, 0.57, 0.7])
def test_a_layer_pruned_to_its_target_is_not_cut_again(cols, target):
    lin = nn.Linear(cols, 6)
    with torch.no_grad():
        lin.weight.copy_(prune_weights(lin.weight, None, target, how="magnitude"))
    zeros = lin.weight == 0
    with GradualPruner([lin], target, steps=1, ramp=1, every=1, start=target) as pruner:
        pruner.step()
    assert torch.equal(lin.weight == 0, zeros)


def test_distilling_from_the_target_cuts_no_further_than_pruning_once():
    model = mlp(inputs=9).eval()  # 9 inputs: 4.5 of them is half
    calib = batches(inputs=9)
    once = prune(copy.deepcopy(model), calib, 0.5)
    result = prune_while_distilling(
        model, calib, calib, 0.5, steps=4, lr=1e-4, start_gap=0.0, every=2
    )
    assert result.pruned.sparsity == pytest.approx(once.sparsity)

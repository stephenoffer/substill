"""Every supported module's weight matrices, checked against autograd.

For any product ``y = W x`` the weight's gradient is ``sum over rows of dL/dy^T x``. So if
:func:`find` describes a matrix correctly and :class:`watch` reports the right inputs and the
right output gradients, summing ``rows_of(dL/dy)^T x`` over every reported product gives back
exactly the gradient autograd puts on the parameter. One test per module type.
"""

import gc

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from substill.compression.matrices import (
    _rnn_forward,
    find,
    register,
    slow_attention,
    uncovered,
    watch,
)


def gradient_from_products(model, run):
    """``{param: sum rows_of(dL/dy)^T x}`` over every product of every matrix, and the loss run."""
    mats = find(model)
    got = {id(m.param): torch.zeros_like(m.weight()) for m in mats}

    def on_call(i, g0, x, y, rows_of):
        mat = mats[i]
        x = x.detach()

        def on_grad(g):
            gy = rows_of(g)
            got[id(mat.param)][g0 : g0 + len(gy)] += torch.einsum("gnr,gnc->grc", gy, x)

        y.register_hook(on_grad)

    with watch(mats, on_call):
        run().backward()
    return mats, got


def check(model, run):
    model = model.double()
    mats, got = gradient_from_products(model, run)
    assert mats, "no matrix found"
    for m in mats:
        torch.testing.assert_close(got[id(m.param)], m.view(m.param.grad), rtol=1e-9, atol=1e-9)
    return mats


def loss_of(out):
    out = out[0] if isinstance(out, tuple) else out
    g = torch.Generator().manual_seed(1)
    return (out * torch.randn(out.shape, generator=g, dtype=out.dtype)).sum()


torch.manual_seed(0)


@pytest.mark.parametrize(
    "conv, shape",
    [
        (lambda: nn.Linear(6, 5), (2, 3, 6)),
        (lambda: nn.Conv1d(4, 6, 3, stride=2, padding=1, dilation=2, groups=2), (2, 4, 11)),
        (lambda: nn.Conv2d(3, 4, 3, padding="same", padding_mode="reflect"), (2, 3, 7, 6)),
        (lambda: nn.Conv2d(4, 4, 3, padding=1, groups=4), (2, 4, 5, 5)),  # depthwise
        (lambda: nn.Conv2d(3, 4, (3, 2), stride=(2, 1), padding=(1, 0)), (3, 7, 6)),  # unbatched
        (lambda: nn.Conv3d(2, 3, 2, stride=(1, 2, 1), padding=1), (1, 2, 4, 5, 3)),
        (
            lambda: nn.ConvTranspose1d(4, 6, 3, stride=2, padding=1, output_padding=1, groups=2),
            (2, 4, 5),
        ),
        (lambda: nn.ConvTranspose2d(3, 2, 3, stride=2, dilation=2, padding=2), (2, 3, 4, 3)),
        (lambda: nn.ConvTranspose3d(2, 2, 2, stride=2), (1, 2, 2, 3, 2)),
    ],
)
def test_linear_and_convolution_products(conv, shape):
    m = conv().double()
    x = torch.randn(shape, dtype=torch.float64)
    (mat,) = check(m, lambda: loss_of(m(x)))
    assert mat.groups == getattr(m, "groups", 1)


def test_gpt2_conv1d_is_stored_transposed():
    Conv1D = pytest.importorskip("transformers.pytorch_utils").Conv1D
    m = Conv1D(5, 6)  # nf=5 outputs, nx=6 inputs: weight (6, 5)
    x = torch.randn(2, 3, 6, dtype=torch.float64)
    (mat,) = check(m, lambda: loss_of(m(x)))
    assert (mat.rows, mat.cols) == (5, 6)


@pytest.mark.parametrize("batch_first", [True, False])
@pytest.mark.parametrize("inputs", ["self", "cross", "separate"])
def test_attention_projections(batch_first, inputs):
    e = 8
    kdim = 6 if inputs == "separate" else None
    m = nn.MultiheadAttention(e, 2, batch_first=batch_first, kdim=kdim, vdim=kdim).double()
    q = torch.randn(2, 5, e, dtype=torch.float64)
    kv = torch.randn(2, 4, kdim or e, dtype=torch.float64)
    if not batch_first:
        q, kv = q.transpose(0, 1), kv.transpose(0, 1)
    k = q if inputs == "self" else kv
    mask = torch.tensor([[False] * 4 + [True] * (k.shape[1 if batch_first else 0] - 4)] * 2)
    mats = check(m, lambda: loss_of(m(q, k, k, key_padding_mask=mask)))
    assert [x.name for x in mats][-1] == "out_proj.weight"
    assert len(mats) == (4 if inputs == "separate" else 2)


def test_attention_inside_a_transformer_layer_is_seen_on_the_fast_path_too():
    layer = nn.TransformerEncoderLayer(8, 2, 16, batch_first=True, dropout=0.1).eval()
    x = torch.randn(2, 5, 8)
    calls = set()
    mats = find(layer)
    with torch.no_grad(), slow_attention(layer), watch(mats, lambda i, *_: calls.add(i)):
        y = layer(x)
    assert calls == set(range(len(mats)))  # attention, linear1, linear2 all reported
    torch.testing.assert_close(y, layer(x))  # and the result is unchanged
    assert layer.self_attn.dropout == 0.1 and not layer.training and not layer.self_attn.training


RECURRENT = [
    lambda: nn.RNN(3, 4, num_layers=2, nonlinearity="relu"),
    lambda: nn.GRU(3, 4, bidirectional=True, batch_first=True),
    lambda: nn.LSTM(3, 5, num_layers=2, bidirectional=True, proj_size=2, dropout=0.0),
    lambda: nn.LSTM(3, 4, bias=False, batch_first=True),
]


@pytest.mark.parametrize("make", RECURRENT)
def test_recurrent_forward_matches_pytorch(make):
    m = make().double()
    x = torch.randn(2, 6, 3, dtype=torch.float64)
    want = m(x)
    got = _rnn_forward(m, x)
    torch.testing.assert_close(got[0], want[0])
    for a, b in zip(
        got[1] if isinstance(got[1], tuple) else [got[1]],
        want[1] if isinstance(want[1], tuple) else [want[1]],
        strict=True,
    ):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("make", RECURRENT)
def test_recurrent_products(make):
    m = make().double()
    x = torch.randn(2, 6, 3, dtype=torch.float64)
    mats = check(m, lambda: loss_of(m(x)))
    assert len(mats) == len([n for n in m._flat_weights_names if n.startswith("weight")])
    assert "forward" not in m.__dict__  # the stepwise forward is gone once the watch closes


def test_packed_and_unbatched_sequences():
    m = nn.LSTM(3, 4, num_layers=2, bidirectional=True).double()
    x = torch.randn(5, 3, 3, dtype=torch.float64)
    packed = pack_padded_sequence(x, torch.tensor([5, 2, 4]), enforce_sorted=False)
    want, got = m(packed), _rnn_forward(m, packed)
    torch.testing.assert_close(got[0].data, want[0].data)
    torch.testing.assert_close(got[1][0], want[1][0])
    torch.testing.assert_close(got[1][1], want[1][1])
    check(m, lambda: loss_of(m(packed).__getitem__(0).data))

    g = nn.GRU(3, 4).double()
    u = torch.randn(6, 3, dtype=torch.float64)
    torch.testing.assert_close(_rnn_forward(g, u)[0], g(u)[0])


@pytest.mark.parametrize("cell", [nn.RNNCell(3, 4), nn.LSTMCell(3, 4), nn.GRUCell(3, 4)])
def test_cells(cell):
    x = torch.randn(2, 3, dtype=torch.float64)
    m = cell.double()
    want = m(x)
    mats = check(m, lambda: loss_of(m(x)))
    assert len(mats) == 2
    torch.testing.assert_close(m(x), want)


def test_registered_module_and_coverage():
    class Mine(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(4, 3))
            self.table = nn.Parameter(torch.randn(3, 3))  # used some other way

        def forward(self, x):
            return nn.functional.linear(x, self.w) + (x @ self.table).sum()

    model = nn.Sequential(nn.Embedding(10, 3), Mine())
    assert [n for n, _ in uncovered(model)] == ["1.w", "1.table"]  # largest first; no embedding
    register(Mine, ("w",))
    try:
        ids = torch.tensor([[1, 2, 3]])
        mats = check(model, lambda: loss_of(model(ids)))
        assert [m.name for m in mats] == ["1.w"]
        assert [n for n, _ in uncovered(model)] == ["1.table"]
    finally:
        from substill.compression import matrices

        matrices._REGISTRY.clear()


def test_tied_weights_are_listed_once_and_watches_restore_linear():
    gc.collect()  # watches earlier tests never removed let go when collected
    a = nn.Linear(4, 4)
    b = nn.Linear(4, 4)
    b.weight = a.weight
    assert len(find(nn.Sequential(a, b))) == 1
    before = F.linear
    attn = nn.MultiheadAttention(4, 1)
    with watch(find(attn), lambda *a: None):
        assert F.linear is not before
    assert F.linear is before


def test_a_linear_weight_passed_to_f_linear_without_its_module_is_seen():
    class Attn(nn.Module):  # as torchvision's Swin calls its qkv and proj
        def __init__(self):
            super().__init__()
            self.qkv, self.proj = nn.Linear(8, 24), nn.Linear(8, 8)

        def forward(self, x):
            q, k, v = F.linear(x, self.qkv.weight, self.qkv.bias).chunk(3, -1)
            return F.linear(q * k + v, self.proj.weight, self.proj.bias)

    model = Attn()
    calls = []
    with watch(find(model), lambda i, g0, x, *_: calls.append((i, x.shape))):
        model(torch.randn(5, 8))
    assert calls == [(0, (1, 5, 8)), (1, (1, 5, 8))]


def test_a_watch_nobody_removed_lets_go_when_collected():
    gc.collect()
    before = F.linear
    lin = nn.Linear(4, 4)
    calls = []
    w = watch(find(lin), lambda *a: calls.append(1))
    lin(torch.randn(2, 4))
    assert calls == [1] and F.linear is not before
    del w
    gc.collect()
    lin(torch.randn(2, 4))
    assert calls == [1] and F.linear is before

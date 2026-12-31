"""Every weight matrix in a network, seen as ``y = W x``: its rows, its columns and its inputs.

Scoring a weight by the signal it carries, refitting the rest after a cut, and pruning during
training need three things from each weight matrix: the matrix as outputs by inputs, the input
vectors it multiplies, and the gradient on its outputs. In a linear layer all three are plain.
Elsewhere they are hidden: a convolution multiplies patches of its input, a transposed
convolution spreads each input vector over a patch of its output, and attention projections and
recurrent gates run inside fused kernels. :func:`find` returns a :class:`Matrix` for each one and
:class:`watch` reports what each multiplies, so the pruning in :mod:`.gradual`,
:mod:`.allocation` and :mod:`.recipe` works the same way on any network built from these layers:

* ``nn.Linear`` (and subclasses) and Hugging Face's ``Conv1D`` (GPT-2, stored transposed): one
  block, ``(out, in)``, multiplying the input, including where a model passes the weight to
  ``torch.nn.functional.linear`` itself (torchvision's Swin attention).
* ``nn.Conv1d``, ``Conv2d`` and ``Conv3d``, grouped and depthwise included: one block per group,
  ``(out/groups, in/groups * kernel)``, multiplying each patch of the group's input channels.
* ``nn.ConvTranspose1d``, ``2d`` and ``3d``: one block per group,
  ``(out/groups * kernel, in/groups)``, multiplying each input position's channels.
* ``nn.MultiheadAttention``: the query, key and value projections (three blocks of one matrix
  when packed) multiplying the query, key and value inputs, and the output projection
  multiplying the attention output.
* ``nn.RNN``, ``nn.LSTM`` and ``nn.GRU`` and their ``Cell`` versions: each layer's and
  direction's input weights, multiplying each step's input, its hidden weights, multiplying the
  previous hidden state, and an LSTM's projection.
* A three-dimensional parameter ``(blocks, out, in)`` of a module of any other type, such as
  the fused experts of a mixture-of-experts layer: one block per leading index, multiplying
  whatever ``torch.nn.functional.linear`` is given with that block (as Hugging Face's eager
  experts do, ``F.linear(x, experts.gate_up_proj[e])``). A stack used any other way is never
  reported, and so is left alone. A stack with one input column, such as ConvNeXt's
  ``(channels, 1, 1)`` layer scale, is not a matrix: it is listed by :func:`uncovered`.

Embeddings are lookups, not products, and are left out (removing unused vocabulary removes
their rows). So is a weight recomputed from other tensors on every forward pass
(``weight_norm``, ``spectral_norm``, any parametrization, such as wav2vec2's positional
convolution): it cannot be pruned in place, and :func:`uncovered` lists the tensors it is
computed from. A module of another type whose weights go through
``torch.nn.functional.linear`` can be added with :func:`register`; :func:`uncovered` lists the
parameters no matrix covers.

How the hidden ones are seen: while a :class:`watch` is open, calls to
``torch.nn.functional.linear`` on a watched attention weight are reported (the module attribute
is swapped for a wrapper while any such watch is open), and a watched recurrent module runs a
step-by-step version of its forward in Python, with the same arithmetic as PyTorch's fused
kernel and much slower, whose products are reported the same way. Calibration with no gradient
should run inside :func:`slow_attention`, which turns off PyTorch's fused attention fast path
(it bypasses the attention module's projections, and a ``TransformerEncoderLayer``'s linear
layers).
"""

from __future__ import annotations

import math
import types
import weakref
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils import parametrize
from torch.nn.utils.rnn import PackedSequence, pad_packed_sequence

# on_call(i, g0, x, y, rows_of): blocks g0, g0 + 1, ... of matrix i multiplied the rows of x,
# (blocks, n, cols); y is the product's output tensor (None if unavailable), and rows_of maps
# its gradient to (blocks, n, rows) in the row order of x.
OnCall = Callable[[int, int, Tensor, "Tensor | None", Callable[[Tensor], Tensor]], None]


@dataclass(eq=False)
class Matrix:
    """One weight matrix ``y = W x`` inside a module, as ``groups`` blocks of ``rows x cols``.

    Each block row is one output and each column one input. :meth:`weight` gives the matrix as
    ``(groups, rows, cols)``; ``view`` maps any tensor shaped like ``param`` (a mask, a
    gradient) to that shape and ``unview`` maps it back.
    """

    name: str
    module: nn.Module
    param: nn.Parameter
    groups: int
    rows: int
    cols: int
    view: Callable[[Tensor], Tensor] = field(repr=False)
    unview: Callable[[Tensor], Tensor] = field(repr=False)
    # "module": a forward hook on ``module`` reads the product through ``extract``;
    # "functional": the product is a torch.nn.functional.linear call on ``param``;
    # "recurrent": ``module`` runs step by step, and its products are functional calls.
    how: str = field(default="module", repr=False)
    extract: Callable | None = field(default=None, repr=False)

    def weight(self) -> Tensor:
        """The matrix, ``(groups, rows, cols)``, detached from autograd."""
        return self.view(self.param.detach())

    @torch.no_grad()
    def assign(self, w: Tensor) -> None:
        """Write ``w``, shaped ``(groups, rows, cols)``, into the parameter in place."""
        self.param.copy_(self.unview(w).to(self.param.dtype))


# -- what each module type holds ------------------------------------------------------------


def _single(name, module, param, how="module", extract=None) -> Matrix:
    out, cols = param.shape
    return Matrix(
        name, module, param, 1, out, cols, lambda t: t[None], lambda v: v[0], how, extract
    )


def _extract_linear(mat, args, kwargs, out):
    x = args[0] if args else next(iter(kwargs.values()))
    mat.lead = tuple(x.shape[:-1])  # the rows' order, for _real_rows
    return x.reshape(-1, mat.cols)[None], out, lambda g: g.reshape(-1, mat.rows)[None]


def _unfold(x: Tensor, kernel, stride, dilation, keep=None) -> Tensor:
    """``(N, C, *S)`` cut into windows: ``(N, *L, C, *kernel)``, ``L`` cut to ``keep`` if given."""
    nd = len(kernel)
    for d in range(nd):
        x = x.unfold(2 + d, dilation[d] * (kernel[d] - 1) + 1, stride[d])
        if dilation[d] > 1:
            x = x[..., :: dilation[d]]
        if keep is not None:
            x = x.narrow(2 + d, 0, keep[d])
    return x.permute(0, *range(2, 2 + nd), 1, *range(2 + nd, 2 + 2 * nd))


def _extract_conv(mat, args, kwargs, out):
    m, nd = mat.module, len(mat.module.kernel_size)
    x = args[0] if args else kwargs["input"]
    x = x[None] if x.dim() == nd + 1 else x
    pad = m._reversed_padding_repeated_twice
    if any(pad):
        x = F.pad(x, pad, mode="constant" if m.padding_mode == "zeros" else m.padding_mode)
    x = _unfold(x, m.kernel_size, m.stride, m.dilation).reshape(-1, mat.groups, mat.cols)

    def rows_of(g):
        g = g[None] if g.dim() == nd + 1 else g
        return g.movedim(1, -1).reshape(-1, mat.groups, mat.rows).transpose(0, 1)

    return x.transpose(0, 1), out, rows_of


def _extract_conv_transpose(mat, args, kwargs, out):
    m, nd = mat.module, len(mat.module.kernel_size)
    x = args[0] if args else kwargs["input"]
    x = x[None] if x.dim() == nd + 1 else x
    size = x.shape[2:]

    def rows_of(g):
        # The gradient on what input position p wrote at offset k is the output gradient there.
        g = g[None] if g.dim() == nd + 1 else g
        g = F.pad(g, [p for p in reversed(m.padding) for _ in (0, 1)])
        g = _unfold(g, m.kernel_size, m.stride, m.dilation, keep=size)
        return g.reshape(-1, mat.groups, mat.rows).transpose(0, 1)

    return x.movedim(1, -1).reshape(-1, mat.groups, mat.cols).transpose(0, 1), out, rows_of


def _conv(name, m) -> Matrix:
    w, g = m.weight, m.groups
    shape = w.shape
    if m.transposed:  # (in, out/g, *kernel)
        rows, cols = shape[1] * math.prod(shape[2:]), shape[0] // g
        return Matrix(
            name,
            m,
            w,
            g,
            rows,
            cols,
            lambda t: t.reshape(g, cols, rows).transpose(1, 2),
            lambda v: v.transpose(1, 2).reshape(shape),
            extract=_extract_conv_transpose,
        )
    rows, cols = shape[0] // g, math.prod(shape[1:])  # (out, in/g, *kernel)
    return Matrix(
        name,
        m,
        w,
        g,
        rows,
        cols,
        lambda t: t.reshape(g, rows, cols),
        lambda v: v.reshape(shape),
        extract=_extract_conv,
    )


def _attention(prefix, m: nn.MultiheadAttention) -> list[Matrix]:
    if m._qkv_same_embed_dim:
        w, e = m.in_proj_weight, m.embed_dim
        out = [
            Matrix(
                f"{prefix}in_proj_weight",
                m,
                w,
                3,
                e,
                e,
                lambda t: t.reshape(3, e, e),
                lambda v: v.reshape(3 * e, e),
                "functional",
            )
        ]
    else:
        out = [
            _single(f"{prefix}{n}", m, getattr(m, n), "functional")
            for n in ("q_proj_weight", "k_proj_weight", "v_proj_weight")
        ]
    return out + [_single(f"{prefix}out_proj.weight", m, m.out_proj.weight, "functional")]


def _recurrent(prefix, m) -> list[Matrix]:
    names = m._flat_weights_names if isinstance(m, nn.RNNBase) else ["weight_ih", "weight_hh"]
    return [
        _single(f"{prefix}{n}", m, getattr(m, n), "recurrent")
        for n in names
        if n.startswith("weight_")
    ]


_REGISTRY: list[tuple[type, tuple[str, ...]]] = []


def register(cls: type[nn.Module], params: Sequence[str] = ("weight",)) -> None:
    """Treat ``params`` of every ``cls`` module as matrices applied with ``F.linear(x, param)``.

    For a custom layer that stores a 2-D ``(out, in)`` weight and calls
    ``torch.nn.functional.linear`` on it (looked up on the module at call time, as
    ``F.linear``). Registered types are checked before the built-in ones.
    """
    _REGISTRY.append((cls, tuple(params)))


def _of(prefix: str, m: nn.Module) -> list[Matrix]:
    # A weight recomputed from other tensors on every access (weight_norm, spectral_norm, any
    # parametrization) cannot be pruned in place: a write would go to a temporary. Neither the
    # module nor the tensors it is computed from (a ParametrizationList's) are matrices.
    if parametrize.is_parametrized(m) or isinstance(m, parametrize.ParametrizationList):
        return []
    for cls, params in _REGISTRY:
        if isinstance(m, cls):
            return [_single(f"{prefix}{p}", m, getattr(m, p), "functional") for p in params]
    weight = getattr(m, "weight", None)
    if isinstance(weight, nn.parameter.UninitializedParameter):
        return []  # a lazy module before its first forward
    if isinstance(weight, Tensor) and not isinstance(weight, nn.Parameter):
        return []  # set by a hook before each forward, as the older weight_norm does
    if isinstance(m, nn.Linear):
        # Seen through F.linear, which nn.Linear's forward calls, so a weight passed to F.linear
        # without the module (torchvision's Swin does this with qkv.weight) is seen too.
        plain = type(m).forward is nn.Linear.forward and weight.is_contiguous()
        how = "functional" if plain else "module"
        return [_single(f"{prefix}weight", m, weight, how, extract=_extract_linear)]
    if type(m).__name__ == "Conv1D" and hasattr(m, "nf") and weight.dim() == 2:  # HF GPT-2
        cols, rows = weight.shape
        return [
            Matrix(
                f"{prefix}weight",
                m,
                weight,
                1,
                rows,
                cols,
                lambda t: t.t()[None],
                lambda v: v[0].t(),
                extract=_extract_linear,
            )
        ]
    if isinstance(m, nn.modules.conv._ConvNd):
        return [_conv(f"{prefix}weight", m)]
    if isinstance(m, nn.MultiheadAttention):
        return _attention(prefix, m)
    if isinstance(m, (nn.RNNBase, nn.RNNCellBase)):
        return _recurrent(prefix, m)
    return [  # stacks of matrices, such as fused experts, seen when F.linear takes a block
        Matrix(f"{prefix}{n}", m, p, *p.shape, lambda t: t, lambda v: v, "functional")
        for n, p in m.named_parameters(recurse=False)
        # one input column is a scale, such as ConvNeXt's (C, 1, 1) layer_scale: a row keeps
        # its one weight, so nothing in it could be pruned
        if p.dim() == 3 and len(p) > 1 and p.shape[-1] > 1
    ]


def find(model: nn.Module) -> list[Matrix]:
    """Every weight matrix of ``model``'s supported modules, in module order, each one once.

    A parameter shared by several modules (tied weights) is listed once, for the first.
    """
    out, seen = [], set()
    owned = {id(m.out_proj) for m in model.modules() if isinstance(m, nn.MultiheadAttention)}
    for name, m in model.named_modules():
        if id(m) in owned:  # read by its attention module, which never calls its forward
            continue
        for mat in _of(f"{name}." if name else "", m):
            if id(mat.param) not in seen:
                seen.add(id(mat.param))
                out.append(mat)
    return out


def _real_rows(mat: Matrix, x: Tensor, mask: Tensor | None) -> Tensor | None:
    """Which rows of ``x``, ``(blocks, n, cols)`` as :class:`watch` reports them, are real tokens.

    A layer a module hook reads (a linear layer, GPT-2's ``Conv1D``, a convolution) reports its
    rows in its input's order. When it reports as many rows as ``mask``, a ``(batch, seq)``
    attention mask, has entries, row ``r`` is taken to be position ``r`` of the flattened mask,
    and the mask says whether it is real. A linear layer whose input was ``(seq, batch, n)``
    (inside a ``batch_first=False`` module) has its rows read against the transposed mask; when
    batch and sequence lengths are equal the two orders can't be told apart, and batch first is
    assumed. ``None``, meaning every row counts,
    for any other layer (an attention module's projections, which run sequence first, a
    recurrent layer, a stack of experts, each seeing the tokens routed to it) and for a layer
    that reports another number of rows (a pooled classifier head, a model that drops its own
    padding).
    """
    if mask is None or mat.extract is None or x.shape[1] != mask.numel():
        return None
    lead = getattr(mat, "lead", None)  # a linear layer's input shape before flattening
    if lead is not None and len(lead) == 2 and lead != tuple(mask.shape):
        if lead != tuple(mask.shape)[::-1]:
            return None  # rows in an order the mask can't name
        mask = mask.T  # a sequence-first input, (seq, batch, n): read the mask transposed
    return mask.reshape(-1).to(x.device) != 0


def as_matrices(layers: Iterable[nn.Module | Matrix]) -> list[Matrix]:
    """Each item's matrices: a :class:`Matrix` as is, a module as :func:`find` gives them."""
    out = []
    for layer in layers:
        out.extend([layer] if isinstance(layer, Matrix) else find(layer))
    return out


def uncovered(model: nn.Module, matrices: Iterable[Matrix] | None = None) -> list[tuple[str, int]]:
    """Parameters with two or more dimensions that no matrix covers, largest first.

    Embedding tables are left out (they are lookups). ``matrices`` defaults to :func:`find`.
    """
    covered = {id(m.param) for m in (find(model) if matrices is None else matrices)}
    lookups = {
        id(p)
        for m in model.modules()
        if isinstance(m, (nn.Embedding, nn.EmbeddingBag))
        for p in m.parameters(recurse=False)
    }
    rest = [
        (name, p.numel())
        for name, p in model.named_parameters()
        if p.dim() >= 2 and id(p) not in covered and id(p) not in lookups
    ]
    return sorted(rest, key=lambda t: -t[1])


# -- watching the products ------------------------------------------------------------------

# id(parameter) -> callbacks(row0, rows, input, out), held weakly: a watch nobody removed
# stops reporting, and lets go of F.linear, once it is garbage collected
_WATCHED: dict[int, weakref.WeakSet] = {}
_LINEAR = F.linear


def _watched_linear(input, weight, bias=None):
    out = _LINEAR(input, weight, bias)
    base = weight if weight._base is None else weight._base  # packed q/k/v, experts: row slices
    fns = _WATCHED.get(id(base), ())
    cols = base.shape[-1]
    if fns and weight.dim() == 2 and weight.stride() == (cols, 1):  # not, say, a transpose
        row0 = (weight.storage_offset() - base.storage_offset()) // cols
        for fn in list(fns):
            fn(row0, weight.shape[0], input, out)
    return out


_STEPWISE: weakref.WeakKeyDictionary[nn.Module, int] = weakref.WeakKeyDictionary()
"""Recurrent module -> how many watches hold it on its stepwise forward."""


class watch:
    """Report every product of the given matrices to ``on_call`` while open.

    ``on_call(i, g0, x, y, rows_of)``: blocks ``g0, g0 + 1, ...`` of matrix ``i`` multiplied the
    rows of ``x``, shaped ``(blocks, n, cols)``; ``y`` is that product's output tensor, whose
    gradient a tensor hook can catch, and ``rows_of`` maps that gradient to
    ``(blocks, n, rows)``, rows in the order of ``x``'s. A matrix used several times in a
    forward pass is reported each time. Use as a context manager, or call :meth:`remove`.

    In eval mode without gradients, PyTorch's fast path computes ``nn.MultiheadAttention`` and
    ``nn.TransformerEncoderLayer`` inside one kernel, and their matrices are not reported:
    run such passes inside :func:`slow_attention`.
    """

    def __init__(self, matrices: Iterable[Matrix], on_call: OnCall):
        self.matrices = list(matrices)
        self._undo: list[Callable[[], None]] = []
        try:
            for i, mat in enumerate(self.matrices):
                self._attach(i, mat, on_call)
        except BaseException:
            self.remove()
            raise

    def _attach(self, i: int, mat: Matrix, on_call: OnCall) -> None:
        if mat.how == "module":

            def hook(_module, args, kwargs, out):
                x, y, rows_of = mat.extract(mat, args, kwargs, out)
                on_call(i, 0, x, y, rows_of)

            self._undo.append(mat.module.register_forward_hook(hook, with_kwargs=True).remove)
            return

        def seen(row0, rows, x, y):
            if row0 % mat.rows or rows % mat.rows:  # part of a block: not this matrix's product
                return
            g0, blocks = row0 // mat.rows, rows // mat.rows
            mat.lead = tuple(x.shape[:-1])  # the rows' order, for _real_rows
            x = x.reshape(-1, mat.cols)[None].expand(blocks, -1, -1)
            on_call(i, g0, x, y, lambda g: g.reshape(-1, blocks, mat.rows).transpose(0, 1))

        key = id(mat.param)  # stable while seen lives: seen holds the parameter
        _WATCHED.setdefault(key, weakref.WeakSet()).add(seen)
        weakref.finalize(seen, _forget, key).atexit = False
        F.linear = _watched_linear
        self._undo.append(lambda: _unwatch(key, seen))  # the watch keeps seen alive
        if mat.how == "recurrent":
            m = mat.module
            if not _STEPWISE.get(m):
                step = _rnn_forward if isinstance(m, nn.RNNBase) else _cell_forward
                m.forward = types.MethodType(step, m)
            _STEPWISE[m] = _STEPWISE.get(m, 0) + 1
            self._undo.append(lambda: _unstep(m))

    def remove(self) -> None:
        """Stop reporting; restores whatever was swapped in."""
        for undo in reversed(self._undo):
            undo()
        self._undo = []

    def __enter__(self) -> watch:
        return self

    def __exit__(self, *exc) -> None:
        self.remove()


def _unwatch(key: int, fn) -> None:
    _WATCHED.get(key, weakref.WeakSet()).discard(fn)
    _forget(key)


def _forget(key: int) -> None:
    """Drop ``key`` once no callback is left for it, and the wrapper once no key is left."""
    if key in _WATCHED and not list(_WATCHED[key]):  # a finalizer can run before the set drops it
        del _WATCHED[key]
    if not _WATCHED:
        F.linear = _LINEAR


def _unstep(m) -> None:
    _STEPWISE[m] -= 1
    if not _STEPWISE[m]:
        del _STEPWISE[m]
        m.__dict__.pop("forward", None)


@contextmanager
def slow_attention(model: nn.Module) -> Iterator[None]:
    """Turn off PyTorch's fused attention fast path inside the block.

    The fast path, taken in eval mode without gradients, computes ``nn.MultiheadAttention``'s
    projections (and a ``TransformerEncoderLayer``'s linear layers) inside one kernel, where no
    hook sees them. Where PyTorch has the switch (``torch.backends.mha``) it is used; otherwise
    those modules are marked as training, with the attention dropout at zero, which changes
    nothing they compute but the path.
    """
    switch = getattr(torch.backends, "mha", None)
    if switch is not None and hasattr(switch, "set_fastpath_enabled"):
        was = switch.get_fastpath_enabled()
        switch.set_fastpath_enabled(False)
        try:
            yield
        finally:
            switch.set_fastpath_enabled(was)
        return
    kinds = (nn.MultiheadAttention, nn.TransformerEncoderLayer, nn.TransformerEncoder)
    saved = [(m, m.training, getattr(m, "dropout", None)) for m in model.modules()]
    saved = [s for s in saved if isinstance(s[0], kinds)]
    for m, _, _ in saved:
        m.training = True
        if isinstance(m, nn.MultiheadAttention):
            m.dropout = 0.0
    try:
        yield
    finally:
        for m, training, dropout in saved:
            m.training = training
            if isinstance(m, nn.MultiheadAttention):
                m.dropout = dropout


# -- recurrent layers, step by step ---------------------------------------------------------


def _step(mode: str, gi: Tensor, h: Tensor, c, w_hh, b_hh, w_hr):
    """One time step from the input projection ``gi``: the new ``(h, c)``."""
    gh = F.linear(h, w_hh, b_hh)
    if mode == "LSTM":
        i, f, g, o = (gi + gh).chunk(4, -1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return (h if w_hr is None else F.linear(h, w_hr)), c
    if mode == "GRU":
        ir, iz, in_ = gi.chunk(3, -1)
        hr, hz, hn = gh.chunk(3, -1)
        r, z = torch.sigmoid(ir + hr), torch.sigmoid(iz + hz)
        return (1 - z) * torch.tanh(in_ + r * hn) + z * h, None
    act = torch.tanh if mode == "RNN_TANH" else torch.relu
    return act(gi + gh), None


def _cell_mode(m) -> str:
    if isinstance(m, nn.LSTMCell):
        return "LSTM"
    if isinstance(m, nn.GRUCell):
        return "GRU"
    return "RNN_RELU" if m.nonlinearity == "relu" else "RNN_TANH"


def _cell_forward(m, input: Tensor, hx=None):
    """An ``RNNCell``, ``LSTMCell`` or ``GRUCell`` forward, through ``F.linear``."""
    mode, batched = _cell_mode(m), input.dim() == 2
    x = input if batched else input[None]
    if hx is None:
        zero = x.new_zeros(len(x), m.hidden_size)
        h, c = zero, zero
    elif mode == "LSTM":
        h, c = (t if batched else t[None] for t in hx)
    else:
        h, c = (hx if batched else hx[None]), None
    gi = F.linear(x, m.weight_ih, m.bias_ih)
    h, c = _step(mode, gi, h, c, m.weight_hh, m.bias_hh, None)
    if not batched:
        h, c = h[0], (None if c is None else c[0])
    return (h, c) if mode == "LSTM" else h


def _rnn_forward(m: nn.RNNBase, input, hx=None):
    """``m``'s forward in Python, with every product a ``F.linear`` call; same results."""
    x, lengths, batched = _sequence(m, input)
    T, B = x.shape[:2]
    lstm, dirs = m.mode == "LSTM", 2 if m.bidirectional else 1
    h0, c0 = _initial_state(m, hx, x, batched)
    t = torch.arange(T, device=x.device)[:, None]
    valid = t < lengths[None, :]  # (T, B)
    flip = torch.where(valid, lengths[None, :] - 1 - t, t)  # each sequence reversed in place
    layer_in, hn, cn = x, [], []
    for layer in range(m.num_layers):
        outs = []
        for d in range(dirs):
            k = layer * dirs + d
            seq = layer_in if d == 0 else layer_in.gather(0, _rows(flip, layer_in))
            out, h, c = _direction(
                m,
                f"_l{layer}" + ("_reverse" if d else ""),
                seq,
                valid,
                h0[k],
                c0[k] if lstm else None,
            )
            outs.append(out if d == 0 else out.gather(0, _rows(flip, out)))
            hn.append(h)
            cn.append(c)
        layer_in = torch.cat(outs, -1) if dirs == 2 else outs[0]
        if m.training and m.dropout and layer < m.num_layers - 1:
            layer_in = F.dropout(layer_in, m.dropout, True)
    h_n, c_n = torch.stack(hn), (torch.stack(cn) if lstm else None)
    if isinstance(input, PackedSequence):
        order = input.sorted_indices
        idx = torch.arange(B, device=x.device) if order is None else order.to(x.device)
        sizes = input.batch_sizes
        data = torch.cat([layer_in[s, idx[: int(sizes[s])]] for s in range(len(sizes))])
        out = PackedSequence(data, sizes, input.sorted_indices, input.unsorted_indices)
    elif not batched:
        out, h_n, c_n = layer_in[:, 0], h_n[:, 0], (None if c_n is None else c_n[:, 0])
    else:
        out = layer_in.transpose(0, 1) if m.batch_first else layer_in
    return (out, (h_n, c_n)) if lstm else (out, h_n)


def _sequence(m: nn.RNNBase, input) -> tuple[Tensor, Tensor, bool]:
    """The input as ``(T, B, features)``, each sequence's length, and whether it was batched."""
    if isinstance(input, PackedSequence):
        x, lengths = pad_packed_sequence(input)  # original batch order
        return x, lengths.to(x.device), True
    batched = input.dim() == 3
    x = (input.transpose(0, 1) if m.batch_first else input) if batched else input[:, None]
    return x, torch.full((x.shape[1],), len(x), device=x.device), batched


def _initial_state(m: nn.RNNBase, hx, x: Tensor, batched: bool):
    """``(h0, c0)``, each ``(layers * directions, B, size)``; ``c0`` is None but for an LSTM."""
    lstm = m.mode == "LSTM"
    if hx is None:
        n = m.num_layers * (2 if m.bidirectional else 1)
        size = m.proj_size if lstm and m.proj_size > 0 else m.hidden_size
        h0 = x.new_zeros(n, x.shape[1], size)
        return h0, (x.new_zeros(n, x.shape[1], m.hidden_size) if lstm else None)
    h0, c0 = hx if lstm else (hx, None)
    if not batched:
        h0, c0 = h0[:, None], (None if c0 is None else c0[:, None])
    return h0, c0


def _direction(m: nn.RNNBase, sfx: str, seq: Tensor, valid: Tensor, h: Tensor, c):
    """One layer in one direction over ``seq``: its outputs, and its last ``h`` and ``c``.

    A sequence that has ended keeps its state and writes zeros, as a packed sequence does.
    """
    w_ih, w_hh = getattr(m, "weight_ih" + sfx), getattr(m, "weight_hh" + sfx)
    b_ih = getattr(m, "bias_ih" + sfx) if m.bias else None
    b_hh = getattr(m, "bias_hh" + sfx) if m.bias else None
    w_hr = getattr(m, "weight_hr" + sfx) if m.mode == "LSTM" and m.proj_size > 0 else None
    proj = F.linear(seq[valid], w_ih, b_ih)  # every live step's input at once
    gi = proj.new_zeros(*valid.shape, proj.shape[-1]).index_put((valid,), proj)
    steps = []
    for s in range(len(seq)):
        live = valid[s].nonzero().squeeze(1)
        if len(live) == len(h):
            h, c = _step(m.mode, gi[s], h, c, w_hh, b_hh, w_hr)
        else:
            hs, cs = _step(
                m.mode, gi[s, live], h[live], None if c is None else c[live], w_hh, b_hh, w_hr
            )
            h = h.index_put((live,), hs.to(h.dtype))
            c = None if c is None else c.index_put((live,), cs.to(c.dtype))
        steps.append(h * valid[s, :, None])
    return torch.stack(steps), h, c


def _rows(index: Tensor, like: Tensor) -> Tensor:
    """A ``(T, B)`` time index expanded over ``like``'s feature dimension, for ``gather``."""
    return index[..., None].expand(-1, -1, like.shape[-1])


__all__ = [
    "Matrix",
    "as_matrices",
    "find",
    "register",
    "slow_attention",
    "uncovered",
    "watch",
]

"""Review fixes to the pruning stack: precision, damping, nested blocks and padding."""

import copy
import re

import pytest
import torch
from torch import nn

from substill.compression import recipe
from substill.compression.allocation import OutputSensitivity
from substill.compression.recipe import _plan, _stages, prune, prune_while_distilling
from substill.compression.weight_prune import prune_refit, prune_weights
from substill.util.batches import run


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def _bf16_autocast():
    return torch.autocast("cpu", dtype=torch.bfloat16)


def assert_same_cut(a, b):
    """The same zeros, and the same weights to within float32 rounding.

    Not bit for bit: on Apple silicon's BLAS the same refit call has come out a rounding apart
    about once in 600 calls, before these fixes as after.
    """
    assert torch.equal(a == 0, b == 0)
    torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)


def assert_same_model(a, b):
    for x, y in zip(a.parameters(), b.parameters(), strict=True):
        assert_same_cut(x.detach(), y.detach())


# -- full precision under autocast ----------------------------------------------------------


def test_prune_refit_runs_at_full_precision_under_autocast():
    x = torch.randn(1024, 256) @ torch.randn(256, 256) / 16 + 3.0
    gram, w = x.T @ x, torch.randn(32, 256)
    plain = prune_refit(w, gram, 0.5)
    with _bf16_autocast():
        assert_same_cut(prune_refit(w, gram, 0.5), plain)


def test_prune_measures_its_grams_at_full_precision_under_autocast(monkeypatch):
    # The first matrix reads the raw input, so its Gram is the input's, whatever autocast does
    # to the rest. The last matrix is the head, left dense.
    seen = []

    def spy(w, gram, *args, **kwargs):
        seen.append(gram)
        return prune_weights(w, gram, *args, **kwargs)

    monkeypatch.setattr(recipe, "prune_weights", spy)
    model = nn.Sequential(nn.Linear(256, 8), nn.ReLU(), nn.Linear(8, 4))
    calib = [torch.randn(512, 256) + 3.0 for _ in range(2)]
    with _bf16_autocast():
        prune(model, calib, 0.5)
    gram = next(g for g in seen if g is not None)[0]
    exact = sum(x.double().T @ x.double() for x in calib)
    assert ((gram - exact).abs().max() / exact.abs().max()).item() < 1e-5


# -- damping from the inputs that fired -----------------------------------------------------


def test_prune_refit_does_not_depend_on_the_grams_scale_when_inputs_never_fired():
    # A Gram given as a mean over many rows of small activations, rather than a sum, must not
    # change the cut. A power of two scales every floating-point step exactly.
    x = torch.randn(4096, 64) @ torch.randn(64, 64) * 0.1
    x[:, :16] = 0  # inputs that never fire
    gram, w = x.T @ x, torch.randn(32, 64)
    for pattern in ({"sparsity": 0.5}, {"n": 2, "m": 4}):
        assert_same_cut(
            prune_weights(w, gram, **pattern), prune_weights(w, gram * 2.0**-24, **pattern)
        )


@pytest.mark.parametrize("pattern", [{"sparsity": 0.75}, {"n": 2, "m": 4}])
def test_the_row_guard_judges_on_the_damping_the_refit_used(pattern):
    # Centred inputs (a LayerNorm with zero bias) give a singular Gram, where a refitted row can
    # lose to the plain cut; half the inputs never fire. Each row must end as whichever of the
    # two does better on the damped objective the refit minimizes, with the damping taken over
    # the inputs that fired.
    g = torch.Generator().manual_seed(6)
    x = torch.randn(80, 16, generator=g) @ torch.randn(16, 16, generator=g)
    x = x - x.mean(1, keepdim=True)
    x[:, :8] = 0
    w = torch.randn(48, 16, generator=g)
    gram = x.T @ x
    refit = prune_weights(w, gram, how="refit", **pattern)
    plain = prune_weights(w, gram, how="energy", **pattern)
    diag = gram.diagonal()
    damped = (gram + 0.01 * diag[diag > 0].mean() * torch.eye(16)).double()

    def cost(new):
        d = (new - w).double()
        return ((d @ damped) * d).sum(1)

    assert (cost(refit) <= cost(plain) * (1 + 1e-6)).all()


# -- blocks inside blocks -------------------------------------------------------------------


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.up, self.down = nn.Linear(16, 32), nn.Linear(32, 16)

    def forward(self, h):
        return h + self.down(torch.relu(self.up(h)))


class Stack(nn.Module):
    """Four blocks, in one ModuleList or in two stages of two (as Swin holds its blocks)."""

    def __init__(self, blocks, nested):
        super().__init__()
        self.stem, self.head = nn.Linear(8, 16), nn.Linear(16, 4)
        groups = [blocks[:2], blocks[2:]] if nested else [blocks]
        self.stages = nn.ModuleList([nn.ModuleList(g) for g in groups])

    def forward(self, x):
        h = self.stem(x)
        for stage in self.stages:
            for block in stage:
                h = block(h)
        return self.head(h)


def test_a_block_inside_a_block_is_measured_after_the_blocks_before_it_are_pruned():
    blocks = [Block() for _ in range(4)]
    flat, nested = Stack(copy.deepcopy(blocks), False), Stack(copy.deepcopy(blocks), True)
    nested.stem, nested.head = copy.deepcopy(flat.stem), copy.deepcopy(flat.head)
    calib = [torch.randn(32, 8) for _ in range(3)]
    prune(flat, calib, 0.5)
    prune(nested, calib, 0.5)
    assert_same_model(flat, nested)


def test_each_swin_block_is_its_own_stage():
    transformers = pytest.importorskip("transformers")
    config = transformers.SwinConfig(
        image_size=32, patch_size=4, embed_dim=16, depths=[2, 6], num_heads=[2, 4], window_size=2
    )
    model = transformers.SwinForImageClassification(config).eval()
    with torch.no_grad():
        mats = _plan(model, [torch.randn(1, 3, 32, 32)], run, torch.device("cpu"), None)[0]
    owner = re.compile(r"layers\.\d+\.(blocks\.\d+|downsample)\.")
    assert all(owner.search(m.name) for m in mats)
    for stage in _stages(model, mats):
        owners = {owner.search(mats[i].name)[0] for i in stage}
        assert len(owners) == 1, owners


# -- padding --------------------------------------------------------------------------------


class Tagger(nn.Module):
    """Token by token, plus the mean of the real tokens: padding cannot change a real position.

    ``pool`` sees one row per sequence, which does not line up with the mask.
    """

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(50, 32)
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32)) for _ in range(2)
        )
        self.pool, self.head = nn.Linear(32, 32), nn.Linear(32, 50)

    def forward(self, input_ids, attention_mask=None):
        h = self.emb(input_ids)
        for layer in self.layers:
            h = h + layer(h)
        real = torch.ones_like(input_ids) if attention_mask is None else attention_mask
        real = real[..., None].float()
        mean = (h * real).sum(1) / real.sum(1)
        return self.head(h + self.pool(mean)[:, None])


def padded(pad_ids, n=3):
    """Batches of 4 sequences padded to 16 positions, on the left or the right, the padding
    filled from ``pad_ids``. The real tokens and the mask depend only on the global seed."""
    g = torch.Generator().manual_seed(1)
    out = []
    for _ in range(n):
        ids = torch.randint(1, 50, (4, 16), generator=g)
        mask = torch.ones(4, 16, dtype=torch.long)
        mask[0, 10:] = mask[1, :5] = mask[2, 13:] = 0
        ids = torch.where(mask.bool(), ids, pad_ids)
        out.append({"input_ids": ids, "attention_mask": mask})
    return out


def tagger_loss(model, batch):
    """A loss over the real positions only."""
    real = batch["attention_mask"].bool()
    return model(**batch)[real].logsumexp(-1).mean()


@pytest.mark.parametrize("loss", [None, tagger_loss], ids=["refit", "budget"])
def test_prune_leaves_padding_out_of_the_refit_and_the_budget(loss):
    # Pad token 0's embedding is large, like a row training rarely updates.
    model = Tagger()
    with torch.no_grad():
        model.emb.weight[0] *= 50
    zeros, other = padded(torch.zeros((), dtype=torch.long)), padded(torch.randint(1, 50, (16,)))
    a, b = copy.deepcopy(model), copy.deepcopy(model)
    report_a = prune(a, zeros, 0.5, loss=loss)
    report_b = prune(b, other, 0.5, loss=loss)
    assert report_a.targets == pytest.approx(report_b.targets, abs=1e-3)
    assert_same_model(a, b)


def test_prune_while_distilling_leaves_padding_out_of_the_cuts_during_training():
    # The same calibration for both, and training batches that differ only in their padding.
    # At lr 0 the weights move only by the cuts, which follow the activity seen in training.
    model = Tagger()
    with torch.no_grad():
        model.emb.weight[0] *= 50
    calib = padded(torch.zeros((), dtype=torch.long))
    train_a = padded(torch.zeros((), dtype=torch.long))
    train_b = padded(torch.randint(1, 50, (16,)))
    kw = {"steps": 6, "lr": 0.0, "every": 2, "ramp": 1.0, "start_gap": 0.3}
    a = prune_while_distilling(model, calib, train_a, 0.6, **kw)
    b = prune_while_distilling(model, calib, train_b, 0.6, **kw)
    assert len(a.cuts) == 3 and a.cuts == b.cuts
    assert_same_model(a.student, b.student)


def test_gpt2_prunes_the_same_whatever_its_left_padding_holds():
    transformers = pytest.importorskip("transformers")
    config = transformers.GPT2Config(
        vocab_size=64, n_embd=16, n_layer=2, n_head=2, n_positions=32, resid_pdrop=0.0,
        embd_pdrop=0.0, attn_pdrop=0.0,
    )  # fmt: skip
    model = transformers.GPT2LMHeadModel(config).eval()

    def batches(pad):
        g = torch.Generator().manual_seed(1)
        out = []
        for _ in range(3):
            ids = torch.randint(64, (4, 12), generator=g)
            mask = torch.ones(4, 12, dtype=torch.long)
            mask[0, :4] = mask[2, :7] = 0
            ids, pos = torch.where(mask.bool(), ids, pad), (mask.cumsum(1) - 1).clamp(min=0)
            out.append({"input_ids": ids, "attention_mask": mask, "position_ids": pos})
        return out

    def loss(m, b):
        return m(**b).logits[b["attention_mask"].bool()].logsumexp(-1).mean()

    zeros, other = batches(torch.tensor(0)), batches(torch.randint(64, (12,)))
    a, b = copy.deepcopy(model), copy.deepcopy(model)
    targets = prune(a, zeros, 0.5, loss=loss).targets
    assert targets == pytest.approx(prune(b, other, 0.5, loss=loss).targets, abs=1e-3)
    assert_same_model(a, b)
    kw = {"steps": 4, "lr": 0.0, "every": 2, "ramp": 1.0}
    a = prune_while_distilling(model, zeros, zeros, 0.6, **kw).student
    b = prune_while_distilling(model, zeros, other, 0.6, **kw).student
    assert_same_model(a, b)


def test_a_mask_without_padding_changes_nothing():
    model = Tagger()
    ids = [torch.randint(50, (4, 16)) for _ in range(3)]
    dicts = [{"input_ids": i, "attention_mask": torch.ones_like(i)} for i in ids]
    a, b = copy.deepcopy(model), copy.deepcopy(model)
    prune(a, [{"input_ids": i} for i in ids], 0.5, loss=lambda m, x: m(**x).logsumexp(-1).mean())
    prune(b, dicts, 0.5, loss=lambda m, x: m(**x).logsumexp(-1).mean())
    assert_same_model(a, b)


def test_output_sensitivity_counts_every_row_where_the_mask_does_not_line_up():
    # A pooled linear layer sees one row per sequence and a convolution sees patches: neither
    # lines up with the (batch, seq) mask, so every row counts instead of the mask raising.
    lin, conv = nn.Linear(3, 2), nn.Conv1d(3, 2, 2)
    x = torch.randn(2, 4, 3, requires_grad=True)
    with OutputSensitivity([lin, conv]) as rec:
        rec.mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]])
        (lin(x.mean(1)).sum() + conv(x.transpose(1, 2)).sum()).backward()
    assert rec.rows[0].item() == 2 and rec.count[0].item() == 2
    assert rec.rows[1].item() == 2 * 3 and rec.count[1].item() == 2 * 3


def test_padding_follows_a_sequence_first_linear_input():
    """A linear inside a batch_first=False module sees (seq, batch, n): its rows run seq first,
    so the (batch, seq) mask must be read transposed, not in batch-first order."""
    from substill.compression.matrices import _extract_linear, _real_rows, find

    lin = torch.nn.Linear(4, 3)
    (mat,) = find(lin)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])  # (batch 2, seq 5)
    x = torch.randn(5, 2, 4)  # sequence first
    flat, _, _ = _extract_linear(mat, (x,), {}, lin(x))
    keep = _real_rows(mat, flat, mask)
    assert torch.equal(keep, mask.T.reshape(-1).bool())
    xb = torch.randn(2, 5, 4)  # batch first: the mask's own order
    flat, _, _ = _extract_linear(mat, (xb,), {}, lin(xb))
    assert torch.equal(_real_rows(mat, flat, mask), mask.reshape(-1).bool())


def test_padding_follows_a_sequence_first_layer_under_watch():
    """The same through watch: a plain nn.Linear is watched through F.linear, not a module hook,
    and must record its input's order too."""
    from substill.compression.matrices import _real_rows, find, watch

    torch.manual_seed(0)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
    layer = torch.nn.TransformerEncoderLayer(8, 2, dim_feedforward=16, dropout=0.0)
    mats = [m for m in find(layer) if m.name.startswith("linear1")]
    kept = []

    def on_call(i, g0, x, y, rows_of):
        kept.append(_real_rows(mats[i], x, mask))

    layer.train()  # the fused inference path skips the Python linears
    with watch(mats, on_call), torch.no_grad():
        layer(torch.randn(5, 2, 8), src_key_padding_mask=(mask == 0))
    assert kept and torch.equal(kept[0], mask.T.reshape(-1).bool())

"""The one-call recipe on tiny models of many kinds: it prunes what it should, refits, distills."""

import copy
import weakref

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import substill
from substill.compression.allocation import OutputSensitivity
from substill.compression.matrices import find, slow_attention, watch
from substill.compression.recipe import prune, prune_while_distilling
from substill.compression.weight_prune import kept_per_row, prune_weights
from substill.util.batches import logits_of, run


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


class CNN(nn.Module):
    """A stem, a residual block with batch norm, grouped and depthwise convolutions, an
    upsampling transposed convolution, and a head."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 3, padding=1)
        self.blocks = nn.Sequential(*[self._block() for _ in range(2)])
        self.up = nn.ConvTranspose2d(16, 8, 2, stride=2)
        self.head = nn.Linear(8, 5)

    @staticmethod
    def _block():
        return nn.Sequential(
            nn.Conv2d(16, 32, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1, groups=32),
            nn.Conv2d(32, 16, 3, padding=1, groups=4),
        )

    def forward(self, x):
        h = F.relu(self.stem(x))
        for b in self.blocks:
            h = h + b(h)
        return self.head(F.relu(self.up(h)).mean((2, 3)))


class LSTMClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(50, 12)
        self.rnn = nn.LSTM(12, 16, num_layers=2, bidirectional=True, batch_first=True)
        self.head = nn.Linear(32, 4)

    def forward(self, ids):
        return self.head(self.rnn(self.emb(ids))[0][:, -1])


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(50, 16)
        layer = nn.TransformerEncoderLayer(16, 2, 32, dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Linear(16, 4)

    def forward(self, ids):
        return self.head(self.enc(self.emb(ids)).mean(1))


def images(n=4, size=8):
    """Smooth images: neighbouring pixels agree, as in real ones."""
    return [F.interpolate(torch.randn(2, 3, 4, 4), size=size, mode="bilinear") for _ in range(n)]


def tokens(n=4, vocab=50, length=10):
    return [torch.randint(vocab, (2, length)) for _ in range(n)]


def correlated(model):
    """Give ``model.emb`` low-rank rows: trained embeddings' features are correlated, random
    ones are not, and a refit only has something to use in the first case."""
    rows, dim = model.emb.weight.shape
    with torch.no_grad():
        model.emb.weight.copy_(
            torch.randn(rows, 3) @ torch.randn(3, dim) + 0.05 * torch.randn(rows, dim)
        )
    return model


def vit():
    tv = pytest.importorskip("torchvision.models")
    model = tv.VisionTransformer(16, 8, num_layers=2, num_heads=2, hidden_dim=16, mlp_dim=32)
    nn.init.normal_(model.heads.head.weight)  # torchvision starts the head at zero
    return model


def hf(kind):
    transformers = pytest.importorskip("transformers")
    small = {"vocab_size": 64, "hidden_size": 16, "num_hidden_layers": 2}
    if kind == "gpt2":
        return transformers.GPT2LMHeadModel(
            transformers.GPT2Config(vocab_size=64, n_embd=16, n_layer=2, n_head=2, n_positions=32)
        )
    if kind == "llama":
        return transformers.LlamaForCausalLM(
            transformers.LlamaConfig(
                **small, intermediate_size=32, num_attention_heads=2, num_key_value_heads=1
            )
        )
    if kind == "mamba":
        return transformers.MambaForCausalLM(
            transformers.MambaConfig(**small, state_size=4, expand=2, conv_kernel=3)
        )
    raise ValueError(kind)


def whisper():
    transformers = pytest.importorskip("transformers")
    config = transformers.WhisperConfig(
        vocab_size=64,
        num_mel_bins=8,
        d_model=16,
        encoder_layers=2,
        decoder_layers=2,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        max_source_positions=8,
        max_target_positions=16,
        pad_token_id=0,
        decoder_start_token_id=1,
    )
    model = transformers.WhisperForConditionalGeneration(config)
    batches = [
        {"input_features": torch.randn(2, 8, 16), "decoder_input_ids": torch.randint(64, (2, 5))}
        for _ in range(3)
    ]
    return model, batches


CASES = {
    "mlp": lambda: (
        nn.Sequential(nn.Linear(6, 24), nn.ReLU(), nn.Linear(24, 24), nn.ReLU(), nn.Linear(24, 3)),
        [torch.randn(16, 6) for _ in range(4)],
    ),
    "cnn": lambda: (CNN(), images()),
    "lstm": lambda: (correlated(LSTMClassifier()), tokens()),
    "transformer": lambda: (correlated(Encoder()), tokens()),
    "vit": lambda: (vit(), images(size=16)),
    "gpt2": lambda: (hf("gpt2"), tokens(vocab=64)),
    "llama": lambda: (hf("llama"), tokens(vocab=64)),
    "mamba": lambda: (hf("mamba"), tokens(vocab=64)),
    "whisper": whisper,
}


def outputs(model, batches):
    with torch.no_grad():
        return [logits_of(run(model.eval(), b)) for b in batches]


@pytest.mark.parametrize("kind", list(CASES))
@torch.no_grad()
def test_prunes_every_reachable_matrix_to_the_target_and_keeps_the_head(kind):
    model, calib = CASES[kind]()
    report = prune(model.eval(), calib, 0.5)
    assert report.matrices and report.dense
    assert report.overall == pytest.approx(0.5, abs=0.02)
    for mat, s in zip(report.matrices, report.sparsity, strict=True):
        assert s == pytest.approx(1 - kept_per_row(0.5, mat.cols) / mat.cols), mat.name  # per row
    names = {m.name for m in report.matrices}
    assert not names & set(report.dense)
    assert all(torch.isfinite(o).all() for o in outputs(model, calib))


def magnitude_like(model, pruned, report):
    """A copy of ``model`` with the same matrices as ``pruned`` cut by magnitude, no refit."""
    copied = copy.deepcopy(model)
    names = {id(p): n for n, p in pruned.named_parameters()}
    params = dict(copied.named_parameters())
    with torch.no_grad():
        for mat, t in zip(report.matrices, report.targets, strict=True):
            p = params[names[id(mat.param)]]
            p.copy_(mat.unview(prune_weights(mat.view(p.detach()), None, t, how="magnitude")))
    return copied


def gram_of(model, mat, calib):
    """The Gram matrix of ``mat``'s inputs over ``calib``, one block per group."""
    gram = torch.zeros(mat.groups, mat.cols, mat.cols, dtype=torch.float64)

    def add(_i, g0, x, *_):
        gram[g0 : g0 + len(x)] += x.double().transpose(1, 2) @ x.double()

    with watch([mat], add), torch.no_grad(), slow_attention(model):
        for batch in calib:
            run(model, batch)
    return gram


@pytest.mark.parametrize("kind", list(CASES))
@torch.no_grad()
def test_each_matrix_refit_writes_its_output_more_faithfully_than_magnitude(kind):
    # One matrix pruned at a time, so it is cut and judged on the same inputs: the original
    # model's. Its output error over them is the sum over rows of dW A dW^T.
    model, calib = CASES[kind]()
    model.eval()
    ratios = {}
    for mat in prune(copy.deepcopy(model), calib, 0.5).matrices:
        if int(0.5 * mat.cols) == 0:  # too few inputs to lose one (Mamba's dt_proj, here)
            continue
        refit = copy.deepcopy(model)
        (cut,) = [m for m in find(refit) if m.name == mat.name]
        one = prune(refit, calib, 0.5, layers=[cut])
        (dense,) = [m for m in find(model) if m.name == mat.name]
        (plain,) = [m for m in find(magnitude_like(model, refit, one)) if m.name == mat.name]
        gram = gram_of(model, dense, calib)

        def error(w, dense=dense, gram=gram):
            d = (w - dense.weight()).double()
            return float(torch.einsum("grc,gcd,grd->", d, gram, d))

        ratios[mat.name] = error(cut.weight()) / error(plain.weight())
    assert max(ratios.values()) < 1, ratios


# Not the CNN: at random initialization its output errors are near zero, and magnitude's
# errors from different blocks can cancel by chance; each of its matrices is checked above.
@pytest.mark.parametrize("kind", [k for k in CASES if k != "cnn"])
def test_the_refit_keeps_the_model_output_closer_than_magnitude(kind):
    model, calib = CASES[kind]()
    model.eval()
    want = outputs(model, calib)
    refit = copy.deepcopy(model)
    report = prune(refit, calib, 0.5)

    def err(m):
        pairs = zip(outputs(m, calib), want, strict=True)
        return sum(float((o - t).square().mean()) for o, t in pairs)

    assert err(refit) < err(magnitude_like(model, refit, report))


def test_the_head_and_a_convolutional_stem_stay_dense_by_default():
    model, calib = CASES["cnn"]()
    report = prune(model.eval(), calib, 0.5)
    assert report.dense == ["stem.weight", "head.weight"]
    assert (model.stem.weight != 0).all() and (model.head.weight != 0).all()


def test_a_loss_gives_each_matrix_its_own_share_and_meets_the_total():
    model, calib = CASES["llama"]()
    report = prune(model.eval(), calib, 0.6, loss=lambda m, ids: m(ids, labels=ids).loss)
    assert len({round(t, 3) for t in report.targets}) > 1
    assert all(0.5 - 1e-6 <= t <= 0.7 + 1e-6 for t in report.targets)
    sizes = [mat.param.numel() for mat in report.matrices]
    planned = sum(t * n for t, n in zip(report.targets, sizes, strict=True)) / sum(sizes)
    assert planned == pytest.approx(0.6)
    for mat, t, s in zip(report.matrices, report.targets, report.sparsity, strict=True):
        assert s == pytest.approx(1 - kept_per_row(t, mat.cols) / mat.cols)  # whole weights per row


def test_the_budget_holds_one_matrixs_saliencies_at_a_time(monkeypatch):
    # all at once they are a float32 copy of every pruned weight: 26 GB for OLMoE-1B-7B
    alive, most = [], [0]
    make = OutputSensitivity.saliency

    def saliency(rec, i):
        alive[:] = [a for a in alive if a() is not None]
        most[0] = max(most[0], len(alive))
        out = make(rec, i)
        alive.append(weakref.ref(out))
        return out

    monkeypatch.setattr(OutputSensitivity, "saliency", saliency)
    model, calib = CASES["gpt2"]()
    report = prune(model.eval(), calib, 0.6, loss=lambda m, ids: m(ids, labels=ids).loss)
    assert len(report.matrices) > 2
    assert most[0] <= 1  # the one before is still the allocation's loop variable


def test_two_of_four():
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 3))
    report = prune(model.eval(), [torch.randn(16, 8) for _ in range(3)], n=2, m=4)
    for mat in report.matrices:
        groups = (mat.weight() != 0).reshape(mat.groups, mat.rows, -1, 4).sum(-1)
        assert (groups <= 2).all()
    with pytest.raises(ValueError, match="n:m"):
        prune(CNN().eval(), images(), n=2, m=4)  # a depthwise block has 9 inputs per row


def test_a_layer_used_twice_is_measured_on_both_uses():
    lin = nn.Linear(8, 8)
    model = nn.Sequential(lin, nn.ReLU(), lin, nn.Linear(8, 2)).double().eval()
    calib = [torch.randn(16, 8, dtype=torch.float64) for _ in range(3)]
    before = lin.weight.detach().clone()
    (mat,) = [m for m in find(model) if m.name == "0.weight"]
    both = gram_of(model, mat, calib)[0]  # every product: the inputs of both uses
    first = sum(x.T @ x for x in calib)  # the first use's inputs alone
    report = prune(model, calib, 0.5)
    assert [m.name for m in report.matrices] == ["0.weight"]
    assert report.sparsity[0] == pytest.approx(0.5)
    torch.testing.assert_close(lin.weight.detach(), prune_weights(before, both, 0.5))
    assert not torch.allclose(lin.weight, prune_weights(before, first, 0.5))


def test_bad_input_is_refused():
    model, calib = CASES["mlp"]()
    with pytest.raises(ValueError, match="iterator"):
        prune(model, iter(calib), 0.5)
    with pytest.raises(ValueError, match="no weight matrix"):
        prune(nn.Sequential(nn.ReLU()), calib, 0.5)


@pytest.mark.parametrize("kind", ["cnn", "lstm", "transformer", "llama"])
def test_prune_while_distilling_reaches_the_targets_and_leaves_the_original(kind):
    model, calib = CASES[kind]()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    loss = (lambda m, ids: m(ids, labels=ids).loss) if kind == "llama" else None
    result = prune_while_distilling(  # start_gap given: the cnn's own default, as vision, is 0
        model, calib, calib, 0.6, steps=12, lr=1e-3, loss=loss, start_gap=0.2, every=3, ramp=0.5
    )
    for n, p in model.named_parameters():
        assert torch.equal(p, before[n]), n
    pruned = result.pruned
    for mat, t, s in zip(pruned.matrices, pruned.targets, pruned.sparsity, strict=True):
        assert s == pytest.approx(1 - max(1, round((1 - t) * mat.cols)) / mat.cols), mat.name
    assert pruned.overall == pytest.approx(0.6, abs=0.02)
    assert len(result.losses) == 12 and all(map(torch.isfinite, torch.tensor(result.losses)))
    assert [c["step"] for c in result.cuts] == [3, 6]
    assert not result.student.training
    assert all(torch.isfinite(o).all() for o in outputs(result.student, calib))


class Experts(nn.Module):
    """A mixture of experts kept as one stacked weight, each expert a block passed to F.linear.

    Expert 3 is never routed to.
    """

    def __init__(self, n=4, dim=8, hidden=16, transpose=False):
        super().__init__()
        shape = (n, dim, hidden) if transpose else (n, hidden, dim)  # stored (in, out) or not
        self.up = nn.Parameter(torch.randn(shape) / dim**0.5)
        self.head = nn.Linear(hidden, 3)
        self.transpose = transpose

    def forward(self, x):
        route = (x[:, 0] > 0).long() + (x[:, 1] > 0).long()  # experts 0, 1 and 2
        out = x.new_zeros(len(x), self.head.in_features)
        for e in range(len(self.up)):
            rows = route == e
            if rows.any():
                w = self.up[e].t() if self.transpose else self.up[e]
                out[rows] = F.relu(F.linear(x[rows], w))
        return self.head(out)


def test_stacked_experts_are_pruned_block_by_block():
    model = Experts().eval()
    before = model.up.detach().clone()
    calib = [torch.randn(32, 8) for _ in range(4)]
    loss = lambda m, x: m(x).square().mean()  # noqa: E731
    report = prune(model, calib, 0.5, loss=loss)
    assert [m.name for m in report.matrices] == ["up"] and report.matrices[0].groups == 4
    assert report.uncovered == [] and report.unseen == []
    assert ((model.up == 0).sum(-1) == 4).all()  # every row of every expert
    unrouted = prune_weights(before[3], None, report.targets[0], how="magnitude")
    assert torch.equal(model.up[3], unrouted)  # no input reached it: cut by magnitude


@pytest.mark.parametrize(
    ("case", "kind", "lr", "gap"), [("cnn", "vision", 1e-4, 0.0), ("llama", "language", 1e-5, 0.2)]
)
def test_prune_while_distilling_defaults_by_kind(case, kind, lr, gap):
    model, calib = CASES[case]()
    result = prune_while_distilling(model, calib, calib, 0.6, steps=6, every=3, ramp=1)
    assert (result.kind, result.lr, result.start_gap) == (kind, lr, gap)
    first, last = result.cuts[0]["sparsity"], result.pruned.overall
    assert first == pytest.approx(last) if gap == 0 else first < last - 0.01


def test_an_explicit_argument_wins_over_the_kind():
    model, calib = CASES["cnn"]()
    result = prune_while_distilling(
        model, calib, calib, 0.6, steps=6, lr=1e-3, start_gap=0.2, every=3, ramp=1
    )
    assert (result.kind, result.lr, result.start_gap) == ("vision", 1e-3, 0.2)
    assert result.cuts[0]["sparsity"] < result.pruned.overall - 0.01  # cut during training
    result = prune_while_distilling(model, calib, calib, 0.6, steps=6, kind="language", every=3)
    assert (result.kind, result.lr, result.start_gap) == ("language", 1e-5, 0.2)


def test_a_model_of_no_known_kind_must_pass_lr():
    model, calib = CASES["mlp"]()
    with pytest.raises(ValueError, match="pass lr.*None"):
        prune_while_distilling(model, calib, calib, 0.6, steps=6)
    with pytest.raises(ValueError, match="kind must be one of"):
        prune_while_distilling(model, calib, calib, 0.6, steps=6, lr=1e-3, kind="audio")
    result = prune_while_distilling(model, calib, calib, 0.6, steps=6, lr=1e-3, every=3)
    assert (result.kind, result.start_gap) == (None, 0.2)


def test_an_expert_no_token_reaches_in_training_is_cut_by_magnitude():
    model = Experts().eval()
    calib = [torch.randn(32, 8) for _ in range(4)]
    result = prune_while_distilling(model, calib, calib, 0.75, steps=8, lr=1e-3, every=2, ramp=1)
    kept = result.student.up[3] != 0
    assert (kept.sum(-1) == 2).all()  # 75% of 8 inputs cut, in every row
    biggest = model.up[3].abs().topk(2, dim=-1).indices
    assert torch.equal(kept, torch.zeros_like(kept).scatter_(-1, biggest, True))


def test_a_stack_used_any_other_way_is_left_alone_and_reported():
    model = Experts(transpose=True).eval()  # F.linear gets each block transposed
    before = model.up.detach().clone()
    report = prune(model, [torch.randn(32, 8) for _ in range(3)], 0.5, layers=[model])
    assert report.unseen == ["up"] and torch.equal(model.up, before)


def test_a_scale_shaped_like_a_stack_is_not_a_matrix():
    torchvision = pytest.importorskip("torchvision")
    model = torchvision.models.convnext_tiny().eval()  # each block: (C, 1, 1) layer_scale
    report = prune(model, [torch.randn(2, 3, 64, 64)], 0.5)
    assert report.unseen == []
    assert {"features.1.0.layer_scale", "features.7.2.layer_scale"} <= dict(report.uncovered).keys()


def test_hugging_face_experts_are_pruned():
    transformers = pytest.importorskip("transformers")
    config = transformers.MixtralConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_local_experts=4,
        num_experts_per_tok=2,
    )
    model = transformers.MixtralForCausalLM(config).eval()
    was = getattr(model.config, "_experts_implementation", None)
    report = prune(model, tokens(3, vocab=64), 0.5)
    experts = [n for n, p in model.named_parameters() if ".experts." in n]
    pruned = {m.name for m in report.matrices}
    assert experts and all(n in pruned for n in experts)  # fused (5.x) or one Linear each
    assert getattr(model.config, "_experts_implementation", None) == was
    assert report.overall == pytest.approx(0.5, abs=0.05)


def test_top_level_names():
    assert substill.prune is prune and substill.prune_while_distilling is prune_while_distilling


@pytest.mark.parametrize("key", ["lr", "start_gap"])
@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_invalid_distillation_schedule_fails_before_calibration(key, bad):
    model, calib = CASES["cnn"]()
    with pytest.raises(ValueError, match=key):
        prune_while_distilling(model, calib, calib, 0.6, steps=6, **{key: bad})

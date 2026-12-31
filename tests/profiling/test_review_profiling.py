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


def _tiny(family):
    """A one-layer BLOOM or GPT-Neo: a `transformer.h` model without the GPT-2 layout."""
    tf = pytest.importorskip("transformers")
    if family == "bloom":
        cfg = tf.BloomConfig(vocab_size=64, hidden_size=32, n_layer=1, n_head=4)
        return tf.BloomForCausalLM(cfg).eval()
    cfg = tf.GPTNeoConfig(
        vocab_size=64, hidden_size=32, num_layers=1, num_heads=4, attention_types=[[["global"], 1]]
    )
    return tf.GPTNeoForCausalLM(cfg).eval()


@pytest.mark.parametrize("family", ["bloom", "gpt_neo"])
def test_gpt2_detector_does_not_claim_other_transformer_h_models(family):
    """Any model with `transformer.h` got GPT-2 branch paths, which profile() then failed on."""
    from substill.autodetect import autodetect_branches

    model = _tiny(family)
    with pytest.raises(NotImplementedError):
        autodetect_branches(model)
    # A residual branch is a whole block, which every `transformer.h` model has.
    assert [b.module_path for b in autodetect_branches(model, mode="residual")] == [
        "transformer.h.0"
    ]


def test_a_registered_detector_runs_before_the_built_ins():
    from substill import autodetect
    from substill.autodetect import BranchSpec, autodetect_branches, register

    mine = [BranchSpec("mlp", "transformer.h.0.mlp.dense_4h_to_h", "ffn.down")]
    before = list(autodetect._DETECTORS)
    register("mine", lambda model, mode: mine)
    try:
        assert autodetect_branches(_tiny("bloom")) == mine
    finally:
        autodetect._DETECTORS[:] = before


def test_bootstrap_angles_compare_every_pair_at_one_common_rank(monkeypatch):
    """With split ranks 10, 10 and 5, the 10-vs-10 pair was compared at rank 10 and cut to its
    five smallest angles. Its top-10 spans match, so that read 0 degrees, though its top-5
    subspaces differ by a 90 degree direction; the reported max was the 45 degrees each makes
    with the third split."""
    from types import SimpleNamespace

    from substill.profiling import stability

    eye = torch.eye(32)
    halfway = (eye[:, 4:5] + eye[:, 5:6]) / 2**0.5
    bases = [
        eye[:, :10],
        eye[:, [0, 1, 2, 3, 5, 4, 6, 7, 8, 9]],  # e4 and e5 swap places across the top-5 edge
        torch.cat([eye[:, :4], halfway], dim=1),
    ]

    class _Analyzer:
        def __init__(self, **kw):
            pass

        def analyze(self, name, cov, source):
            return SimpleNamespace(principal_components=bases.pop(0))

    monkeypatch.setattr(stability, "SVDAnalyzer", _Analyzer)
    data = [(torch.randn(4), torch.zeros(1)) for _ in range(8)]
    out = stability.bootstrap_principal_angles(
        nn.Sequential(nn.Linear(4, 4)), data, ["0"], n_boot=3, batch_size=4, num_workers=0
    )["0"]
    assert out.k == 5
    assert out.max_angle_deg == pytest.approx(90.0, abs=1e-3)


def _top_k_batches(lam_top, mean, *, C=32, k=4, n=64, seed=0):
    """Batches with top-k variances lam_top..lam_top/4, the rest 0.01, offset by `mean`."""
    g = torch.Generator().manual_seed(seed)
    Q = torch.linalg.qr(torch.randn(C, C, generator=g))[0]
    var = torch.cat([torch.linspace(lam_top, lam_top / 4, k), 0.01 * torch.ones(C - k)])
    mu = torch.randn(C, generator=g)
    mu = mu / mu.norm() * mean
    return Q[:, :k], [(torch.randn(256, C, generator=g) * var.sqrt()) @ Q.T + mu for _ in range(n)]


def _max_angle_deg(A, B):
    s = torch.linalg.svdvals(A.T.double() @ B.double()).clamp(-1, 1)
    return float(torch.rad2deg(torch.arccos(s)).max())


@pytest.mark.parametrize("lam_top", [100.0, 225.0, 1e4])
def test_oja_converges_when_the_top_variance_is_large(lam_top):
    """The unnormalized step went NaN once oja_lr * lambda_max passed about 2 (lambda 200 at
    the default lr); residual streams often have larger variances than that."""
    from substill.profiling.streaming_pca import StreamingPCA

    truth, batches = _top_k_batches(lam_top, 3.0, n=200)
    oja = StreamingPCA(32, k=4, backend="oja")
    for b in batches:
        oja.update(b)
    assert _max_angle_deg(oja.top_k()[0], truth) < 2.0


def test_randomized_pca_tracks_the_centered_subspace_under_a_large_mean():
    """E[xx^T] Omega - mu mu^T Omega was formed in float32, which cancels to noise when the
    mean is large next to the spread (74 degrees off at mean / top std = 1000)."""
    from substill.profiling.streaming_pca import StreamingPCA

    truth, batches = _top_k_batches(1.0, 1000.0)
    rand = StreamingPCA(32, k=4, backend="randomized", seed=1)
    for b in batches:
        rand.update(b)
    basis, eigenvalues = rand.top_k()
    assert basis.dtype == eigenvalues.dtype == torch.float32
    assert _max_angle_deg(basis, truth) < 2.0


mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")


@mps
def test_covariance_of_apple_gpu_activations_is_summed_on_the_cpu():
    """.to(cpu, float64) casts on the Apple GPU first, which has no float64, so profile()
    raised on the first batch there."""
    from substill.profiling.activation_capture import CovarianceAccumulator

    acc = CovarianceAccumulator(16)
    acc.update((torch.randn(4, 8, 16) + 3).to("mps"))
    assert acc.sum_xx.device.type == "cpu" and acc.n == 32


@mps
def test_randomized_pca_takes_apple_gpu_activations():
    from substill.profiling.streaming_pca import StreamingPCA

    rand = StreamingPCA(16, k=2, backend="randomized", device="mps")
    rand.update((torch.randn(4, 8, 16) + 3).to("mps"))
    assert rand.top_k()[0].device.type == "mps"


def _monotone_scores(monkeypatch, passes_from):
    """Replace the KL score with a step that meets any tolerance from rank `passes_from` on."""
    from substill.profiling import behavioral_rank

    def score(teacher, spec, basis, k, *args):
        return 0.0 if k >= passes_from else 1.0

    monkeypatch.setattr(behavioral_rank, "_score_rank", score)


@pytest.mark.parametrize(("passes_from", "min_rank"), [(10, 1), (3, 3), (5, 3), (1, 1), (32, 1)])
def test_linear_search_returns_the_smallest_passing_rank(monkeypatch, passes_from, min_rank):
    """It returned the first ladder rung that passed: 16 where bisection finds 10."""
    from substill.autodetect import BranchSpec
    from substill.profiling.behavioral_rank import choose_behavioral_rank

    _monotone_scores(monkeypatch, passes_from)
    spec = BranchSpec("x", "", "attn.o")
    args = (nn.Linear(2, 2), spec, torch.eye(32), [torch.zeros(1, 2)])
    for search in ("linear", "bisect"):
        k, _ = choose_behavioral_rank(*args, search=search, min_rank=min_rank)
        assert k == passes_from, search


@pytest.mark.parametrize("search", ["linear", "bisect"])
def test_rank_search_warns_when_even_max_rank_misses_the_tolerance(monkeypatch, search):
    from substill.autodetect import BranchSpec
    from substill.profiling.behavioral_rank import choose_behavioral_rank

    _monotone_scores(monkeypatch, 64)
    spec = BranchSpec("x", "", "attn.o")
    with pytest.warns(UserWarning, match="max_rank"):
        k, _ = choose_behavioral_rank(
            nn.Linear(2, 2), spec, torch.eye(32), [torch.zeros(1, 2)], search=search
        )
    assert k == 32


def test_kl_of_bfloat16_logits_is_computed_in_float32():
    """log_softmax in bfloat16 put a 7e-4 floor under a KL whose true value is 5e-7."""
    from substill.profiling.behavioral_rank import _weighted_kl

    g = torch.Generator().manual_seed(0)
    ref = (3 * torch.randn(4, 8, 1000, generator=g)).bfloat16()
    pat = (ref.float() + 1e-2 * torch.randn(4, 8, 1000, generator=g)).bfloat16()
    r, p = ref.double().log_softmax(-1), pat.double().log_softmax(-1)
    truth = float((r.exp() * (r - p)).sum(-1).sum())
    total, _ = _weighted_kl(ref, pat, None)
    assert total == pytest.approx(truth, rel=1e-2)


def test_full_rank_patch_leaves_a_bfloat16_model_unchanged():
    """Projecting in bfloat16 rounded V, so V V^T was not the identity at full rank, and the
    KL itself was bfloat16 noise: about 3e-4 in size, of either sign, where it should be 0."""
    from substill.autodetect import autodetect_branches
    from substill.profiling.behavioral_rank import choose_behavioral_rank
    from tests.helpers import lm_batches, orthonormal, tiny_gpt2

    torch.manual_seed(0)
    model = tiny_gpt2(n_layer=1).to(torch.bfloat16).eval()
    spec = next(s for s in autodetect_branches(model) if s.kind == "attn.o")
    _, curve = choose_behavioral_rank(model, spec, orthonormal(32, 32), lm_batches(n=2), tol=1.0)
    assert curve[0][0] == 32 and abs(curve[0][1]) < 1e-6


class _ConvNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.head = nn.Linear(8, 10)

    def forward(self, x):
        return self.head(self.conv(x).relu().mean(dim=(2, 3)))


@pytest.mark.parametrize("width", [6, 8], ids=["W!=C", "W==C"])
def test_profile_refuses_a_convolutional_branch(width):
    """Channels were read from the last axis, the width of (B, C, H, W): a shape error when
    W != C, and when W == C a profile of the wrong axis."""
    import substill
    from substill.autodetect import BranchSpec

    torch.manual_seed(0)
    images = [torch.randn(2, 3, width, width) for _ in range(2)]
    spec = BranchSpec("conv", "conv", "ffn.up")
    with pytest.raises(ValueError, match="4-D"):
        substill.profile(_ConvNet().eval(), images, branches=[spec])


def test_rank_search_refuses_a_convolutional_branch():
    from substill.autodetect import BranchSpec
    from substill.profiling.behavioral_rank import choose_behavioral_rank

    spec = BranchSpec("conv", "conv", "ffn.up")
    with pytest.raises(ValueError, match="4-D"):
        choose_behavioral_rank(_ConvNet().eval(), spec, torch.eye(8), [torch.randn(2, 3, 8, 8)])


@pytest.mark.parametrize("definition", ["variance", "stable", "participation", "entropy"])
@pytest.mark.parametrize("scale", [1e-14, 1.0, 1e12])
def test_svd_analyzer_rank_does_not_depend_on_scale(definition, scale):
    """Absolute floors (1e-10, 1e-20) turned every spectrum on a small scale into rank 1."""
    from substill.profiling.svd_analysis import SVDAnalyzer

    spectrum = torch.tensor([4.0, 3.0, 2.0, 1.0, 0.5, 0.25])
    analyzer = SVDAnalyzer(definition=definition, variance_threshold=0.9)
    want = analyzer.compute_effective_rank(spectrum)
    assert want > 1
    assert analyzer.compute_effective_rank(spectrum * scale) == want
    assert analyzer.compute_effective_rank(torch.zeros(6)) == 1


def _tiny_decoder(family):
    tf = pytest.importorskip("transformers")
    Config, Model = {
        "gemma": (tf.GemmaConfig, tf.GemmaForCausalLM),
        "gemma2": (tf.Gemma2Config, tf.Gemma2ForCausalLM),
        "llama": (tf.LlamaConfig, tf.LlamaForCausalLM),
    }[family]
    cfg = Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    torch.manual_seed(0)
    model = Model(cfg).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.copy_(0.3 * torch.randn_like(p))
    return model


@pytest.mark.parametrize("family", ["gemma", "gemma2"])
def test_fold_llama_refuses_gemma_norms_and_leaves_the_model_alone(family):
    """Gemma's RMSNorm scales by (1 + weight), and Gemma2's post_attention_layernorm does not
    feed the MLP: the fold changed logits by 0.06 and 0.56."""
    from substill.profiling.gamma_fold import fold_llama

    model = _tiny_decoder(family)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with pytest.raises(NotImplementedError):
        fold_llama(model)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


def test_fold_llama_refuses_a_sandwich_norm_layer():
    """With a pre_feedforward_layernorm, post_attention_layernorm normalizes the attention
    output, not the MLP input, whatever its norm class."""
    from substill.profiling.gamma_fold import fold_llama

    model = _tiny_decoder("llama")
    layer = model.model.layers[0]
    layer.pre_feedforward_layernorm = type(layer.post_attention_layernorm)(32)
    with pytest.raises(NotImplementedError, match="pre_feedforward_layernorm"):
        fold_llama(model)


def test_fold_pair_refuses_a_one_plus_weight_norm():
    from substill.profiling.gamma_fold import fold_pair

    norm = _tiny_decoder("gemma").model.layers[0].input_layernorm
    with pytest.raises(NotImplementedError, match="weight"):
        fold_pair(norm, nn.Linear(32, 8))


def test_profile_weighs_tokens_by_entropy_across_batches_not_within_each(monkeypatch):
    """Each batch's weights were rescaled to mean 1, so a token counted relative to its own
    batch: a low-entropy batch weighed as much as a high-entropy one in the pooled KL."""
    import substill
    from substill import api
    from substill.profiling.token_weighting import entropy_weights
    from tests.helpers import lm_batches, tiny_gpt2

    seen = []

    def fake_choose(model, spec, basis, batches, *, token_weights, **kw):
        seen.append(token_weights)
        return 1, []

    monkeypatch.setattr(api, "choose_behavioral_rank", fake_choose)
    torch.manual_seed(0)
    model = tiny_gpt2(n_layer=1).eval()
    batches = lm_batches(n=2)
    substill.profile(model, batches, mode="residual", token_weighting="entropy")
    with torch.no_grad():
        want = [entropy_weights(model(**b).logits) for b in batches]
    assert all(torch.allclose(w, e) for w, e in zip(seen[0], want, strict=True))


class _BiasedLM(nn.Module):
    """Tokens -> 4-D embedding -> `up` (32 wide, with a large bias) -> logits."""

    def __init__(self, vocab=64, width=32):
        super().__init__()
        self.embed = nn.Embedding(vocab, 4)
        self.up = nn.Linear(4, width)
        self.head = nn.Linear(width, vocab)
        with torch.no_grad():
            self.up.bias.copy_(3 * torch.randn(width))
            self.head.weight.mul_(4)

    def forward(self, input_ids):
        return self.head(self.up(self.embed(input_ids)))


def test_profile_basis_holds_the_mean_the_projection_keeps():
    """The basis came from the centered covariance, but the search projects x itself and the
    student carries V^T x: the mean sat in arbitrary low-variance directions, so a branch
    with 4 varying directions and a bias needed rank 31."""
    import substill
    from substill.autodetect import BranchSpec

    torch.manual_seed(0)
    model = _BiasedLM().eval()
    batches = [torch.randint(0, 64, (4, 16)) for _ in range(8)]
    b = substill.profile(model, batches, branches=[BranchSpec("up", "up", "ffn.up")]).branches[0]
    assert b.behavioral_rank <= 5
    assert b.variance_rank == 4  # still the covariance's: four directions vary
    with torch.no_grad():
        x = torch.cat([model.up(model.embed(t)).reshape(-1, 32) for t in batches]).double()
    second = x.T @ x / len(x)
    V = b.principal_components.double()
    assert torch.allclose(V.T @ second @ V, torch.diag(b.eigenvalues.double()), atol=1e-3)
    mean = x.mean(0)
    assert (V[:, :5] @ (V[:, :5].T @ mean)).norm() > 0.999 * mean.norm()


class _WideSpectrumLM(nn.Module):
    """Embedding rows Q diag(s) z with s from 1e2 to 1e-3: second-moment eigenvalues 1e4 to
    1e-6, a span of 1e10."""

    def __init__(self, vocab=256, width=32):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        Q = torch.linalg.qr(torch.randn(width, width, generator=g, dtype=torch.float64))[0]
        s = torch.logspace(2, -3, width, dtype=torch.float64)
        z = torch.randn(vocab, width, generator=g, dtype=torch.float64)
        self.embed = nn.Embedding(vocab, width)
        self.embed.weight.data.copy_((z * s) @ Q.T)
        self.tap = nn.Identity()
        self.head = nn.Linear(width, vocab)

    def forward(self, input_ids):
        return self.head(self.tap(self.embed(input_ids)))


def test_profile_resolves_tail_directions_of_a_wide_spectrum():
    """The float64 sums were rounded to float32 and eigh ran in float32, so every direction
    below about 1e-7 of the top eigenvalue came back as noise."""
    import substill
    from substill.autodetect import BranchSpec

    torch.manual_seed(0)
    model = _WideSpectrumLM().eval()
    batches = [torch.arange(256).view(4, 64)]
    spec = BranchSpec("tap", "tap", "ffn.up")
    b = substill.profile(model, batches, branches=[spec], max_rank=1).branches[0]
    x = model.embed.weight.detach().double()
    lam, U = torch.linalg.eigh(x.T @ x / len(x))
    lam, U = lam.flip(0), U.flip(1)
    tail = lam < 1e-7 * lam[0]
    assert tail.sum() >= 8
    cos = (b.principal_components.double() * U).sum(0).abs()
    assert cos[tail].min() > 0.99


def test_profile_can_keep_its_sums_on_the_cpu(monkeypatch):
    """Every branch holds a float64 C x C sum at once: about 84 GB for Llama-2-7B in branch
    mode, which no single accelerator holds. There was no way to put them elsewhere."""
    import substill
    from substill import api
    from substill.autodetect import BranchSpec

    seen = []
    real = api.BranchCaptureEngine

    def engine(model, branches, *, accumulator_device=None):
        seen.append(accumulator_device)
        return real(model, branches, accumulator_device=accumulator_device)

    monkeypatch.setattr(api, "BranchCaptureEngine", engine)
    torch.manual_seed(0)
    model, batches = _BiasedLM().eval(), [torch.randint(0, 64, (4, 16))]
    spec = BranchSpec("up", "up", "ffn.up")
    default = substill.profile(model, batches, branches=[spec])
    on_cpu = substill.profile(model, batches, branches=[spec], accumulator_device="cpu")
    assert seen == ["cpu", "cpu"]  # the model's device, then the one asked for
    a, c = default.branches[0], on_cpu.branches[0]
    assert torch.equal(a.principal_components, c.principal_components)
    assert a.behavioral_rank == c.behavioral_rank


class _ConstantDirectionLM(nn.Module):
    """`up` varies in 3 directions and adds a constant bias in a 4th, which the head reads."""

    def __init__(self, vocab=32, width=8):
        super().__init__()
        self.embed = nn.Embedding(vocab, 3)
        self.up = nn.Linear(3, width)
        self.head = nn.Linear(width, vocab, bias=False)
        with torch.no_grad():
            self.up.weight.zero_()
            self.up.weight[:3].copy_(torch.eye(3))
            self.up.bias.zero_()
            self.up.bias[3] = 2.0
            self.head.weight[:, 3] *= 10

    def forward(self, input_ids):
        return self.head(self.up(self.embed(input_ids)))


def _ids(vocab=32):
    g = torch.Generator().manual_seed(0)
    return [{"input_ids": torch.randint(0, vocab, (4, 16), generator=g)} for _ in range(2)]


def test_functional_score_counts_a_constant_direction():
    """q = lambda * E[(u^T g)^2] took lambda from the centered covariance: a constant direction
    got q = 0 and ranked last, though dropping it costs the most."""
    import substill
    from substill.autodetect import BranchSpec
    from substill.profiling.functional_score import score_directions

    torch.manual_seed(0)
    model = _ConstantDirectionLM().eval()
    prof = substill.profile(model, _ids(), branches=[BranchSpec("up", "up", "ffn.up")])
    s = score_directions(model, prof, _ids())["up"]
    const = int(prof.branches[0].principal_components[3].abs().argmax())
    assert int(s.topk(1)) == const


def test_functional_score_leaves_the_callers_parameters_alone():
    """Every parameter was set to require grad, so each batch built a full set of parameter
    gradients, and any .grad the caller held was erased."""
    from substill.api import BranchProfile, TeacherProfile
    from substill.profiling.functional_score import score_directions

    torch.manual_seed(0)
    model = _ConstantDirectionLM().eval()
    model.embed.requires_grad_(False)
    model.up.requires_grad_(False)
    sentinel = torch.full_like(model.head.weight, 7.0)
    model.head.weight.grad = sentinel
    during = []
    model.up.register_forward_hook(
        lambda m, a, out: during.append([p.requires_grad for p in model.parameters()])
    )
    flags = [p.requires_grad for p in model.parameters()]
    bp = BranchProfile("up", "ffn.up", "up", torch.eye(8), torch.ones(8), 8, 8, 8)
    s = score_directions(model, TeacherProfile([bp]), _ids())["up"]
    assert [p.requires_grad for p in model.parameters()] == flags
    assert all(d == flags for d in during)
    assert model.head.weight.grad is sentinel and bool((sentinel == 7).all())
    assert model.up.weight.grad is None and model.embed.weight.grad is None
    assert s.grad_inner_sq[3] > 0


def test_functional_score_matches_with_a_frozen_teacher():
    """A frozen teacher (no parameter requiring grad) is scored like a trainable one."""
    from substill.api import BranchProfile, TeacherProfile
    from substill.profiling.functional_score import score_directions

    torch.manual_seed(0)
    model = _ConstantDirectionLM().eval()
    bp = BranchProfile("up", "ffn.up", "up", torch.eye(8), torch.ones(8), 8, 8, 8)
    live = score_directions(model, TeacherProfile([bp]), _ids())["up"].q
    frozen = score_directions(model.requires_grad_(False), TeacherProfile([bp]), _ids())["up"].q
    assert torch.equal(live, frozen)


def _mps_runs_kernels():
    """Whether this machine's MPS backend can compile its kernels (some torch builds can't on
    an older macOS)."""
    try:
        return bool((torch.arange(4).to("mps") != 1).any().item())
    except RuntimeError:
        return False


@mps
def test_functional_score_runs_on_an_apple_gpu():
    """The gradient was cast to float64 where it lived, which an Apple GPU can't do."""
    from substill.api import BranchProfile, TeacherProfile
    from substill.profiling.functional_score import score_directions

    if not _mps_runs_kernels():
        pytest.skip("this MPS backend cannot compile kernels on this macOS")
    torch.manual_seed(0)
    model = _ConstantDirectionLM().eval()
    prof = TeacherProfile(
        [BranchProfile("up", "ffn.up", "up", torch.eye(8), torch.ones(8), 8, 8, 8)]
    )
    cpu = score_directions(model, prof, _ids())["up"].q
    gpu = score_directions(model.to("mps"), prof, _ids(), device="mps")["up"].q
    torch.testing.assert_close(gpu, cpu, rtol=1e-4, atol=1e-8)


def test_a_refreshed_profile_has_the_same_basis_profile_builds():
    """Re-absorption refreshes the basis with the profile's own decomposition (E[x x^T])."""
    import substill
    from substill.training.reabsorb import recompute_principal_components
    from tests.helpers import tiny_gpt2

    torch.manual_seed(0)
    teacher = tiny_gpt2(vocab=40, n_embd=16, n_head=2, positions=16)
    with torch.no_grad():  # a mean the covariance basis would bury in low-variance directions
        teacher.transformer.wpe.weight.add_(3.0)
    g = torch.Generator().manual_seed(1)
    batches = [{"input_ids": torch.randint(0, 40, (2, 12), generator=g)} for _ in range(3)]
    prof = substill.profile(
        teacher, batches, rank_tol=0.5, n_calib_batches=3, behavioral_calib_batches=1
    )
    fresh = recompute_principal_components(teacher, prof, batches, device="cpu")
    for old, new in zip(prof.branches, fresh.branches, strict=True):
        overlap = (old.principal_components.T @ new.principal_components)[:4, :4].abs()
        assert torch.allclose(overlap.diagonal(), torch.ones(4), atol=1e-4), old.name
        assert torch.allclose(old.eigenvalues, new.eigenvalues, rtol=1e-4, atol=1e-6)


def test_capture_warns_when_it_cannot_leave_padding_out():
    """A branch whose rows don't line up with a padded mask keeps them all, and says so."""
    from substill.profiling.activation_capture import _real_tokens

    x = torch.randn(6, 4)  # flattened rows: no way to tell which are padding
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    with pytest.warns(RuntimeWarning, match="padded positions are counted"):
        assert _real_tokens(x, mask) is x
    aligned = torch.randn(2, 3, 4)
    assert _real_tokens(aligned, mask).shape == (5, 4)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _real_tokens(x, torch.ones(2, 3))  # nothing to leave out: no warning


def test_profile_save_takes_a_parameter(tmp_path):
    """nn.Parameter loads under weights_only=True, so save accepts it like a tensor."""
    prof = TeacherProfile(branches=[], meta={"w": nn.Parameter(torch.ones(2))})
    path = tmp_path / "p.pt"
    prof.save(path)
    assert torch.equal(TeacherProfile.load(path).meta["w"], torch.ones(2))

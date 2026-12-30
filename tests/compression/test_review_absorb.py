"""Regression tests for the absorbed-init review: head geometry, head norms, tying, CPI, DDR."""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import pytest
import torch

transformers = pytest.importorskip("transformers")

from substill import build_student, profile  # noqa: E402
from substill.builders import _build_llama, llama_absorb_targets  # noqa: E402
from substill.compression.width_pruner import (  # noqa: E402
    StudentConfig,
    profile_to_student_config,
)


def _batches(vocab=61, n=3):
    torch.manual_seed(1)
    return [{"input_ids": torch.randint(0, vocab, (2, 12))} for _ in range(n)]


def _prof(teacher):
    return profile(teacher, _batches(), rank_tol=0.5, n_calib_batches=2, behavioral_calib_batches=1)


def _decoder(cls_name, **kw):
    cls = getattr(transformers, f"{cls_name}ForCausalLM", None)
    if cls is None:
        pytest.skip(f"this transformers has no {cls_name}")
    opts = {
        "vocab_size": 61,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 64,
        "tie_word_embeddings": False,
        **kw,
    }
    torch.manual_seed(0)
    t = cls(getattr(transformers, f"{cls_name}Config")(**opts)).eval()
    with torch.no_grad():  # trained-looking gains, so a dropped or misplaced one shows
        for name, p in t.named_parameters():
            if "norm" in name:
                p.uniform_(0.5, 1.5)
    return t


def _full_rank_map(prof, t):
    """Every branch at its full teacher width."""
    c = t.config
    hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    width = {
        "attn.q": c.num_attention_heads * hd,
        "attn.k": c.num_key_value_heads * hd,
        "attn.v": c.num_key_value_heads * hd,
        "ffn.up": c.intermediate_size,
        "ffn.gate": c.intermediate_size,
    }
    return {b.name: width.get(b.kind, c.hidden_size) for b in prof.branches}


def _assert_same_function(t, s):
    ids = _batches()[0]["input_ids"]
    with torch.no_grad():
        a, b = t(input_ids=ids).logits, s(input_ids=ids).logits
    torch.testing.assert_close(b, a, rtol=1e-4, atol=1e-4)


# -- 1. head_dim set apart from hidden_size / heads ----------------------------------------


@pytest.mark.parametrize("cls_name", ["Mistral", "Qwen3"])
def test_a_teacher_with_its_own_head_dim_builds_and_is_itself_at_full_width(cls_name):
    t = _decoder(cls_name, head_dim=32)  # attention 128 wide, residual 64
    prof = _prof(t)
    s = build_student(t, prof, rank_map=_full_rank_map(prof, t)).eval()
    assert s.config.head_dim == 32 and s.config.num_attention_heads == 4
    _assert_same_function(t, s)


@pytest.mark.parametrize("cls_name", ["Mistral", "Qwen3"])
def test_a_teacher_with_its_own_head_dim_builds_by_default(cls_name):
    t = _decoder(cls_name, head_dim=32)
    s = build_student(t, _prof(t), arch_multiplier=1000.0).eval()
    assert s.config.head_dim == 32
    _assert_same_function(t, s)


def test_cpi_builds_on_a_teacher_with_its_own_head_dim():
    import substill

    t = _decoder("Mistral", head_dim=64, hidden_size=128, intermediate_size=256)  # q 256 wide
    pipe = substill.FSDPipeline(t, config=substill.FSDConfig(use_cpi=True, template="llama"))
    pipe.run_profile(_batches())
    s = pipe.build().eval()
    assert s.config.num_attention_heads == 4 and s.config.num_key_value_heads == 2
    assert s.config.head_dim == 32  # CPI halves the head width
    assert s.config.hidden_size == 64  # and the residual stream with it
    with torch.no_grad():
        assert torch.isfinite(s(input_ids=_batches()[0]["input_ids"]).logits).all()


# -- 2. Qwen3's q_norm / k_norm --------------------------------------------------------------


def test_a_full_width_qwen3_student_copies_q_norm_and_k_norm():
    t = _decoder("Qwen3", head_dim=16)  # the 1.7B/8B/14B geometry: head_dim = hidden / heads
    prof = _prof(t)
    s = build_student(t, prof, rank_map=_full_rank_map(prof, t)).eval()
    _assert_same_function(t, s)


def test_a_shattered_qwen3_student_warns_that_its_head_norms_are_not_the_teacher_s():
    t = _decoder("Qwen3", head_dim=16)
    prof = _prof(t)
    cfg = StudentConfig(32, 128, 4, 2, 2)  # heads 32 / 4 = 8 wide, the teacher's 16: shattered
    with pytest.warns(UserWarning, match="q_norm/k_norm"):
        _build_llama(t, prof, cfg, True)


# -- 3. CPI's value basis ---------------------------------------------------------------------


def test_cpi_value_basis_is_the_pca_of_the_values(monkeypatch):
    """Large q/k activations must not pull the V/O basis away from the values' own PCA."""
    import substill
    from substill.compression import absorbed_init
    from substill.compression.cpi import apply_cpi_attention_init, cpi_rank_map

    t = _decoder("Llama", hidden_size=128, intermediate_size=256)  # 4 heads of 32, 2 kv
    with torch.no_grad():
        for layer in t.model.layers:
            layer.self_attn.q_proj.weight.mul_(5.0)
            layer.self_attn.k_proj.weight.mul_(5.0)
    calib = _batches(n=4)
    pipe = substill.FSDPipeline(t, config=substill.FSDConfig(template="llama"))
    pipe.run_profile(calib)
    pipe.config.rank_map = cpi_rank_map(t, pipe.profile, head_dim_ratio=0.5)
    s = pipe.build()

    bases, absorb = {}, absorbed_init.absorbed_linear_init
    monkeypatch.setattr(
        absorbed_init,
        "absorbed_linear_init",
        lambda tm, sm, V_in, V_out: (
            bases.setdefault(tm, V_out) is None or absorb(tm, sm, V_in, V_out)
        ),
    )
    apply_cpi_attention_init(s, t, pipe.profile, calib)

    v_proj, d_h, s_d_h = t.model.layers[0].self_attn.v_proj, 32, 16
    outs = []
    hook = v_proj.register_forward_hook(lambda m, i, o: outs.append(o.detach()))
    with torch.no_grad():
        for b in calib:
            t(**b)
    hook.remove()
    v = torch.cat([o.reshape(-1, 2 * d_h) for o in outs]).double().reshape(-1, 2, d_h)
    Vv = bases[v_proj].double()
    for g in range(2):
        C = v[:, g].T @ v[:, g]
        B = Vv[g * d_h : (g + 1) * d_h, g * s_d_h : (g + 1) * s_d_h]
        kept = torch.trace(B.T @ C @ B) / torch.trace(C)
        best = torch.linalg.eigvalsh(C)[-s_d_h:].sum() / torch.trace(C)
        assert kept >= best - 1e-6, (g, float(kept), float(best))


def test_cpi_real_token_rows_refuse_a_capture_that_does_not_line_up_with_the_mask():
    from substill.compression.cpi import _real_token_rows

    mask = torch.tensor([[1, 1, 1], [1, 0, 0]])
    keep = _real_token_rows({"input_ids": torch.zeros_like(mask), "attention_mask": mask})
    x = torch.arange(2 * 3 * 4.0).reshape(2, 3, 4)
    torch.testing.assert_close(keep(x), x.reshape(6, 4)[[0, 1, 2, 3]])
    with pytest.raises(ValueError, match="line up"):
        keep(x.transpose(0, 1))  # (T, B, C): same size, wrong rows if flattened


# -- 4. a per-layer rank_map collapses to one rank per kind ----------------------------------


def _fake_branches(kinds_ranks):
    return [SimpleNamespace(name=n, kind=k, behavioral_rank=r) for n, k, r in kinds_ranks]


def test_a_rank_map_with_uneven_ranks_per_kind_warns():
    branches = _fake_branches(
        [(f"model.layers.{i}.ffn.up", "ffn.up", 512) for i in range(4)]
        + [("model.layers.0.residual", "block.residual", 256)]
    )
    teacher = SimpleNamespace(
        hidden_size=256, intermediate_size=512, num_attention_heads=4, num_key_value_heads=4,
        num_hidden_layers=4,
    )  # fmt: skip
    rank_map = {f"model.layers.{i}.ffn.up": r for i, r in enumerate([512, 64, 64, 64])}
    with pytest.warns(UserWarning, match=r"ffn\.up 64\.\.512"):
        cfg = profile_to_student_config(branches, teacher_config=teacher, rank_map=rank_map)
    assert cfg.intermediate_size == 512  # one width per kind: the largest
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # an even map says nothing
        profile_to_student_config(
            branches, teacher_config=teacher, rank_map=dict.fromkeys(rank_map, 64)
        )


# -- 11. a rank map keyed by something other than branch names -------------------------------


def test_a_rank_map_keyed_by_module_name_is_refused():
    """``FSDPipeline.fold_for_inference`` keys its map by module; build_student reads branches."""
    branches = _fake_branches(
        [("model.layers.0.attn.q", "attn.q", 64), ("model.layers.0.ffn.up", "ffn.up", 128)]
    )
    teacher = SimpleNamespace(
        hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=4,
        num_hidden_layers=1,
    )  # fmt: skip
    with pytest.raises(ValueError, match="names no profile branch"):
        profile_to_student_config(
            branches, teacher_config=teacher, rank_map={"model.layers.0.self_attn.q_proj": 16}
        )


# -- seq_absorb: the Grassmann basis is never worse than its PCA start -------------------------


def test_grassmann_logit_basis_is_never_worse_than_pca():
    from substill.compression.seq_absorb import (
        grassmann_logit_basis,
        relative_logit_error,
        residual_basis,
    )

    torch.manual_seed(0)
    A, B = torch.randn(16, 16), torch.randn(16, 16)
    S, M = A @ A.T, B @ B.T
    pca = relative_logit_error(S, M, residual_basis(S, 4, method="pca"))
    for lr in (2e-3, 0.5):  # a large step overshoots, and the last iterate is then worse
        V = grassmann_logit_basis(S, M, 4, steps=5, lr=lr)
        assert relative_logit_error(S, M, V) <= pca + 1e-6, lr


# -- sparse_block's warm start -----------------------------------------------------------------


def test_sparse_warm_start_refuses_weights_it_cannot_use():
    from substill.compression.sparse_block import BlockDiagonalCorrection

    corr = BlockDiagonalCorrection(num_heads=2, d_head=3, init="random")
    with pytest.raises(ValueError, match="expected two"):
        corr.warm_init_from_residual(torch.randn(6, 6), torch.randn(4, 4))
    with pytest.raises(ValueError, match="layout"):
        corr.warm_init_from_residual(torch.randn(6, 6), torch.randn(6, 6), layout="conv1d_gpt2")


# -- 5. GQA group size ------------------------------------------------------------------------


def _set_ranks(prof, ranks):
    for b in prof.branches:
        b.behavioral_rank = ranks.get(b.kind, b.behavioral_rank)
    return prof


def test_low_kv_ranks_drop_whole_heads_on_an_mha_teacher():
    t = _decoder("Llama", num_key_value_heads=4)  # MHA, head_dim 16
    prof = _set_ranks(
        _prof(t),
        {"attn.q": 64, "attn.o": 64, "ffn.down": 64, "attn.k": 32, "attn.v": 32,
         "ffn.up": 128, "ffn.gate": 128},
    )  # fmt: skip
    s = build_student(t, prof)
    assert (s.config.num_attention_heads, s.config.num_key_value_heads) == (2, 2)
    q = s.model.layers[0].self_attn.q_proj.weight
    torch.testing.assert_close(q, t.model.layers[0].self_attn.q_proj.weight[:32])  # whole heads


def test_a_large_arch_multiplier_keeps_every_kv_head():
    t = _decoder("Llama", num_attention_heads=8, num_key_value_heads=4)
    s = build_student(t, _prof(t), arch_multiplier=1000.0).eval()
    assert (s.config.num_attention_heads, s.config.num_key_value_heads) == (8, 4)
    _assert_same_function(t, s)


def test_the_default_sizing_keeps_the_teacher_s_group_size():
    t = _decoder("Llama", num_attention_heads=8, num_key_value_heads=2)
    for mult in (0.25, 0.5, 1.0):
        c = build_student(t, _prof(t), arch_multiplier=mult, absorbed_init=False).config
        assert c.num_attention_heads == 4 * c.num_key_value_heads
        assert c.num_key_value_heads <= 2


# -- 6. shattered GQA student with as many kv heads as query heads ---------------------------


def test_a_shattered_student_with_kv_heads_equal_to_heads_builds():
    t = _decoder("Llama", hidden_size=128, intermediate_size=256)  # 4 heads of 32, 2 kv
    prof = _prof(t)
    s = _build_llama(t, prof, StudentConfig(64, 128, 4, 4, 2), True).eval()
    assert s.model.layers[0].self_attn.k_proj.weight.shape == (64, 64)
    with torch.no_grad():
        assert torch.isfinite(s(input_ids=_batches()[0]["input_ids"]).logits).all()
    names = [n for n, *_ in llama_absorb_targets(t, s, prof)]
    assert "model.layers.0.self_attn.k_proj" in names


# -- 8. tied embeddings -----------------------------------------------------------------------


def test_a_tied_teacher_gets_a_tied_student_that_does_not_inflate():
    t = _decoder("Llama", tie_word_embeddings=True)
    s = build_student(t, _prof(t), arch_multiplier=1000.0).eval()
    assert s.config.tie_word_embeddings
    assert s.lm_head.weight.data_ptr() == s.model.embed_tokens.weight.data_ptr()
    assert sum(p.numel() for p in s.parameters()) == sum(p.numel() for p in t.parameters())
    _assert_same_function(t, s)


# -- 10. kv heads capped and dividing the query heads ----------------------------------------


def test_kv_heads_without_kv_branches_never_exceed_the_query_heads():
    branches = _fake_branches([("model.layers.0.residual", "block.residual", 32)])
    teacher = SimpleNamespace(
        hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=4,
        num_hidden_layers=1,
    )  # fmt: skip
    cfg = profile_to_student_config(branches, teacher_config=teacher, min_hidden=8)
    assert (cfg.num_attention_heads, cfg.num_key_value_heads) == (2, 2)


def test_a_student_config_needs_heads_divisible_by_kv_heads():
    with pytest.raises(ValueError, match="multiple"):
        StudentConfig(64, 128, 2, 4, 2)


# -- 7. GPT-2 blocks run on their own stay causal ----------------------------------------------


def _gpt2(attn, n_embd=32):
    torch.manual_seed(0)
    cfg = transformers.GPT2Config(
        vocab_size=64, n_positions=16, n_embd=n_embd, n_layer=3, n_head=4, attn_implementation=attn
    )
    t = transformers.GPT2LMHeadModel(cfg).eval()
    assert t.config._attn_implementation == attn
    return t


# -- 9. residual-mode profiles ----------------------------------------------------------------


def test_a_residual_only_profile_fails_with_a_clear_error():
    t = _gpt2("sdpa")
    prof = profile(t, _batches(vocab=64), mode="residual", rank_tol=0.5, n_calib_batches=2)
    with pytest.raises(ValueError, match="mode='branch'"):
        build_student(t, prof)


def test_gpt2_attention_keeps_whole_heads_under_a_variance_ranked_residual():
    from substill.api import TeacherProfile
    from substill.builders import gpt2_residual_basis

    t = _gpt2("sdpa", n_embd=128)  # 4 heads of 32
    calib = _batches(vocab=64)
    branch = profile(t, calib, rank_tol=0.5, n_calib_batches=2)
    resid = profile(t, calib, mode="residual", rank_tol=0.5, n_calib_batches=2)
    prof = TeacherProfile(branches=branch.branches + resid.branches)
    for b in resid.branches:
        b.behavioral_rank = 64
    s = build_student(t, prof)
    assert (s.config.n_embd, s.config.n_head) == (64, 2)
    V_r = gpt2_residual_basis(t, s, prof)
    assert not torch.equal(V_r, torch.eye(128)[:, :64])  # channels ranked by variance
    W = t.transformer.h[0].attn.c_attn.weight  # Conv1D: (in 128, out q|k|v)
    q = s.transformer.h[0].attn.c_attn.weight[:, :64]
    torch.testing.assert_close(q, V_r.T @ W[:, :64])  # teacher heads 0 and 1, whole


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
def test_gpt2_block_parts_reproduce_the_teacher_s_own_blocks(attn):
    from substill.compression.seq_absorb import _gpt2_block_parts

    t = _gpt2(attn)
    ids = torch.randint(0, 64, (2, 10))
    with torch.no_grad():
        hs = t(input_ids=ids, output_hidden_states=True).hidden_states
        for i, block in enumerate(t.transformer.h[:-1]):  # hs[-1] is after ln_f
            torch.testing.assert_close(_gpt2_block_parts(block, hs[i])[1], hs[i + 1])


def test_closed_form_absorb_is_the_same_for_an_eager_teacher():
    from substill.compression.seq_absorb import SeqAbsorbConfig, closed_form_absorb_gpt2

    eager, sdpa = _gpt2("eager"), _gpt2("sdpa")
    sdpa.load_state_dict(eager.state_dict())
    torch.manual_seed(2)
    calib = [{"input_ids": torch.randint(0, 64, (4, 12))} for _ in range(4)]
    cfg = SeqAbsorbConfig(k=16, inner=64, verbose=False)
    s_eager, _ = closed_form_absorb_gpt2(eager, calib, cfg, device="cpu")
    s_sdpa, _ = closed_form_absorb_gpt2(sdpa, calib, cfg, device="cpu")
    ids = calib[0]["input_ids"]
    with torch.no_grad():
        a, b = s_eager(input_ids=ids).logits, s_sdpa(input_ids=ids).logits
    torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("family", ["gemma", "gemma2"])
def test_gamma_fold_llama_refuses_norms_it_cannot_fold(family):
    """Gemma's RMSNorm scales by 1 + weight, and Gemma2's post-attention norm doesn't feed the
    MLP; folding either would change the teacher, so the fold refuses before copying."""
    from substill.compression.llama_absorb import gamma_fold_llama

    cls = {"gemma": "Gemma", "gemma2": "Gemma2"}[family]
    if not hasattr(transformers, f"{cls}Config"):
        pytest.skip(f"this transformers has no {cls}")
    cfg = getattr(transformers, f"{cls}Config")(
        vocab_size=61,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    teacher = getattr(transformers, f"{cls}ForCausalLM")(cfg)
    with pytest.raises(NotImplementedError):
        gamma_fold_llama(teacher)


def test_seq_absorb_rmsnorm_does_not_overflow_in_half_precision():
    from substill.compression.seq_absorb import RMSNorm

    norm = RMSNorm(8).half()
    x = torch.full((2, 8), 300.0, dtype=torch.float16)
    out = norm(x)
    assert torch.isfinite(out).all() and torch.allclose(out.float(), torch.ones(2, 8), atol=1e-2)
    y = torch.randn(3, 8)
    ref = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-5)
    assert torch.equal(RMSNorm(8)(y), ref)  # float32 is unchanged


def test_hooked_grams_stay_full_precision_under_autocast():
    """Calibration often runs under autocast; the second moments hooks record must not drop to
    bfloat16 inside it."""
    from substill.compression.llama_absorb import llama_norm_input_second_moments
    from substill.profiling.gqa_basis import GQAConfig, joint_group_covariance

    torch.manual_seed(0)
    cfg_t = transformers.LlamaConfig(
        vocab_size=50,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    teacher = transformers.LlamaForCausalLM(cfg_t).eval()
    batches = [{"input_ids": torch.randint(0, 50, (2, 16))} for _ in range(2)]
    ref = llama_norm_input_second_moments(teacher, batches, device="cpu")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        got = llama_norm_input_second_moments(teacher, batches, device="cpu")
    # Autocast changes the activations after the first layer; the first norm reads the
    # embedding output, which it doesn't, so only the product's precision can move it.
    assert ((got[0] - ref[0]).abs().max() / ref[0].abs().max()) < 1e-5

    cfg = GQAConfig(num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    q, k, v = torch.randn(3, 5, 32), torch.randn(3, 5, 16), torch.randn(3, 5, 16)
    exact = joint_group_covariance(q.double(), k.double(), v.double(), cfg)
    half = joint_group_covariance(q.bfloat16(), k.bfloat16(), v.bfloat16(), cfg)
    assert half.dtype == torch.float32  # bfloat16 activations, float32 sums
    assert ((half.double() - exact).abs().max() / exact.abs().max()) < 1e-2

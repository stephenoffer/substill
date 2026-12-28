"""Regression tests for the defects found by the d932a612 engineering review.

Each test names the review's finding (B01-B47). Every test fails on the reviewed revision (a
few parametrized cases are controls that pass on both) and pins the corrected contract: budgets
that are met exactly, masks that never revive a weight, padding that never counts, failures that
leave no half-done state, and replays that match the model.
"""

from __future__ import annotations

import copy
import math
import warnings
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import substill as ss
from substill.compression.allocation import OutputSensitivity, layer_sparsities
from substill.compression.gradual import GradualPruner, keep_most_active
from substill.compression.weight_prune import kept_per_row, prune_refit, prune_weights
from substill.util.batches import labels_of, next_token_mask
from substill.util.device import eval_mode

# transformers is the optional ``llm`` extra; the suite skips without it, as every file does.
transformers = pytest.importorskip("transformers")
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(17)


def llama(**kw):
    opts = {
        "vocab_size": 67,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "tie_word_embeddings": True,
        "max_position_embeddings": 64,
        "use_cache": False,
    }
    opts.update(kw)
    return LlamaForCausalLM(LlamaConfig(**opts)).eval()


def ids(B=2, T=8):
    return torch.randint(1, 66, (B, T))


def prepared(**kw):
    m = llama()
    return ss.LearnedRestriction(m, ss.LRDConfig.for_ratio(m, 0.5, **kw)).prepare([ids()])


# -- losses (B15, B16) ---------------------------------------------------------------------


@pytest.mark.parametrize("loss", [ss.forward_kl, ss.reverse_kl, ss.skew_kl])
def test_b15_half_precision_copy_of_a_distribution_scores_zero(loss):
    t = (torch.randn(1, 16, 2048) * 3).bfloat16()
    assert abs(loss(t.float(), t).item()) < 1e-6


def test_b16_empty_mask_gives_a_connected_zero_in_half_precision():
    x = torch.ones(1, 4, 8, dtype=torch.float16, requires_grad=True)
    kd = ss.forward_kl(x, torch.zeros(1, 4, 8, dtype=torch.float16), mask=torch.zeros(1, 4))
    kd.backward()
    assert kd.item() == 0 and torch.isfinite(x.grad).all()


def test_b16_a_loss_over_no_positions_is_rejected():
    with pytest.raises(ValueError):
        ss.forward_kl(torch.zeros(1, 0, 5), torch.zeros(1, 0, 5))


# -- learned restriction lifecycle (B17-B24) ----------------------------------------------


def test_b17_a_batch_with_nothing_to_predict_fails_before_any_update():
    lrd = prepared(steps=2)
    V = lrd.restricted.V.detach().clone()
    with pytest.raises(ValueError, match="adjacent real"):
        lrd.fit([ids(), torch.tensor([[3]])])
    assert lrd.history == [] and torch.equal(lrd.restricted.V, V)


def test_b17_out_of_vocabulary_ids_fail_before_any_update():
    lrd = prepared(steps=2)
    with pytest.raises(ValueError, match="vocabulary"):
        lrd.fit([ids(), torch.tensor([[60, 91]])])
    assert lrd.history == []


def test_b18_calibration_without_a_real_token_is_rejected():
    m = llama()
    x = ids()
    lrd = ss.LearnedRestriction(m, ss.LRDConfig.for_ratio(m, 0.5, steps=1))
    with pytest.raises(ValueError, match="no real tokens"):
        lrd.prepare([{"input_ids": x, "attention_mask": torch.zeros_like(x)}])


def test_b19_a_failure_mid_fit_leaves_no_cache_or_pending_gradient(monkeypatch):
    import substill.lrd as lrd_mod

    real, calls = lrd_mod.kd_loss("forward_kl"), []

    def flaky(*a, **kw):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("injected")
        return real(*a, **kw)

    monkeypatch.setattr(lrd_mod, "kd_loss", lambda name: flaky)
    lrd = prepared(steps=3, v_every=4, shuffle=False)
    with pytest.raises(RuntimeError, match="injected"):
        lrd.fit([ids(), ids()])
    rm = lrd.restricted
    assert rm._cache is None and rm._head is None
    assert all(p.grad is None for p in rm.parameters())
    assert [r["step"] for r in lrd.history] == [0]  # this call's completed steps only


def test_b20_a_wider_ffn_than_the_teacher_is_rejected_up_front():
    cfg = ss.LRDConfig(hidden=16, intermediate=80, n_head=2, n_kv=1, steps=0)
    with pytest.raises(ValueError, match="intermediate"):
        ss.LearnedRestriction(llama(), cfg)


def test_b21_a_bias_in_a_later_layer_is_rejected():
    m = llama()
    m.model.layers[1].mlp.down_proj.bias = nn.Parameter(torch.ones(32))
    with pytest.raises(NotImplementedError):
        ss.LRDConfig.for_ratio(m, 0.5)


def test_b22_loading_a_residual_refreshes_the_cached_restriction():
    lrd = prepared(steps=0)
    rm = lrd.restricted.eval()
    student = lrd.fold()
    rm.cache_restriction()
    rm.load_student_residual(student, -rm.V.detach())
    x = ids()
    assert rm._cache is not None  # still cached, now at the new V
    torch.testing.assert_close(rm(x).logits, student(x).logits, atol=2e-5, rtol=2e-5)


def test_b23_the_sampler_never_reads_past_its_cap():
    from substill.lrd import _cycle_batches

    it = iter([torch.tensor([[x, x]]) for x in range(4)])
    with pytest.warns(RuntimeWarning, match="buffer_cap"):
        list(_cycle_batches(it, 1, "cpu", buffer_cap=2))
    assert next(it)[0, 0].item() == 2
    with warnings.catch_warnings():  # a list of exactly the cap is known to be complete
        warnings.simplefilter("error")
        list(_cycle_batches([torch.tensor([[1, 2]])] * 2, 1, "cpu", buffer_cap=2))


def test_b24_a_zero_step_fit_reads_no_training_data():
    def data():
        raise AssertionError("read")
        yield

    assert prepared(steps=0).fit(data()).history == []


# -- gradual pruning (B03-B07) ------------------------------------------------------------


def train(lin, pruner, steps, optimizer=None):
    for _ in range(steps):
        if optimizer is not None:
            optimizer.zero_grad()
        lin(torch.ones(1, lin.in_features)).sum().backward()
        if optimizer is not None:
            optimizer.step()
        pruner.step(optimizer)


@pytest.mark.parametrize(("steps", "every"), [(50, 100), (10, 3), (1, 1), (7, 2)])
def test_b03_the_end_of_the_ramp_always_cuts_to_target(steps, every):
    lin = nn.Linear(20, 2, bias=False)
    with GradualPruner([lin], 0.7, steps=steps, ramp=1.0, every=every) as p:
        train(lin, p, steps)
    assert int((lin.weight == 0).sum()) == 28 and p.log[-1]["step"] == steps


def test_b03_the_standard_schedule_is_unchanged():
    lin = nn.Linear(20, 2, bias=False)
    with GradualPruner([lin], 0.7, steps=3000) as p:
        for _ in range(3000):
            p.step()
    assert [e["step"] for e in p.log] == list(range(100, 1801, 100))


def test_b04_keep_most_active_never_revives_and_meets_the_count():
    mask = torch.zeros(2, 10, dtype=torch.bool)
    mask[0, :2] = True
    mask[1] = True
    new = keep_most_active(mask, torch.rand(2, 10), keep=5)
    assert not (new & ~mask).any()
    assert new.sum(1).tolist() == [2, 8]


def test_b04_keep_most_active_property():
    for _ in range(200):
        rows, cols = torch.randint(1, 6, (2,)).tolist()
        mask = torch.rand(rows, cols) < torch.rand(1)
        keep = int(torch.randint(1, cols + 1, ()))
        new = keep_most_active(mask, torch.rand(rows, cols), keep)
        live = mask.sum(1)
        assert not (new & ~mask).any()
        assert int(new.sum()) == min(keep * rows, int(live.sum()))
        assert (new.sum(1) <= live).all()


def test_b04_an_uneven_start_never_regrows_under_adamw():
    lin = nn.Linear(10, 2, bias=False)
    with torch.no_grad():
        lin.weight[0, :8] = 0
    dead = lin.weight.detach() == 0
    opt = torch.optim.AdamW(lin.parameters(), lr=0.01)
    with GradualPruner([lin], 0.5, steps=2, every=1) as p:
        train(lin, p, 2, opt)
    assert not lin.weight[dead].any()


def test_b05_stale_momentum_cannot_move_a_cut_weight():
    lin = nn.Linear(8, 1, bias=False)
    opt = torch.optim.AdamW(lin.parameters())
    lin(torch.ones(1, 8)).sum().backward()
    opt.step()
    with torch.no_grad():
        lin.weight[0, 0] = 0
    with GradualPruner([lin], 0.5, steps=200, every=10) as p:
        train(lin, p, 3, opt)
        assert lin.weight[0, 0].item() == 0
        assert opt.state[lin.weight]["exp_avg"][0, 0].item() == 0


def test_b06_without_the_optimizer_cut_weights_still_stay_zero():
    lin = nn.Linear(8, 1, bias=False)
    opt = torch.optim.AdamW(lin.parameters())
    with GradualPruner([lin], 0.5, steps=4, ramp=0.5, every=1) as p:
        for _ in range(4):
            opt.zero_grad()
            lin(torch.ones(1, 8)).sum().backward()
            opt.step()
            p.step()
        assert not lin.weight[~p.masks[0]].any()


@pytest.mark.parametrize("bad", ["frozen", "shared", "steps", "ramp"])
def test_b07_a_rejected_pruner_leaves_no_hooks(bad):
    a, b = nn.Linear(8, 2), nn.Linear(8, 2)
    layers, kw = [a, b], {"steps": 10}
    if bad == "frozen":
        b.requires_grad_(False)
    elif bad == "shared":
        layers = [a, a]
    elif bad == "steps":
        kw["steps"] = 0
    else:
        kw["ramp"] = 0.0
    with pytest.raises(ValueError):
        GradualPruner(layers, 0.5, **kw)
    for m in (a, b):
        assert not m._forward_pre_hooks and not m.weight._backward_hooks


# -- budgets (B01, B02, B08-B10, B45) -----------------------------------------------------


def share(sp, sal):
    return sum(f * s.numel() for f, s in zip(sp, sal, strict=True)) / sum(s.numel() for s in sal)


def test_b01_tied_saliencies_still_meet_the_target():
    sal = [torch.ones(10, 10), torch.ones(20, 10)]
    assert share(layer_sparsities(sal, target=0.7), sal) == pytest.approx(0.7, abs=1e-12)


def test_b01_the_target_is_met_exactly_on_random_layers():
    for seed in range(50):
        g = torch.Generator().manual_seed(seed)
        sal = [
            torch.rand(int(torch.randint(2, 20, (), generator=g)), 16, generator=g).round(
                decimals=1
            )
            for _ in range(4)
        ]
        target = float(torch.rand((), generator=g)) * 0.8
        sp = layer_sparsities(sal, target=target, spread=0.2)
        assert share(sp, sal) == pytest.approx(target, abs=1e-9)
        assert all(abs(f - target) <= 0.2 + 1e-12 for f in sp)


def test_b02_every_layer_keeps_a_weight_per_row_and_feeds_the_pruner():
    sp = layer_sparsities([torch.zeros(10, 100), torch.ones(10, 100)], target=0.95)
    assert all(0 <= f <= 0.99 for f in sp)
    GradualPruner([nn.Linear(100, 10), nn.Linear(100, 10)], sp, 100).remove()


def test_b02_an_infeasible_target_is_reported():
    with pytest.raises(ValueError):
        layer_sparsities([torch.rand(4, 2), torch.rand(4, 2)], target=0.9, spread=0.5)


def test_b08_n_m_groups_never_straddle_a_block():
    w = torch.arange(1, 133).float().view(1, 132)
    v = prune_weights(w, torch.eye(132), n=1, m=3)
    assert (v.reshape(-1, 3).count_nonzero(dim=1) == 1).all()


@pytest.mark.parametrize("block", [128, 100, 7, 1024])
def test_b09_each_row_loses_exactly_its_count_for_any_block(block):
    w = torch.randn(3, 1024)
    v = prune_refit(w, torch.eye(1024), 0.7, block=block)
    # The count is the one rule one-shot and gradual pruning share: 307.2 kept rounds to 307.
    assert ((v == 0).sum(1) == 1024 - kept_per_row(0.7, 1024)).all()


def test_b10_zero_budget_is_a_no_op_and_dead_inputs_are_cut_first():
    w = torch.tensor([[1.0, 2.0, 3.0]])
    gram = torch.diag(torch.tensor([1.0, 0.0, 1.0]))
    assert torch.equal(prune_weights(w, gram, sparsity=0.0), w)
    # One cut per row: the input that never fired goes, and nothing else moves.
    torch.testing.assert_close(prune_weights(w, gram, sparsity=0.34), torch.tensor([[1.0, 0, 3]]))


def test_b45_a_mask_leaves_padding_out_of_both_statistics():
    m = nn.Linear(1, 1, bias=False)
    with OutputSensitivity([m]) as rec:
        rec.mask = torch.tensor([[True, False]])
        m(torch.tensor([[[1.0], [100.0]]])).sum().backward()
    assert rec.input_energy(0).item() == 1 and rec.count[0] == 1


# -- MLP surgery (B11-B14) ----------------------------------------------------------------


def mlp():
    m = nn.Module()
    m.fc1, m.fc2 = nn.Linear(3, 4), nn.Linear(4, 2)
    return m.eval().requires_grad_(False)


def test_b11_units_that_never_fired_keep_their_columns():
    w = torch.arange(1, 9).float().view(2, 4)
    units = torch.tensor([0, 2])
    assert torch.equal(ss.refit_writer(torch.zeros(4, 4), w, units), w[:, units])


@pytest.mark.parametrize("units", [[], [0, 0], [-1, 0], [0, 4], [0.0, 1.0]])
def test_b12_invalid_unit_selections_are_rejected(units):
    dtype = torch.float32 if units and isinstance(units[0], float) else torch.long
    with pytest.raises(ValueError):
        ss.narrow_mlp(mlp(), torch.tensor(units, dtype=dtype))


def test_b13_narrowing_keeps_modes_and_trainability():
    m = mlp()
    m.fc1.bias.requires_grad_(True)
    ss.narrow_mlp(m, torch.tensor([0, 2]))
    assert not any(s.training for s in m.modules())
    assert m.fc1.bias.requires_grad and not m.fc1.weight.requires_grad
    assert not m.fc2.weight.requires_grad


def test_b14_a_malformed_mlp_is_left_untouched():
    m = nn.Module()
    m.gate_proj, m.up_proj, m.down_proj = nn.Linear(3, 4), nn.Linear(3, 2), nn.Linear(4, 2)
    before = dict(m.named_children())
    with pytest.raises(ValueError, match="up_proj"):
        ss.narrow_mlp(m, torch.tensor([1, 3]))
    assert dict(m.named_children()) == before


# -- modes, rollouts, legacy training and evaluation (B25-B30, B42) ------------------------


def test_b25_eval_mode_restores_each_submodule():
    m = nn.Sequential(nn.Dropout(), nn.Linear(2, 2)).train()
    m[0].eval()
    with eval_mode(m):
        assert not any(s.training for s in m.modules())
    assert m.training and not m[0].training and m[1].training


def test_b26_rollout_mask_keeps_the_prompt_mask_and_the_first_eos():
    class Generator(nn.Module):
        config = SimpleNamespace(vocab_size=9, eos_token_id=2, pad_token_id=2)

        def generate(self, *args, **kwargs):
            self.sampled_in_training = self.training
            return SimpleNamespace(sequences=torch.tensor([[2, 3, 4, 5, 2, 2]]))

    student = Generator().train()
    out = ss.generate_rollouts(
        student, torch.tensor([[2, 3, 4]]), prompt_mask=torch.tensor([[0, 1, 1]])
    )
    assert out.attention_mask.tolist() == [[0, 1, 1, 1, 1, 0]]
    assert not student.sampled_in_training and student.training  # sampled in eval, then restored


class Fixed(nn.Module):
    """Uniform logits over 5 classes, except a loud wrong guess at every padding id 0."""

    def __init__(self, poisoned=True):
        super().__init__()
        self.poisoned = poisoned

    def forward(self, input_ids, **kw):
        z = torch.zeros(*input_ids.shape, 5)
        if self.poisoned:
            z[input_ids == 0] = torch.tensor([40.0, 0.0, 0.0, 0.0, 0.0])
        return z


def test_b27_left_padding_does_not_change_perplexity():
    from substill.training.distill import _eval_ppl

    x = torch.tensor([[0, 0, 2, 3]])
    for b in ({"input_ids": x, "attention_mask": x.ne(0)}, (x, x.ne(0))):
        assert _eval_ppl(Fixed(), [b], "cpu") == pytest.approx(5.0)


def test_b28_tuple_and_mapping_batches_score_the_same_kl():
    from substill.training.distill import _eval_kl

    x = torch.tensor([[2, 3, 0, 0]])
    a, b = Fixed(False), Fixed()
    tup = _eval_kl(a, b, [(x, x.ne(0))], "cpu")
    assert tup == pytest.approx(
        _eval_kl(a, b, [{"input_ids": x, "attention_mask": x.ne(0)}], "cpu")
    )
    assert tup == pytest.approx(0.0)


def test_b29_a_batch_with_no_target_does_not_poison_perplexity():
    from substill.training.distill import _eval_ppl

    v = _eval_ppl(Fixed(), [torch.tensor([[1]]), torch.tensor([[1, 2]])], "cpu")
    assert v == pytest.approx(5.0)


def test_b30_training_kd_masks_tuple_batches():
    from substill.training.distill import _step_losses

    x = torch.tensor([[2, 3, 0, 0]])

    def kd(batch):
        return _step_losses(
            Fixed(False),
            Fixed(),
            batch,
            ss.TeacherProfile([]),
            lambda *a, **kw: torch.tensor(0.0),
            0.0,
            "forward_kl",
            1.0,
            "cpu",
        )[2].item()

    assert kd((x, x.ne(0))) == pytest.approx(kd({"input_ids": x, "attention_mask": x.ne(0)}))
    assert kd((x, x.ne(0))) == pytest.approx(0.0)


def test_the_next_token_helpers_drop_predictions_made_from_padding():
    x = torch.tensor([[0, 0, 2, 3]])
    batch = {"input_ids": x, "attention_mask": x.ne(0)}
    assert labels_of(batch).tolist() == [[-100, -100, -100, 3]]
    assert next_token_mask(batch).tolist() == [[False, False, True]]


def test_b42_a_partial_accumulation_group_is_applied_and_cleared():
    t = llama()
    before = copy.deepcopy(t.state_dict())
    out = ss.correct_teacher(t, [ids()], steps=1, grad_accum=2, lr=1e-3)
    assert out["steps"] == 1 and all(p.grad is None for p in t.parameters())
    assert any(not torch.equal(w, before[k]) for k, w in t.state_dict().items())


# -- profiling (B31-B33, B36, B43, B44) ---------------------------------------------------


def input_branch_profile():
    m = nn.Sequential(nn.Linear(4, 3, bias=False))
    spec = ss.BranchSpec("edge", "0", "ffn.down", hook_point="input")
    return m, ss.profile(m, [torch.randn(2, 5, 4)], branches=[spec], token_weighting="uniform")


def test_b31_an_input_branch_is_profiled_and_captured_on_its_input():
    m, prof = input_branch_profile()
    assert prof.branches[0].channels == 4 and prof.branches[0].hook_point == "input"
    with ss.capture(m, prof) as hidden:
        m(torch.randn(2, 5, 4))
    assert hidden["edge"].shape[-1] == 4


def test_b31_hook_point_survives_save_and_load(tmp_path):
    _, prof = input_branch_profile()
    prof.save(tmp_path / "p.pt")
    assert ss.TeacherProfile.load(tmp_path / "p.pt").branches[0].hook_point == "input"


def test_b32_a_bad_branch_leaves_no_hooks():
    from substill.profiling.activation_capture import BranchHiddenCapture

    m = nn.Sequential(nn.Linear(4, 3, bias=False))
    specs = [ss.BranchSpec("edge", "0", "ffn.down"), ss.BranchSpec("bad", "missing", "ffn.up")]
    with pytest.raises(AttributeError):
        ss.profile(m, [torch.randn(2, 5, 4)], branches=specs)
    with pytest.raises(AttributeError), BranchHiddenCapture(m, specs):
        pass
    assert not m[0]._forward_hooks


def test_b33_padding_is_not_profiled():
    x = torch.tensor([[1, 2, 3, 0, 0]])
    prof = ss.profile(
        llama(),
        [{"input_ids": x, "attention_mask": x.ne(0)}],
        branches=[ss.BranchSpec("q", "model.layers.0.self_attn.q_proj", "attn.q")],
    )
    assert prof.branches[0].calibration_meta["n_samples"] == 3


def test_b36_a_narrower_gpt2_student_captures_its_own_qkv():
    def gpt2(width):
        cfg = transformers.GPT2Config(n_embd=width, n_head=2, n_layer=1, vocab_size=67)
        return transformers.GPT2LMHeadModel(cfg).eval()

    x = ids()
    prof = ss.profile(gpt2(32), [x], token_weighting="uniform")
    student = gpt2(16)
    with ss.capture(student, prof) as hidden:
        student(x)
    assert [hidden[f"transformer.h.0.attn.{q}"].shape[-1] for q in "qkv"] == [16] * 3


def test_b43_bisection_finds_the_smallest_rank_on_a_monotone_curve(monkeypatch):
    from substill.profiling import behavioral_rank as br

    curve = [0.013, 0.0129, 0.0128, 0.0127, 0.008, 0.007, 0.006, 0.005]
    monkeypatch.setattr(br, "_score_rank", lambda m, s, b, k, *a: curve[k - 1])
    k, _ = br.choose_behavioral_rank(
        nn.Sequential(nn.Identity()),
        ss.BranchSpec("a", "0", "ffn.up"),
        torch.eye(8),
        [torch.ones(1, 1, 8)],
        tol=0.01,
    )
    assert k == 5


@pytest.mark.parametrize("scale", [1e-14, 1.0, 1e12])
def test_b44_variance_rank_does_not_depend_on_scale(scale):
    from substill.api import _variance_rank

    spectrum = torch.tensor([4.0, 3.0, 2.0, 1.0]) * scale
    assert _variance_rank(spectrum, 0.95) == 4
    assert _variance_rank(spectrum, 0.65) == 2
    assert _variance_rank(torch.zeros(4), 0.95) == 1


# -- rank gates, quantization, legacy builders (B34, B35, B37, B38) ------------------------


def test_b34_hardened_rank_is_what_the_fold_keeps():
    from substill.compression.factored_linear import GatedFactoredLinear, TeacherFactoredLinear

    edge = GatedFactoredLinear(TeacherFactoredLinear(torch.eye(4), torch.eye(4), torch.eye(4)))
    for alpha in (-10.0, 10.0):
        with torch.no_grad():
            edge.gate.alpha.fill_(alpha)
        kept = int(edge.fold().weight.ne(0).any(dim=0).sum())
        assert kept == edge.gate.harden()


def test_b35_a_bare_linear_cannot_be_quantized_in_place():
    with pytest.raises(ValueError, match="wrap it"):
        ss.quantize_student(nn.Linear(5, 4), scheme="minmax")
    assert ss.quantize_student(nn.Sequential(nn.Linear(5, 4)), scheme="minmax").replaced == 1


def test_b37_a_full_width_gqa_student_is_the_teacher():
    from substill.builders import _build_llama

    t = llama()
    with torch.no_grad():  # trained norm gains: a rotated residual would not survive these
        for name, p in t.named_parameters():
            if "norm" in name:
                p.uniform_(0.5, 1.5)
    x = ids()
    prof = ss.profile(t, [x], token_weighting="uniform")
    s = _build_llama(t, prof, ss.StudentConfig(32, 64, 4, 2, 2), True).eval()
    torch.testing.assert_close(s(x).logits, t(x).logits, rtol=1e-5, atol=1e-5)


def test_b38_swiglu_gate_up_and_down_keep_the_same_units():
    from substill.builders import llama_absorb_targets

    t = llama()
    prof = ss.profile(t, [ids()], token_weighting="uniform")
    targets = llama_absorb_targets(t, llama(intermediate_size=32), prof)
    bases = {name: (v_in, v_out) for name, _, _, v_in, v_out in targets}
    gate = bases["model.layers.0.mlp.gate_proj"][1]
    assert torch.equal(gate, bases["model.layers.0.mlp.up_proj"][1])
    assert torch.equal(gate, bases["model.layers.0.mlp.down_proj"][0])


def test_channel_selection_without_signal_is_still_a_selection():
    from substill.builders import _channel_select_basis

    branch = SimpleNamespace(
        name="b",
        principal_components=torch.linalg.qr(torch.randn(6, 6)).Q,
        eigenvalues=torch.ones(6),
    )
    E = _channel_select_basis(SimpleNamespace(branches=[branch]), "b", 3)
    assert torch.equal(E, torch.eye(6)[:, :3])


# -- vision (B39, B40); torchvision is the optional ``vision`` extra -----------------------


def test_b39_an_eval_teacher_gives_an_eval_student():
    resnet = pytest.importorskip("torchvision.models.resnet")
    from substill.vision import build_resnet_student

    s, _ = build_resnet_student(nn.Sequential(resnet.Bottleneck(32, 8)).eval(), {}, width_ratio=0.5)
    assert not any(m.training for m in s.modules())
    stats = s[0].bn1.running_mean.clone()
    s(torch.randn(2, 32, 4, 4))
    assert torch.equal(stats, s[0].bn1.running_mean)


def test_b40_bf16_gated_blocks_stay_bf16():
    resnet = pytest.importorskip("torchvision.models.resnet")
    from substill.vision.gated import GatedBottleneck

    m = GatedBottleneck(resnet.Bottleneck(32, 8).bfloat16()).eval()
    assert m(torch.randn(2, 32, 4, 4).bfloat16()).dtype == torch.bfloat16


# -- evidence scripts (B41, B46, B47) -----------------------------------------------------


def test_b41_identical_constant_samples_are_not_significant():
    from scripts.analysis.lrd_stats import welch

    assert math.isnan(welch([4.0, 4.0, 4.0], [4.0, 4.0, 4.0])[2])
    assert welch([1.0, 1.0], [2.0, 2.0])[2] == 0.0
    with pytest.raises(ValueError):
        welch([1.0], [1.0, 2.0])


def outputs_by_layer(model, calib, batch):
    """Each decoder layer's output per batch from the unmodified forward: ``out[layer][b]``.

    The model runs without its KV cache, as :func:`layer_inputs` runs it.
    """
    layers = model.get_decoder().layers
    out = [[] for _ in layers]
    hooks = [
        layer.register_forward_hook(
            lambda _m, _a, y, i=i: out[i].append(y[0] if isinstance(y, tuple) else y)
        )
        for i, layer in enumerate(layers)
    ]
    try:
        for b in range(0, len(calib), batch):
            model(calib[b : b + batch], use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return out


def mixed_attention(kind):
    """A tiny Gemma 2 or 3 whose two layers alternate sliding-window and full attention."""
    config = getattr(transformers, "Gemma3TextConfig" if kind == "Gemma3" else "Gemma2Config", None)
    if config is None:  # Gemma 3 arrived in transformers 4.50; the llm extra allows 4.46
        pytest.skip(f"transformers {transformers.__version__} has no {kind}")
    return getattr(transformers, f"{kind}ForCausalLM")(
        config(
            vocab_size=67,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            sliding_window=3,
            layer_types=["sliding_attention", "full_attention"],
        )
    ).eval()


@pytest.mark.parametrize("kind", ["Gemma2", "Gemma3"])
@torch.no_grad()
def test_b46_layer_replay_matches_the_model_on_mixed_attention(kind):
    from scripts.junk.llm_weights import layer_inputs

    m = mixed_attention(kind)
    calib = ids(5, 8)  # batches of 2, 2 and a shorter last 1
    gold = outputs_by_layer(m, calib, 2)
    xs, kws = layer_inputs(m, calib, 2)
    assert len(xs) == len(kws) == 3
    for b, z in enumerate(xs):
        for i, layer in enumerate(m.get_decoder().layers):
            out = layer(z, **kws[b][i])
            z = out[0] if isinstance(out, tuple) else out
            torch.testing.assert_close(z, gold[i][b], rtol=1e-5, atol=1e-5)


def _survey(m, xs, kws):
    from scripts.junk.llm_weights import prune_model

    prune_model(m, xs, kws, 0.5, "refit")


def _topology(method):
    def run(m, xs, kws):
        from experiments.topology.run import prune_model

        prune_model(m, xs, kws, method, 0.5, None)

    return run


def _refine(m, xs, kws):
    from experiments.refine.run import prune_layers
    from scripts.junk.llm_weights import linears

    n = sum(len(linears(layer)) for layer in m.get_decoder().layers)
    prune_layers(m, xs, kws, [0.5] * n)


def _predictive(m, xs, kws):
    from experiments.predictive.run import decompose

    decompose(m, xs, kws, 0.2, 0.5, 0.5)  # its low-rank hooks stay on the model


@pytest.mark.parametrize(
    "loop",
    [_survey, _topology("substill"), _topology("dense"), _refine, _predictive],
    ids=["survey", "topology", "topology-dense", "refine", "predictive"],
)
@torch.no_grad()
def test_b46_layer_loops_propagate_with_each_layers_own_arguments(loop):
    from scripts.junk.llm_weights import layer_inputs

    m = mixed_attention("Gemma3")
    calib = ids(5, 8)
    xs, kws = layer_inputs(m, calib, 2)
    loop(m, xs, kws)
    # What a loop carries out of the last layer is what the model it changed computes.
    for b, z in enumerate(xs):
        torch.testing.assert_close(z, outputs_by_layer(m, calib, 2)[-1][b], rtol=1e-4, atol=1e-4)


@torch.no_grad()
def test_b46_a_replay_that_cannot_match_stops_before_pruning():
    from scripts.junk.llm_weights import layer_inputs

    m, calls = llama(), []

    def drift(_m, _a, out):  # a layer that depends on something the capture cannot see
        calls.append(1)
        if isinstance(out, tuple):  # older transformers (4.46) return (hidden_states, ...)
            return (out[0] + len(calls), *out[1:])
        return out + len(calls)

    m.model.layers[1].register_forward_hook(drift)
    with pytest.raises(RuntimeError, match="layer 1"):
        layer_inputs(m, ids(), 2)


def test_b47_every_original_group_keeps_its_scale():
    from experiments.quantal.run import bits_per_weight, fake_quant

    w = torch.randn(4, 256)
    w[:, ::2] = 0  # half pruned, spread over both groups of 128
    q = fake_quant(w, 4, 128)
    assert (q[:, ::2] == 0).all()  # pruned zeros stay in their group, which keeps its scale
    assert bits_per_weight(0.5, 4, 128, True) == {
        "values": 2.0,
        "scales": 0.125,
        "mask": 1.0,
        "total": 3.125,
    }

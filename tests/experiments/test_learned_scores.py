"""experiments/learned: scores start as substill's mask, the budget is exact, cut weights return."""

import copy
from types import SimpleNamespace

import torch
from torch.nn.utils import parametrize
from transformers import LlamaConfig, LlamaForCausalLM

from experiments.learned.scores import Scored, remask, run, start_scores
from scripts.junk.llm_weights import linears


def test_scored_weight_is_masked_and_its_score_gets_dl_dw_times_w():
    w = torch.tensor([[1.0, 0.0], [2.0, -3.0]])
    p = Scored(w)
    assert torch.equal(p(w), w)  # starts as the mask: everything nonzero kept
    with torch.no_grad():
        p.mask[1, 1] = False
    x = torch.tensor([1.0, 2.0])
    (p(w) @ x).sum().backward()
    assert torch.equal(p(w).detach(), torch.tensor([[1.0, 0.0], [2.0, 0.0]]))
    assert torch.equal(p.score.grad, w * x)  # dL/dW_eff = x for every row, times W


def test_remask_keeps_an_exact_share_over_all_layers():
    a, b = Scored(torch.ones(4, 5)), Scored(torch.ones(2, 5))
    with torch.no_grad():
        a.score.copy_(torch.arange(20.0).view(4, 5))
        b.score.copy_(torch.arange(10.0).view(2, 5) + 100)  # every score here beats layer a's
    remask([a, b], 0.5, exact=True)
    assert b.mask.sum() == 10 and a.mask.sum() == 5 and a.mask[3].sum() == 5


def test_training_meets_the_budget_and_moves_the_mask():
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32,
    )  # fmt: skip
    teacher = LlamaForCausalLM(cfg).eval().requires_grad_(False)
    student = copy.deepcopy(teacher).requires_grad_(True)
    lins = [lin for layer in student.get_decoder().layers for lin in linears(layer)]
    parts = [Scored(lin.weight) for lin in lins]
    for lin, p in zip(lins, parts, strict=True):
        parametrize.register_parametrization(lin, "weight", p)
    args = SimpleNamespace(
        steps=200,
        ramp=0.6,
        every=10,
        start=0.0,
        target=0.6,
        lr=1e-3,
        score_lr=0.01,
        batch=4,
        accum=2,
    )
    rows = torch.randint(0, 64, (args.steps * args.batch, 12))
    _, log = run(teacher, student, parts, rows, args)
    kept = sum(int(p.mask.sum()) for p in parts)
    assert kept == round(0.4 * sum(p.mask.numel() for p in parts))
    assert any(e["moved"] > 0 for e in log)
    assert all(not p.score.requires_grad for p in parts)


def test_start_scores_reproduce_equal_row_shares_at_the_final_budget():
    torch.manual_seed(0)
    w = torch.randn(4, 10)
    w[:, :2] = 0  # substill's cut: 8 survivors per row
    p = Scored(w, start_scores(w, torch.rand(10) + 0.1, share=0.5))
    remask([p], keep=0.4, exact=True)  # 16 of 40 weights: 4 of each row's 8 survivors
    assert p.mask.sum(1).tolist() == [4, 4, 4, 4] and not p.mask[:, :2].any()


def test_input_energy_measures_without_changing_the_model():
    from experiments.learned.scores import input_energy

    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32,
    )  # fmt: skip
    model = LlamaForCausalLM(cfg).eval()
    ids = torch.randint(0, 64, (3, 8))
    with torch.no_grad():
        before = model(ids).logits
    lins = [lin for layer in model.get_decoder().layers for lin in linears(layer)]
    seen = []
    h = lins[0].register_forward_pre_hook(lambda m, a: seen.append(a[0].detach().clone()))
    energy = input_energy(model, lins, ids, batch=3)
    h.remove()
    assert torch.allclose(energy[0], seen[0].square().reshape(-1, 16).sum(0))
    with torch.no_grad():
        assert torch.equal(model(ids).logits, before)


def test_global_scores_rank_weights_across_layers_by_estimated_loss():
    from experiments.learned.scores import global_scores

    sal = torch.tensor([[4.0, 1.0], [0.25, 16.0]])
    got = global_scores(sal)
    assert torch.allclose(got, sal.sqrt().log())
    assert got.flatten().argsort().tolist() == sal.flatten().argsort().tolist()

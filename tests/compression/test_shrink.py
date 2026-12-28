import copy

import pytest
import torch
from torch import nn

import substill
from substill import ShrunkMLPs, shrink_mlps

transformers = pytest.importorskip("transformers")


def tiny_llama(seed=0):
    torch.manual_seed(seed)
    cfg = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    return transformers.LlamaForCausalLM(cfg).eval()


def batches(n=4, seq=24, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [{"input_ids": torch.randint(0, 64, (2, seq), generator=g)} for _ in range(n)]


def by_hand(model, calib, select):
    """The guide's loop: record, choose, refit, narrow."""
    mlps = [layer.mlp for layer in model.model.layers]
    with substill.GramRecorder([m.down_proj for m in mlps]) as rec, torch.no_grad():
        for b in calib:
            model(**b)
    for m, g in zip(mlps, rec.gram, strict=True):
        w = m.down_proj.weight
        if select == "energy":
            units = substill.energy_units(g, w, 64)
            substill.narrow_mlp(m, units, writer_weight=substill.refit_writer(g, w, units))
        else:
            one_shot = {"initial": "obs", "rounds": 0} if select == "obs" else {}
            fit = substill.exchange_units(g, w, 64, **one_shot)
            substill.narrow_mlp(m, fit.units, writer_weight=fit.writer)


def same_weights(a, b):
    for (na, pa), (nb, pb) in zip(a.named_parameters(), b.named_parameters(), strict=True):
        assert na == nb and torch.equal(pa, pb), na


@pytest.mark.parametrize("select", [None, "swaps", "obs"])
def test_matches_the_guide_loop_and_reloads(tmp_path, select):
    model, calib = tiny_llama(), batches()
    expected = copy.deepcopy(model)
    report = shrink_mlps(model, calib, 0.5, select=select)
    # A language model gets the energy ranking unless told otherwise; an explicit select wins.
    assert report == ShrunkMLPs(
        "language",
        select or "energy",
        {"model.layers.0.mlp": (128, 64), "model.layers.1.mlp": (128, 64)},
        (),
    )
    by_hand(expected, calib, select or "energy")
    same_weights(model, expected)
    assert model.config.intermediate_size == 64
    model.save_pretrained(tmp_path)
    again = transformers.LlamaForCausalLM.from_pretrained(tmp_path).eval()
    ids = calib[0]["input_ids"]
    with torch.no_grad():
        torch.testing.assert_close(again(ids).logits, model(ids).logits)


def test_kind_sets_the_default_selection():
    model = tiny_llama()
    assert shrink_mlps(copy.deepcopy(model), batches(), kind="vision").select == "swaps"
    assert shrink_mlps(copy.deepcopy(model), batches(), kind="policy").select == "swaps"
    vision = nn.Sequential(nn.Conv2d(3, 8, 1), nn.Flatten(1), Block(8 * 4 * 4, 64))
    report = shrink_mlps(vision, [torch.randn(16, 3, 4, 4) for _ in range(4)], 0.5)
    assert (report.kind, report.select, report.widths) == ("vision", "swaps", {"2": (64, 32)})
    plain = nn.Sequential(Block(8, 64))  # no kind: the energy ranking
    assert shrink_mlps(plain, [torch.randn(64, 8)], 0.5).select == "energy"


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(d, h), nn.Linear(h, d)

    def forward(self, x):
        return x + self.fc2(torch.relu(self.fc1(x)))


def test_padding_is_left_out():
    model, calib = tiny_llama(), batches(seq=16)
    padded = []
    for b in calib:
        ids = b["input_ids"].clone()
        ids[:, 12:] = 7  # junk under the mask, at the end where causal attention can't see it
        mask = torch.ones_like(ids)
        mask[:, 12:] = 0
        padded.append({"input_ids": ids, "attention_mask": mask})
    trimmed = [{"input_ids": b["input_ids"][:, :12]} for b in calib]
    a, b = copy.deepcopy(model), copy.deepcopy(model)
    shrink_mlps(a, padded, 0.5)
    shrink_mlps(b, trimmed, 0.5)
    for (na, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters(), strict=True):
        torch.testing.assert_close(pa, pb, msg=na)


def test_several_passes_give_the_same_result():
    model, calib = tiny_llama(), batches()
    one, many = copy.deepcopy(model), copy.deepcopy(model)
    shrink_mlps(one, calib, 0.5)
    shrink_mlps(many, calib, 0.5, gram_gb=1e-9)  # one MLP per pass
    same_weights(one, many)


def test_unreached_mlp_is_reported_and_kept():
    model = tiny_llama()
    model.spare = copy.deepcopy(model.model.layers[0].mlp)  # never called
    report = shrink_mlps(model, batches(), 0.5)
    assert report.unseen == ("spare",) and model.spare.down_proj.in_features == 128
    assert model.config.intermediate_size == 128  # widths differ: left for the caller


def test_invalid():
    model, calib = tiny_llama(), batches()
    with pytest.raises(ValueError, match="iterator"):
        shrink_mlps(model, iter(calib))
    for kwargs, match in (
        ({"keep": 0.0}, "keep"),
        ({"select": "random"}, "select"),
        ({"kind": "audio"}, "kind"),
        ({"ridge": 0.0}, "ridge"),
    ):
        with pytest.raises(ValueError, match=match):
            shrink_mlps(model, calib, **kwargs)
    with pytest.raises(ValueError, match="no MLP"):
        shrink_mlps(nn.Linear(3, 3), [torch.randn(2, 3)])
    assert model.config.intermediate_size == 128  # nothing changed


def test_keep_everything_does_not_round_away_units():
    m = Block(8, 80)
    old = m.fc1, m.fc2
    r = shrink_mlps(m, [torch.randn(40, 8)], keep=1.0)
    assert r.widths == {}
    assert (m.fc1, m.fc2) == old


@pytest.mark.parametrize("select", ["energy", "swaps"])
def test_all_padding_does_not_choose_an_arbitrary_subset(select):
    m = Block(8, 64)
    x = torch.randn(2, 5, 8)
    batch = {"x": x, "attention_mask": torch.zeros(2, 5)}
    report = shrink_mlps(m, [batch], select=select, forward=lambda m, b: m(b["x"]))
    assert report.unseen == ("",) and not report.widths and m.fc1.out_features == 64


def test_flattened_tokens_respect_padding():
    m = Block(8, 64)
    expected = copy.deepcopy(m)
    x = torch.randn(2, 7, 8)
    x[:, 5:] *= 1000
    batch = {"x": x, "attention_mask": torch.arange(7).expand(2, -1) < 5}
    shrink_mlps(m, [batch], forward=lambda m, b: m(b["x"].flatten(0, 1)))
    shrink_mlps(expected, [x[:, :5].reshape(-1, 8)])
    # The same units, and the same refit up to rounding: BLAS may round a 14-row and a 10-row
    # product differently, while padded rows 1000x larger would change the refit entirely.
    assert torch.equal(m.fc1.weight, expected.fc1.weight)
    torch.testing.assert_close(m.fc2.weight, expected.fc2.weight, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize(
    "bad", [{"gram_gb": 0}, {"gram_gb": float("nan")}, {"ridge": float("inf")}, {"select": ""}]
)
def test_invalid_controls_fail_before_calibration(bad):
    def unexpected(model, batch):
        pytest.fail("invalid controls must fail before calibration")

    with pytest.raises(ValueError):
        shrink_mlps(Block(8, 96), [torch.randn(8, 8)], forward=unexpected, **bad)


class Glu(nn.Module):  # timm's GluMlp layout: fc1 writes both halves
    def __init__(self, d, h):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(d, 2 * h), nn.Linear(h, d)

    def forward(self, x):
        a, b = self.fc1(x).chunk(2, -1)
        return x + self.fc2(a * torch.sigmoid(b))


class Normed(nn.Module):  # a norm sized to the width between the two projections
    def __init__(self, d, h):
        super().__init__()
        self.fc1, self.norm, self.fc2 = nn.Linear(d, h), nn.LayerNorm(h), nn.Linear(h, d)

    def forward(self, x):
        return x + self.fc2(self.norm(torch.relu(self.fc1(x))))


def test_layouts_it_cannot_narrow_are_skipped_not_broken():
    model = nn.Sequential(Block(8, 64), Glu(8, 64), Normed(8, 64))
    x = torch.randn(32, 8)
    with pytest.warns(UserWarning, match="left 2 MLP-like modules"):
        report = shrink_mlps(model, [x], 0.5)
    assert report.widths == {"0": (64, 32)} and report.skipped == ("1", "2")
    assert model[1].fc2.in_features == 64 and model[2].fc2.in_features == 64
    model(x)  # still runs


def test_warns_when_the_config_cannot_follow():
    model = Block(8, 64)
    model.config = type("Config", (), {"ffn_dim": 64})()  # OPT keeps the width elsewhere
    with pytest.warns(UserWarning, match="intermediate_size"):
        shrink_mlps(model, [torch.randn(32, 8)], 0.5)


def test_grams_in_full_precision_and_settings_restored():
    torch.set_float32_matmul_precision("high")
    try:
        layer = nn.Linear(5, 2)
        x = torch.randn(27, 5, generator=torch.Generator().manual_seed(3))
        with substill.GramRecorder([layer]) as rec:
            layer(x)
        assert torch.get_float32_matmul_precision() == "high"
        torch.testing.assert_close(rec.gram[0], (x.T @ x).double())
    finally:
        torch.set_float32_matmul_precision("highest")

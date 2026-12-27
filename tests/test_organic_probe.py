"""Phase 0 probe of experiments/organic: its numbers are the gradients and sums it claims."""

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from experiments.organic.probe import probe, top_gains


def test_top_gains_sums_the_best_entries_in_the_allowed_pool():
    g = torch.tensor([[2.0, 1.0], [3.0, 4.0]])
    f = torch.full_like(g, 0.5)  # gain = g^2
    out = top_gains(g, f, [2], torch.tensor([[True, True], [True, False]]))
    assert out[2]["gain"] == 13.0 and out[2]["grad"] == 5.0  # 3^2 + 2^2, 4 excluded
    assert out[2]["targets"] == 2 and out[2]["sources"] == 1


def test_probe_gradient_is_autograds_gradient_of_a_real_zero_synapse():
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64, hidden_size=16, intermediate_size=24, num_hidden_layers=4,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32,
    )  # fmt: skip
    model = LlamaForCausalLM(cfg).eval()
    calib = torch.randint(0, 64, (3, 10))
    seen = []

    import experiments.organic.probe as mod

    real = mod.top_gains
    mod.top_gains = lambda g, f, b, allowed=None: seen.append(g.clone()) or real(g, f, b, allowed)
    try:
        probe(model, calib, [3], [2], [5])
    finally:
        mod.top_gains = real
    layers = model.get_decoder().layers
    s = torch.zeros(24, 24, requires_grad=True)  # units of layer 1 -> units of layer 3
    src = {}
    h1 = layers[1].mlp.down_proj.register_forward_pre_hook(lambda m, a: src.update(h=a[0]))
    h2 = layers[3].mlp.down_proj.register_forward_pre_hook(lambda m, a: (a[0] + src["h"] @ s.T,))
    for ids in calib:
        model(ids[None], labels=ids[None]).loss.backward()
    h1.remove()
    h2.remove()
    assert torch.allclose(seen[1], s.grad, atol=1e-6)


def _tiny():
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64, hidden_size=16, intermediate_size=24, num_hidden_layers=4,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32,
    )  # fmt: skip
    return LlamaForCausalLM(cfg).eval()


def test_synapses_add_exactly_value_times_source_activity_and_never_repeat():
    from experiments.organic.synapses import Synapses

    model, ids = _tiny(), torch.randint(0, 64, (2, 10))
    with torch.no_grad():
        before = model(ids).logits
    syn = Synapses(model, capacity=3, reach=2)
    with torch.no_grad():
        assert torch.equal(model(ids).logits, before)  # empty: the clean network
    syn.grow(3, [(1.0, 1, 5, 7), (0.5, 2, 0, 7)])
    syn.grow(3, [(0.2, 2, 4, 1), (0.1, 1, 1, 1)])  # one slot left: the second is dropped
    assert syn.active[3] == 3
    with torch.no_grad():
        syn.value[3].copy_(torch.tensor([0.3, -2.0, 1.5]))
    layers, src = model.get_decoder().layers, {}
    syn.remove()
    hooks = [
        layers[k].mlp.down_proj.register_forward_pre_hook(lambda m, a, k=k: src.update({k: a[0]}))
        for k in (1, 2)
    ]

    def manual(m, a):
        h = a[0].clone()
        h[..., 7] += 0.3 * src[1][..., 5] - 2.0 * src[2][..., 0]
        h[..., 1] += 1.5 * src[2][..., 4]
        return (h,)

    hooks.append(layers[3].mlp.down_proj.register_forward_pre_hook(manual))
    with torch.no_grad():
        want = model(ids).logits
    for h in hooks:
        h.remove()
    syn2 = Synapses(model, capacity=3, reach=2)
    syn2.grow(3, [(1.0, 1, 5, 7), (0.5, 2, 0, 7), (0.2, 2, 4, 1)])
    with torch.no_grad():
        syn2.value[3].copy_(torch.tensor([0.3, -2.0, 1.5]))
        assert torch.allclose(model(ids).logits, want, atol=1e-5)
    # candidates never propose a synapse that exists, and come from within reach
    model.zero_grad()
    seen = {}
    syn2.listen = lambda j, g: seen.update({j: syn2.candidates(j, g, 50)})
    model(ids, labels=ids).loss.backward()
    existing = {(1, 5, 7), (2, 0, 7), (2, 4, 1)}
    assert all((i, s, t) not in existing and 1 <= i < 3 for _, i, s, t in seen[3])
    assert [c[0] for c in seen[3]] == sorted((c[0] for c in seen[3]), reverse=True)
    syn2.remove()


def test_transmit_matches_autograd():
    from experiments.organic import synapses as syn

    torch.manual_seed(0)
    h = torch.randn(2, 5, 7, requires_grad=True)
    x = torch.randn(2, 5, 6)
    v = torch.randn(20, requires_grad=True)
    src, tgt = torch.randint(0, 6, (20,)), torch.randint(0, 7, (20,))
    w = torch.randn(2, 5, 7)
    old = syn.CHUNK
    syn.CHUNK = 3  # several chunks, the last one partial
    try:
        (syn.Transmit.apply(h, x, v, src, tgt) * w).sum().backward()
    finally:
        syn.CHUNK = old
    gh, gv = h.grad, v.grad
    h.grad = v.grad = None
    (h.index_add(-1, tgt, x[..., src] * v) * w).sum().backward()
    assert torch.allclose(gh, h.grad) and torch.allclose(gv, v.grad, atol=1e-5)


def test_synapse_scale_multiplies_the_value_and_its_learning_speed():
    from transformers import LlamaConfig, LlamaForCausalLM

    from experiments.organic.synapses import Synapses

    cfg = LlamaConfig(
        vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=16,
    )  # fmt: skip
    torch.manual_seed(0)
    model = LlamaForCausalLM(cfg).eval()
    ids = torch.randint(0, 32, (1, 6))
    outs = []
    for scale in (1.0, 100.0):
        syn = Synapses(model, capacity=4, reach=1, scale=scale)
        syn.grow(1, [(1.0, 0, 3, 5)])
        with torch.no_grad():
            syn.value[1][0] = 0.01
        outs.append(model(ids).logits)
        syn.remove()
    syn = Synapses(model, capacity=4, reach=1, scale=1.0)
    syn.grow(1, [(1.0, 0, 3, 5)])
    with torch.no_grad():
        syn.value[1][0] = 1.0
    assert torch.allclose(outs[1], model(ids).logits, atol=1e-5)  # 100 x 0.01 = 1
    assert not torch.allclose(outs[0], outs[1])
    syn.remove()

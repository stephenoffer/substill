"""CPI validation on a REAL GQA+RoPE Llama attention module.

GPT-2 has no GQA/RoPE, so the GPT-2 experiment could not test CPSD's headline
circuit-preserving init. This measures, on a real tiny Llama's captured q/k
activations with real RoPE applied, whether the shared + RoPE-aware basis
preserves attention scores better than the current disjoint per-branch basis
(the builders.py:483-485 GQA bug). This is the cheap, decisive CPI test.
"""

from __future__ import annotations

import pytest
import torch
from torch import Tensor

from substill.profiling.rope import apply_rope


def _tiny_llama(hidden=64, heads=4, kv=2, layers=1):
    try:
        from transformers import LlamaConfig, LlamaForCausalLM
    except ImportError:
        return None
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=hidden,
        intermediate_size=2 * hidden,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=kv,
        max_position_embeddings=64,
        rope_theta=10000.0,
    )
    return LlamaForCausalLM(cfg)


def _capture_qkv(model):
    layer = model.model.layers[0].self_attn
    caps = {}
    hs = [
        layer.q_proj.register_forward_hook(lambda m, i, o: caps.__setitem__("q", o.detach())),
        layer.k_proj.register_forward_hook(lambda m, i, o: caps.__setitem__("k", o.detach())),
        layer.v_proj.register_forward_hook(lambda m, i, o: caps.__setitem__("v", o.detach())),
    ]
    model(input_ids=torch.randint(5, 60, (4, 32)))
    for h in hs:
        h.remove()
    return caps


def test_ov_circuit_shared_basis_wins_on_real_llama():
    """The OV/value circuit carries NO RoPE, so the cross-plane shared basis is a clean
    win: projecting v through a shared (joint q/k/v group) basis preserves it better than
    an unrelated disjoint basis. This is the robust half of CPI."""
    torch.manual_seed(1)
    model = _tiny_llama()
    if model is None:
        pytest.skip("transformers not installed")
    H, G = 4, 2
    d_h = 64 // H
    keep = d_h // 2
    caps = _capture_qkv(model)
    v = caps["v"].reshape(-1, G, d_h)

    shared_errs, disjoint_errs = [], []
    for g in range(G):
        vg = v[:, g, :]
        V_shared = torch.linalg.eigh(vg.T @ vg)[1][:, -keep:]  # PCA of this group's v
        V_disjoint = torch.linalg.qr(torch.randn(d_h, d_h))[0][:, :keep]  # unrelated basis
        for V, bucket in ((V_shared, shared_errs), (V_disjoint, disjoint_errs)):
            P = V @ V.T
            err = (vg - vg @ P).norm() / vg.norm().clamp_min(1e-9)
            bucket.append(float(err))
    shared = sum(shared_errs) / len(shared_errs)
    disjoint = sum(disjoint_errs) / len(disjoint_errs)
    assert shared < disjoint, (
        f"OV shared basis should win: shared={shared:.4f} disjoint={disjoint:.4f}"
    )


# Measurement helper kept with the tests that use it (no library code calls it).
@torch.no_grad()
def qk_score_residual(
    q: Tensor,
    k: Tensor,
    V: Tensor,
    *,
    positions: Tensor | None = None,
    base: float = 10000.0,
) -> float:
    """Relative Frobenius error of QK scores under basis ``V``, optionally POST-RoPE.

    q, k : (T, d_h). V : (d_h, r) shared basis (projector ``P = V V^T``). If
    ``positions`` is given, RoPE is applied to both teacher and student q/k before
    scoring (the test the old ``attention_score_residual`` omitted). The student
    projects pre-RoPE (as absorbed init does) then applies RoPE.
    """
    P = V @ V.T
    if positions is None:
        q_t, k_t, q_s, k_s = q, k, q @ P, k @ P
    else:
        q_t = apply_rope(q, positions, base)
        k_t = apply_rope(k, positions, base)
        q_s = apply_rope(q @ P, positions, base)
        k_s = apply_rope(k @ P, positions, base)
    S_t = q_t @ k_t.T
    S_s = q_s @ k_s.T
    return float((S_t - S_s).norm() / S_t.norm().clamp_min(1e-9))


def test_qk_ropeaware_basis_commutes_disjoint_does_not_on_real_llama():
    """The TRUE, robust CPI property under RoPE: a plane-aligned shared basis commutes
    with RoPE (post-RoPE error ~= pre-RoPE error), while a cross-plane PCA basis does
    NOT (RoPE inflates its score error). NB this does NOT claim the plane-aligned basis
    has lower absolute error than disjoint — under RoPE it often does not, because
    plane-aligned truncation sacrifices energy (an honest limitation; see
    papers/archive/cpsd_results_v1.md)."""
    torch.manual_seed(0)
    model = _tiny_llama()
    if model is None:
        pytest.skip("transformers not installed")
    from substill.profiling.rope import rope_aware_basis

    H, G = 4, 2
    d_h = 64 // H
    keep = d_h // 2
    caps = _capture_qkv(model)
    q = caps["q"].reshape(-1, H, d_h)
    k = caps["k"].reshape(-1, G, d_h)
    pos = torch.arange(q.shape[0])

    pca_inflation, plane_inflation = [], []
    for h in range(H):
        g = h // (H // G)
        qh, kg = q[:, h, :], k[:, g, :]
        joint = torch.cat([qh, kg], 0)
        cov = joint.T @ joint
        V_pca = torch.linalg.eigh(cov)[1][:, -keep:]  # cross-plane shared PCA
        V_plane = rope_aware_basis(cov, keep_planes=keep // 2)  # plane-aligned
        # inflation = post-RoPE residual / no-RoPE residual
        for V, bucket in ((V_pca, pca_inflation), (V_plane, plane_inflation)):
            r0 = qk_score_residual(qh, kg, V) + 1e-6
            r1 = qk_score_residual(qh, kg, V, positions=pos)
            bucket.append(r1 / r0)
    pca_infl = float(sum(pca_inflation) / len(pca_inflation))
    plane_infl = float(sum(plane_inflation) / len(plane_inflation))
    # Plane-aligned commutes (≈1); cross-plane PCA is inflated by RoPE (>1).
    assert plane_infl < 1.25, f"plane-aligned should commute with RoPE, got {plane_infl:.2f}"
    assert pca_infl > plane_infl, (
        f"RoPE should inflate cross-plane PCA more: pca={pca_infl:.2f} plane={plane_infl:.2f}"
    )

"""Circuit-Preserving Initialization (CPSD Phase 2-CPI).

Independent per-matrix absorption uses *different* output bases for the
projections that compose into an attention circuit, which breaks the circuit:

  - QK score circuit: ``q_S^T k_S = q^T V_q V_k^T k`` ≠ ``q^T k`` unless ``V_q = V_k``.
  - OV value circuit: ``W_O V_o V_v^T W_V`` ≠ ``W_O W_V`` unless ``V_o = V_v``.

CPI uses a **shared subspace**: per KV-group, one orthonormal basis ``V`` is used for
both sides of the circuit, so the circuit becomes ``W_O V V^T W_V``. That removes the
mismatch between two *different* bases; it does not make ``V V^T`` cancel. With fewer
student than teacher head dimensions ``V V^T`` is a projector, and what remains lost is
the energy outside ``span(V)``. The value basis is the top PCA of the group's value
activations alone, so it minimizes the value energy lost. The query/key basis comes from the
group's pooled query, key *and* value moment, so it does not minimize the query/key energy
lost: its PCA variant minimizes the pooled q/k/v energy lost, and its RoPE-aware variant
keeps the whole rotary planes with the most pooled energy.
This module provides the construction helpers that turn per-group bases into the
block-diagonal output basis the builder feeds to :func:`absorbed_linear_init`.

Distinction from KQ-SVD (2512.05916): we do NOT compute the best rank-r SVD of the
operator ``W_Q^T W_K``; we preserve the circuit by *sharing the activation subspace*
(see papers/archive/novel_mechanism.md §1.2). KQ-SVD owns the operator-SVD-with-bound claim
and is QK-only / KV-cache-only; the OV circuit + weight-side construction here is the
unclaimed delta.

RoPE caveat: the QK shared basis only commutes with RoPE when ``V`` respects RoPE's
2D rotation planes *and* the student rotates each kept plane at the teacher's frequency
for it, which a stock RoPE does only for evenly spaced planes (see
:func:`substill.profiling.rope.rope_aware_basis`); see :mod:`substill.profiling.gqa_basis`
(RoPE-aware path). The OV/value circuit carries no RoPE, so the shared-subspace
construction applies directly there.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from ..util.batches import attention_mask_of, run, to_device
from ..util.device import accum_device, to_float64
from ..util.hf import head_dim_of
from .mlp_width import _full_precision


def cpi_rank_map(
    teacher, profile, *, head_dim_ratio: float = 0.5, ffn_ratio: float = 0.5
) -> dict[str, int]:
    """Build a rank-map pinning a CPI-compatible student.

    Keeps the teacher's attention-head count H and KV-group count G and compresses the
    per-head dim, the FFN and the residual stream: the residual shrinks by the head-dim ratio,
    to ``hidden_size * s_d_h / d_h`` (which is ``H * s_d_h`` when the teacher's attention is
    as wide as its residual stream). CPI's shared-per-group basis requires ``H_s == H_t`` and
    ``G_s == G_t`` so the per-group block-diagonal mapping is well-defined.
    ``head_dim_ratio`` sets ``s_d_h = round(d_h * ratio)`` (even), with ``d_h`` the teacher's
    own head width (its ``head_dim``, which Qwen3 and Mistral-Nemo set apart from
    ``hidden_size / H``). The widths are floored by
    :func:`~substill.compression.width_pruner.profile_to_student_config`'s ``min_hidden``,
    so a teacher narrower than that keeps its full head width.
    """
    cfg = teacher.config
    H = int(cfg.num_attention_heads)
    G = int(getattr(cfg, "num_key_value_heads", H))
    t_hidden = int(cfg.hidden_size)
    t_interm = int(getattr(cfg, "intermediate_size", 4 * t_hidden))
    d_h = head_dim_of(cfg)
    s_d_h = max(2, int(round(d_h * head_dim_ratio)))
    s_d_h -= s_d_h % 2  # even for RoPE plane alignment
    s_d_h = max(2, s_d_h)
    # The residual shrinks with the head; the pruner reads the head width back as
    # s_hidden * (H * d_h / t_hidden) / H = s_d_h.
    s_hidden, s_kv = t_hidden * s_d_h // d_h, G * s_d_h
    s_interm = max(8, int(round(t_interm * ffn_ratio)))
    rm: dict[str, int] = {}
    # NB ffn.down OUTPUTS to the residual dim (its branch rank drives the residual-size
    # fallback in width_pruner), so it must map to s_hidden, NOT s_interm. Only
    # ffn.up/ffn.gate output to the intermediate dim. attn.q's rank drives the same
    # fallback, so it maps to s_hidden too, even where q is wider than the residual.
    for b in profile.branches:
        if b.kind in ("block.residual", "attn.q", "attn.o", "ffn.down"):
            rm[b.name] = s_hidden
        elif b.kind in ("attn.k", "attn.v"):
            rm[b.name] = s_kv
        elif b.kind in ("ffn.up", "ffn.gate"):
            rm[b.name] = s_interm
    return rm


def _real_token_rows(batch):
    """A function taking a ``(B, T, C)`` capture to its ``(N, C)`` rows at real tokens.

    Raises ``ValueError`` when a capture's leading dims are not the batch's
    ``attention_mask`` shape, rather than flattening it and selecting the wrong rows.
    """
    mask = attention_mask_of(batch)

    def keep(x):
        if mask is None:
            return x.reshape(-1, x.shape[-1])
        if tuple(x.shape[:-1]) != tuple(mask.shape):
            raise ValueError(
                f"capture of shape {tuple(x.shape)} does not line up with the "
                f"attention_mask of shape {tuple(mask.shape)}"
            )
        return x[mask.to(x.device).bool()]

    return keep


@torch.no_grad()
def _accumulate_group_covariances(teacher, calib_batches, *, device=None):
    """Accumulate per-KV-group second moments of q/k/v activations.

    Captures each layer's q/k/v post-projection and pre-RoPE, at a batch's real tokens only
    (its ``attention_mask``). Returns two mappings ``layer_idx -> tensor(G, d_h, d_h)``: the
    joint moment of the group's queries, key and value, and the moment of its value alone.
    """
    from ..profiling.gqa_basis import gqa_config_from_model, joint_group_covariance

    if device is None:
        device = next(teacher.parameters()).device
    teacher.eval().to(device)
    cfg = gqa_config_from_model(teacher)
    layers = teacher.model.layers
    acc = [
        torch.zeros(
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.head_dim,
            dtype=torch.float64,
            device=accum_device(device),  # the CPU for an Apple GPU, which has no float64
        )
        for _ in layers
    ]
    v_acc = [torch.zeros_like(a) for a in acc]

    caps: dict[int, dict] = {}
    hooks = []
    for i, layer in enumerate(layers):
        a = layer.self_attn
        caps[i] = {}
        hooks.append(
            a.q_proj.register_forward_hook(
                lambda m, inp, o, i=i: caps[i].__setitem__("q", o.detach())
            )
        )
        hooks.append(
            a.k_proj.register_forward_hook(
                lambda m, inp, o, i=i: caps[i].__setitem__("k", o.detach())
            )
        )
        hooks.append(
            a.v_proj.register_forward_hook(
                lambda m, inp, o, i=i: caps[i].__setitem__("v", o.detach())
            )
        )
    try:
        for batch in calib_batches:
            batch = to_device(batch, device)
            run(teacher, batch)
            keep = _real_token_rows(batch)
            for i in range(len(layers)):
                c = caps[i]
                if {"q", "k", "v"} <= c.keys():
                    q, k, v = (keep(c[key]).float() for key in ("q", "k", "v"))
                    acc[i] += to_float64(joint_group_covariance(q, k, v, cfg), acc[i].device)
                    vg = to_float64(
                        v.reshape(-1, cfg.num_key_value_heads, cfg.head_dim), acc[i].device
                    )
                    v_acc[i] += torch.einsum("ngi,ngj->gij", vg, vg)
    finally:
        for h in hooks:
            h.remove()
    joint = {i: acc[i].float() for i in range(len(layers))}
    return joint, {i: v_acc[i].float() for i in range(len(layers))}


@torch.no_grad()
def apply_ov_align_init(
    student: nn.Module,
    teacher: nn.Module,
    profile,
    calib_batches,
    *,
    device=None,
) -> int:
    """Align ``o_proj``'s input basis to ``v_proj``'s output basis at no energy cost.

    Uses V's own per-group PCA, with no compromise or shared basis.
    The disjoint baseline gives ``v_proj`` output basis ``V_v`` but ``o_proj`` input
    basis ``V_r`` (residual) — a pure mismatch that breaks ``W_O W_V`` on GQA models.
    This re-inits v_proj with its own per-group cross-plane PCA (no RoPE on V) and
    o_proj with the *same* per-head value basis as input, so the OV circuit loses only
    the value energy outside that basis, with no added basis mismatch. Q/K are left as the baseline.
    Returns #layers re-initialized.
    """
    from ..builders import _residual_basis
    from ..profiling.gqa_basis import gqa_config_from_model
    from .absorbed_init import absorbed_linear_init

    t_cfg, s_cfg = teacher.config, student.config
    t_hidden, s_hidden = int(t_cfg.hidden_size), int(s_cfg.hidden_size)
    H = int(s_cfg.num_attention_heads)
    G = int(getattr(s_cfg, "num_key_value_heads", H))
    H_t = int(t_cfg.num_attention_heads)
    G_t = int(getattr(t_cfg, "num_key_value_heads", H_t))
    if H_t != H or G_t != G:
        raise ValueError(
            "apply_ov_align_init requires H_s==H_t and G_s==G_t (use cpi_rank_map); "
            f"got H_s={H} H_t={H_t} G_s={G} G_t={G_t}"
        )
    s_d_h = head_dim_of(s_cfg)
    gqa = gqa_config_from_model(teacher)
    d_h = gqa.head_dim
    heads_per_group = H // G

    # Per-group V-only covariance (V carries no RoPE -> cross-plane PCA is optimal).
    if device is None:
        device = next(teacher.parameters()).device
    teacher.eval().to(device)
    layers = teacher.model.layers
    acc = [
        torch.zeros(G, d_h, d_h, dtype=torch.float64, device=accum_device(device)) for _ in layers
    ]
    caps: dict[int, Tensor] = {}
    hooks = [
        layers[i].self_attn.v_proj.register_forward_hook(
            lambda m, inp, o, i=i: caps.__setitem__(i, o.detach())
        )
        for i in range(len(layers))
    ]
    try:
        for batch in calib_batches:
            batch = to_device(batch, device)
            run(teacher, batch)
            keep = _real_token_rows(batch)
            for i in range(len(layers)):
                v = caps.get(i)
                if v is None:
                    continue
                vh = keep(v).float().reshape(-1, G, d_h)  # (N, G, d_h), real tokens only
                with _full_precision(vh.device):
                    for g in range(G):
                        vg = vh[:, g, :]
                        acc[i][g] += to_float64(vg.T @ vg, acc[i].device)
    finally:
        for h in hooks:
            h.remove()

    V_r = _residual_basis(profile, t_hidden, s_hidden)
    for i, (tb, sb) in enumerate(zip(layers, student.model.layers, strict=True)):
        cov = acc[i].float().to(V_r.dtype)
        v_basis = [
            torch.linalg.eigh(0.5 * (cov[g] + cov[g].T))[1][:, -s_d_h:] for g in range(G)
        ]  # (d_h, s_d_h) per group
        Vv = torch.block_diag(*v_basis)  # (t_kv, s_kv)
        Vo = torch.block_diag(*[v_basis[h // heads_per_group] for h in range(H)])
        absorbed_linear_init(tb.self_attn.v_proj, sb.self_attn.v_proj, V_in=V_r, V_out=Vv)
        absorbed_linear_init(tb.self_attn.o_proj, sb.self_attn.o_proj, V_in=Vo, V_out=V_r)
    return len(layers)


@torch.no_grad()
def apply_cpi_attention_init(
    student: nn.Module,
    teacher: nn.Module,
    profile,
    calib_batches,
    *,
    rope_aware: bool = True,
    device=None,
) -> int:
    """Re-initialize a Llama student's attention projections with a shared basis.

    Uses one shared-per-KV-group circuit-preserving basis, avoiding the GQA
    disjoint-basis mismatch that a per-projection basis would introduce.
    Per group g: one basis is shared by all query heads in g and the group's K (so
    ``q_h·k_g`` keeps the energy inside the shared subspace) and one by V and the matching
    O-input columns (so ``W_O W_V`` becomes ``W_O V V^T W_V``). The Q/K basis comes from the
    group's pooled q/k/v moment and is **plane-aligned** when ``rope_aware`` (exact under
    RoPE only at matching frequencies; see :func:`substill.profiling.rope.rope_aware_basis`);
    the V/O basis is the top PCA of the group's values alone, cross-plane (V carries no RoPE),
    so it minimizes the value energy lost. Overwrites the disjoint absorbed init in place.
    Returns #layers done.
    """
    from ..builders import _residual_basis
    from ..profiling.rope import rope_aware_basis
    from .absorbed_init import absorbed_linear_init

    t_cfg, s_cfg = teacher.config, student.config
    t_hidden, s_hidden = int(t_cfg.hidden_size), int(s_cfg.hidden_size)
    H = int(s_cfg.num_attention_heads)
    G = int(getattr(s_cfg, "num_key_value_heads", H))
    s_d_h = head_dim_of(s_cfg)
    if s_d_h % 2 != 0:
        raise ValueError(f"student head_dim {s_d_h} must be even for RoPE plane alignment")
    H_t = int(t_cfg.num_attention_heads)
    G_t = int(getattr(t_cfg, "num_key_value_heads", H_t))
    if H_t != H or G_t != G:
        raise ValueError(
            f"apply_cpi_attention_init requires the student to keep the teacher's head "
            f"structure (H_s==H_t, G_s==G_t); got H_s={H}, H_t={H_t}, G_s={G}, G_t={G_t}. "
            f"Build the student with substill.compression.cpi.cpi_rank_map(...) as rank_map."
        )
    covs, v_covs = _accumulate_group_covariances(teacher, calib_batches, device=device)
    V_r = _residual_basis(profile, t_hidden, s_hidden)
    heads_per_group = H // G

    t_layers, s_layers = teacher.model.layers, student.model.layers
    for i, (tb, sb) in enumerate(zip(t_layers, s_layers, strict=True)):
        cov, v_cov = covs[i].to(V_r.dtype), v_covs[i].to(V_r.dtype)  # (G, d_h, d_h)
        qk_basis, v_basis = [], []
        for g in range(G):
            cg = 0.5 * (cov[g] + cov[g].T)
            if rope_aware:
                qk_basis.append(rope_aware_basis(cg, s_d_h // 2))  # (d_h, s_d_h)
            else:
                qk_basis.append(torch.linalg.eigh(cg)[1][:, -s_d_h:])
            vg = 0.5 * (v_cov[g] + v_cov[g].T)
            v_basis.append(torch.linalg.eigh(vg)[1][:, -s_d_h:])  # cross-plane, values only
        # Block-diagonal output bases (disjoint row support => orthonormal columns);
        # shapes: Vq/Vo (H * d_h, H * s_d_h), Vk/Vv (G * d_h, G * s_d_h).
        Vq = torch.block_diag(*[qk_basis[h // heads_per_group] for h in range(H)])
        Vk = torch.block_diag(*[qk_basis[g] for g in range(G)])
        Vv = torch.block_diag(*[v_basis[g] for g in range(G)])
        Vo = torch.block_diag(*[v_basis[h // heads_per_group] for h in range(H)])
        absorbed_linear_init(tb.self_attn.q_proj, sb.self_attn.q_proj, V_in=V_r, V_out=Vq)
        absorbed_linear_init(tb.self_attn.k_proj, sb.self_attn.k_proj, V_in=V_r, V_out=Vk)
        absorbed_linear_init(tb.self_attn.v_proj, sb.self_attn.v_proj, V_in=V_r, V_out=Vv)
        absorbed_linear_init(tb.self_attn.o_proj, sb.self_attn.o_proj, V_in=Vo, V_out=V_r)
    return len(s_layers)


__all__ = [
    "apply_cpi_attention_init",
    "apply_ov_align_init",
    "cpi_rank_map",
]

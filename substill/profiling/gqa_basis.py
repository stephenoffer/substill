"""GQA shared-per-KV-group basis (fix for the disjoint-basis bug).

The bug
-------

A basis taken *per branch* — one PCA basis ``V_q`` for q_proj output, one ``V_k`` for
k_proj, one ``V_v`` for v_proj — breaks attention preservation for grouped-query attention
(GQA, ``num_kv_heads < num_attention_heads``). (The absorbed init in
:func:`substill.builders.llama_absorb_targets` avoids it by keeping whole heads when the
student keeps the head dimension and group size. When heads are shattered and the key/value
width differs from the hidden width, it still takes per-branch PCA bases for k_proj and
v_proj, with the residual basis for q_proj.)

Per-head, the attention score is ``q_h · k_g`` where ``q_h`` is a query head
in KV-group g and ``k_g`` is that group's key (each d_h-dimensional). Under a
basis change ``q_h ← V_q[h]^T q_h``, ``k_g ← V_k[g]^T k_g``, the new inner
product is ``(V_q[h]^T q_h) · (V_k[g]^T k_g) = q_h · V_q[h] V_k[g]^T · k_g``,
which equals the original ``q_h · k_g`` only when ``V_q[h] V_k[g]^T = I_{d_h}``
on the relevant directions — i.e. when ``V_q[h] = V_k[g]``.

The fix
-------

Derive a *single shared basis per KV-group*. For each layer ``ℓ`` and group
``g`` containing query heads ``{h_1, …, h_{H/G}}``, run joint PCA on per-head
activations from that group::

    X_{ℓ,g} = stack(q_{h_1, ℓ}, q_{h_2, ℓ}, …, q_{h_{H/G}, ℓ}, k_{g, ℓ}, v_{g, ℓ})
            ∈ R^{(H/G + 2) · B · T × d_h}

The eigenvectors of ``X_{ℓ,g}^T X_{ℓ,g}`` (the uncentered, unnormalized sum of outer
products, not a covariance: no mean is subtracted, and the scale does not change the
eigenvectors) form a single orthonormal basis ``V_{ℓ,g} ∈ R^{d_h × d_h}``. Slice to
top-``d'_h`` columns; use this slice as the output basis for *every* q head in group g, plus
the K and V edges for group g. This makes attention preservation a per-group invariant.

The basis is captured *after* projection but *before* RoPE.

**RoPE caveat (corrected 2026-06-17).** An earlier version of this docstring
claimed the shared basis "commutes with RoPE because it acts within d_h". That
is **false** and was empirically refuted: an arbitrary cross-plane PCA basis
inflates the *post-RoPE* QK score error ~7×.
RoPE is a position-dependent rotation that is block-diagonal over 2D coordinate
planes; a basis commutes with it only if it is itself block-diagonal over those
planes. Therefore:

  - **QK projections (RoPE):** use the RoPE-aware *plane-aligned* basis in
    :mod:`substill.profiling.rope` (``rope_aware_basis``), not the free cross-plane
    PCA basis below.
  - **V projection / OV circuit (no RoPE):** the free cross-plane shared basis
    below is correct and is the easy win.

The functions below remain valid for the V/OV circuit and for the no-RoPE case; on a RoPE
model the QK slice must come from a RoPE-aware basis instead. The CPI initialization in
:mod:`substill.compression.cpi` uses them to build per-group covariances.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor

from ..compression.mlp_width import _full_precision
from ..util.hf import head_dim_of


@dataclass
class GQAConfig:
    """Layout summary of a GQA attention block."""

    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int

    @property
    def heads_per_group(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    def __post_init__(self):
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )


def gqa_config_from_model(model: nn.Module) -> GQAConfig:
    """Build a :class:`GQAConfig` from a HF model's attention config."""
    cfg = model.config
    H = int(cfg.num_attention_heads)
    G = int(getattr(cfg, "num_key_value_heads", H))
    return GQAConfig(num_attention_heads=H, num_key_value_heads=G, head_dim=head_dim_of(cfg))


def _split_heads(x: Tensor, num_heads: int, head_dim: int) -> Tensor:
    """Reshape (..., num_heads * head_dim) → (..., num_heads, head_dim)."""
    leading = x.shape[:-1]
    return x.view(*leading, num_heads, head_dim)


@torch.no_grad()
def joint_group_covariance(
    q_act: Tensor,
    k_act: Tensor,
    v_act: Tensor,
    gqa_cfg: GQAConfig,
) -> Tensor:
    """Compute each KV-group's joint ``sum x x^T`` from a single forward pass.

    Uncentered and unnormalized, so not a covariance: no mean is subtracted and nothing is
    divided by the row count. Its eigenvectors are those of the second moment ``E[x x^T]``.

    Inputs (post-projection, before RoPE):
        q_act : (..., H * d_h)
        k_act : (..., G * d_h)
        v_act : (..., G * d_h)

    Output:
        cov : (G, d_h, d_h) — per-group ``sum x x^T`` over the rows of (H/G + 2) sources
              (queries in the group + key + value).
    """
    H, G, d_h = gqa_cfg.num_attention_heads, gqa_cfg.num_key_value_heads, gqa_cfg.head_dim
    H_per_G = gqa_cfg.heads_per_group

    q_h = _split_heads(q_act, H, d_h)  # (..., H, d_h)
    k_h = _split_heads(k_act, G, d_h)  # (..., G, d_h)
    v_h = _split_heads(v_act, G, d_h)  # (..., G, d_h)

    # Reshape Q heads into per-group: (..., G, H_per_G, d_h)
    leading = q_h.shape[:-2]
    q_grouped = q_h.view(*leading, G, H_per_G, d_h)

    # Per group, stack queries / key / value into (token-count, d_h) rows.
    # Summed in at least float32 at full precision, whatever the activations' dtype.
    dtype = torch.promote_types(q_act.dtype, torch.float32)
    cov = torch.zeros(G, d_h, d_h, dtype=dtype, device=q_act.device)
    for g in range(G):
        # queries in this group: (..., H_per_G, d_h)
        qg = q_grouped[..., g, :, :].reshape(-1, d_h)
        kg = k_h[..., g, :].reshape(-1, d_h)
        vg = v_h[..., g, :].reshape(-1, d_h)
        x = torch.cat([qg, kg, vg], dim=0).to(dtype)  # ((H_per_G + 2) · n_tokens, d_h)
        with _full_precision(x.device):
            cov[g] = x.T @ x  # (d_h, d_h)
    return cov


@torch.no_grad()
def shared_bases_from_covariance(cov: Tensor) -> Tensor:
    """Eigen-decompose each group's joint matrix to get shared per-group bases.

    Input:
        cov : (G, d_h, d_h) — symmetric, such as :func:`joint_group_covariance`'s
              ``sum x x^T``

    Output:
        V : (G, d_h, d_h) — per-group orthonormal bases, columns sorted by
            descending eigenvalue.
    """
    G, d_h, d_h2 = cov.shape
    if d_h != d_h2:
        raise ValueError(f"cov[g] must be square; got shape {cov.shape}")
    V = torch.zeros_like(cov)
    for g in range(G):
        cov_g = 0.5 * (cov[g] + cov[g].T)
        eigvals, eigvecs = torch.linalg.eigh(cov_g)
        # Sort descending.
        order = torch.argsort(eigvals, descending=True)
        V[g] = eigvecs[:, order]
    return V


__all__ = [
    "GQAConfig",
    "gqa_config_from_model",
    "joint_group_covariance",
    "shared_bases_from_covariance",
]

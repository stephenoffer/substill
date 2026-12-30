"""Student constructors with absorbed-init.

``build_student(teacher, profile, template=..., absorbed_init=True)``
derives a transformer config from the teacher's branch profile (via
:func:`substill.compression.width_pruner.profile_to_student_config`),
instantiates a fresh student, and — when ``absorbed_init=True`` —
fills its linear weights using
:func:`substill.compression.absorbed_init.absorbed_linear_init`.

Supported templates:

- ``"gpt2"`` — HuggingFace ``GPT2LMHeadModel``.
- ``"llama"`` — Llama-family decoders (Llama, Mistral, Qwen2, ...).

The student is always the teacher's own class, with the teacher's non-size settings.
- ``"auto"`` — dispatch on the teacher's class name.

The student's hidden dimensions are set to the behavioral ranks found
during profiling (rounded for head divisibility). If the profile does
not cover a given linear — for example the embedding table or
layer-norm weights — the corresponding tensors are either copied
directly (when shapes happen to match) or initialized freshly from
the student's config.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Literal

import torch
import torch.nn as nn
from torch import Tensor

from .compression.absorbed_init import absorbed_linear_init
from .compression.width_pruner import DepthPolicy, StudentConfig, profile_to_student_config
from .util.hf import head_dim_of, student_like
from .util.validation import check_choice

if TYPE_CHECKING:  # needed only for annotations
    from .api import TeacherProfile

Template = Literal["gpt2", "llama", "auto"]


# -- helpers -----------------------------------------------------------


def _residual_basis(profile, t_hidden: int, s_hidden: int) -> Tensor:
    """Return a ``(t_hidden, s_hidden)`` basis for the residual stream.

    When ``s_hidden == t_hidden`` (no residual compression) we
    return the identity. Applying a PCA rotation here even when no
    compression is happening breaks initial PPL by
    5–14 orders of magnitude at d=768 because LayerNorm does not commute
    with arbitrary orthogonal rotations of its input — gamma/beta cannot
    be projected through V_r without losing the per-channel structure
    that GPT-2 relies on. Skipping the rotation when k=d is information-
    preserving and lets absorbed init reproduce the teacher exactly.

    For true residual compression (``s_hidden < t_hidden``) we still need
    a basis. We use channel-selection by per-channel residual energy ``E[x_i^2]`` (the
    diagonal of the profile's second moment, reconstructed from its eigenvectors and
    eigenvalues: variance plus squared mean, which is what a kept coordinate carries)
    instead of PCA rotation. Channel-selection does *not* commute with
    LayerNorm's normalization: the mean and variance (or RMS) over the ``k``
    kept channels differ from those over all ``d``. What it does preserve is the
    per-channel affine: gamma_s and beta_s are exact slices of gamma_t / beta_t,
    which a rotation's ``V^T diag(gamma) V`` is not.

    There is deliberately no ``attn.o``/``ffn.down`` averaged-then-QR
    fallback: it has no theoretical justification and makes things worse.

    Not :func:`substill.compression.seq_absorb.residual_basis`, which builds a basis from a
    second moment ``S`` and a named method. This one reads a profile; its energy selection
    is that function's ``"select"`` on the diagonal reconstructed from the profile, and its
    fallback is ``"identity"``.
    """
    if s_hidden == t_hidden:
        return torch.eye(t_hidden)

    # Find block.residual branches and aggregate diag(cov).
    cov_diag_sum = None
    pc_first = None
    for b in profile.branches:
        if getattr(b, "kind", None) != "block.residual":
            continue
        if b.principal_components.shape[0] != t_hidden:
            continue
        V = b.principal_components.float()
        eigvals = getattr(b, "eigenvalues", None)
        # No eigenvalues stored — degrade to a uniformly-weighted diag estimate
        # (||V[i,:]||^2). This is a degenerate signal for fully-orthogonal V, so
        # we also keep the PC matrix as a tie-breaker fallback below.
        eigvals = torch.ones(V.shape[1], dtype=V.dtype) if eigvals is None else eigvals.float()
        # S = V diag(eigvals) V^T  ⇒  S.diag()[i] = sum_j V[i,j]^2 eigvals[j] = E[x_i^2]
        cov_diag = (V * V * eigvals.unsqueeze(0)).sum(dim=1)
        cov_diag_sum = cov_diag if cov_diag_sum is None else cov_diag_sum + cov_diag
        if pc_first is None:
            pc_first = V
    if cov_diag_sum is not None:
        # If diag is degenerate (all equal — happens when eigvals are
        # uniform and V is orthogonal), fall back to slicing the first
        # s_hidden columns of the residual PC matrix. This preserves
        # the expected semantics for tests that don't supply eigenvalues.
        if (cov_diag_sum.max() - cov_diag_sum.min()).item() < 1e-6:
            return pc_first[:, :s_hidden].contiguous()
        top = torch.argsort(cov_diag_sum, descending=True)[:s_hidden]
        E = torch.zeros(t_hidden, s_hidden)
        for j, i in enumerate(top.tolist()):
            E[i, j] = 1.0
        return E

    # No residual capture: fall back to identity truncation (keep the first
    # ``s_hidden`` coordinates).
    #
    # This path is the DEFAULT, not an edge case: ``profile()`` runs with
    # ``mode="branch"``, which emits no ``block.residual`` branch at all, so the
    # loop above never finds one and every absorbed-init student built through
    # ``FSDPipeline`` has silently used identity truncation. Verified by
    # ``tests/compression/test_seq_absorb.py::test_profile_default_yields_identity_residual_basis``.
    #
    # We keep identity truncation as the behavior because it measured best of the
    # bases we tried: after matched distillation it beats variance-ranked channel
    # selection, while a PCA rotation diverged. But it must not arrive silently,
    # because it means the profile's residual statistics are unused.
    warnings.warn(
        "_residual_basis: no 'block.residual' branch in the profile, so the "
        "residual stream is being truncated to its first "
        f"{s_hidden} of {t_hidden} coordinates. To rank residual channels by variance "
        "instead, add the branches of a profile(mode='residual') profile to this one "
        "(TeacherProfile(branches=branch_profile.branches + residual_profile.branches)); "
        "a residual-only profile has no FFN statistics to build from. The "
        "variance-ranked selection measured worse than this truncation.",
        stacklevel=2,
    )
    return torch.eye(t_hidden, s_hidden)


def _channel_select_basis(profile, branch_name: str | list[str], k: int) -> Tensor:
    """Return a (channels, k) channel-selection basis for ``branch_name``.

    Each column is e_i for one of the top-``k`` channels by energy ``E[x_i^2]`` (the
    diagonal of the branch's second moment, reconstructed from the profile's eigenvectors
    and eigenvalues). Used for the
    FFN intermediate dimension where the activation function (GELU/SiLU)
    is element-wise and does *not* commute with PCA rotation: PCA-based
    V_up means ``act(z @ V_up) ≠ act(z) @ V_up``, which empirically
    inflated initial student PPL by 4 orders of magnitude.
    Channel-selection slices instead of rotating, so
    ``act(teacher_intermediate)[kept_channels] == student_intermediate``
    exactly -- and so it is a selection in every case, including when the
    energies give nothing to rank by (then the first ``k`` channels).

    A list of branch names gives one selection for all of them, ranked by the
    sum of each branch's energies over their mean: a SwiGLU unit is one gate
    row, one up row and one down column, which must be kept together.
    """
    score = None
    for name in [branch_name] if isinstance(branch_name, str) else branch_name:
        b = next((b for b in profile.branches if b.name == name), None)
        if b is None:
            raise ValueError(
                f"branch {name!r} not in profile: absorbed init selects FFN units from the "
                "profile's ffn branches, which profile(mode='branch') (the default) records "
                "and profile(mode='residual') does not"
            )
        V = b.principal_components.float()
        eigvals = getattr(b, "eigenvalues", None)
        eigvals = torch.ones(V.shape[1], dtype=V.dtype) if eigvals is None else eigvals.float()
        var = (V * V * eigvals.unsqueeze(0)).sum(dim=1)
        var = var / var.mean().clamp_min(1e-30)
        score = var if score is None else score + var
    n = len(score)
    if k >= n:
        return torch.eye(n)  # no compression
    if (score.max() - score.min()).item() < 1e-6:
        top = torch.arange(k)  # nothing to rank by: keep the first k channels
    else:
        top = torch.argsort(score, descending=True)[:k]
    E = torch.zeros(n, k)
    E[top, torch.arange(k)] = 1.0
    return E


def _pad_cols_orthogonal(V: Tensor, cols_needed: int) -> Tensor:
    """Extend ``V`` to ``cols_needed`` columns with random orthonormal directions.

    Previously callers zero-padded when ``cols_needed > V.shape[1]`` (e.g. when
    a branch's behavioral_rank is smaller than the student's hidden_size). Zero
    columns make the absorbed weight rank-deficient in exactly those directions
    where the student is expected to do something — an earlier basis choice
    caused absorbed-init students to start at PPL 10^10 to 10^15.
    Random-orthogonal padding preserves column orthonormality so the absorbed
    weight ``V_out^T W V_in`` stays well-conditioned.
    """
    rows, current = V.shape
    if current >= cols_needed:
        return V[:, :cols_needed].contiguous()
    extra = cols_needed - current
    # Sample in the ambient space, project out V's column span, QR-orthonormalize.
    R = torch.randn(rows, extra, dtype=V.dtype, device=V.device)
    if current > 0:
        R = R - V @ (V.T @ R)
    Q, _ = torch.linalg.qr(R)
    if Q.shape[1] < extra:
        # Rank-deficient R; retry once with fresh noise projected against V and Q.
        R2 = torch.randn(rows, extra - Q.shape[1], dtype=V.dtype, device=V.device)
        if current > 0:
            R2 = R2 - V @ (V.T @ R2)
        R2 = R2 - Q @ (Q.T @ R2)
        Q2, _ = torch.linalg.qr(R2)
        Q = torch.cat([Q, Q2], dim=1)
    return torch.cat([V, Q[:, :extra]], dim=1).contiguous()


def _pad_rows_to(V: Tensor, rows: int) -> Tensor:
    """Pad or truncate ``V`` to ``rows`` rows (zero-pad below, slice above).

    Lifts a behavioral-rank basis back to the full teacher dimension; shared by
    the GPT-2 and Llama absorb paths.
    """
    if V.shape[0] == rows:
        return V
    if V.shape[0] > rows:
        return V[:rows].contiguous()
    pad = torch.zeros(rows - V.shape[0], V.shape[1], dtype=V.dtype)
    return torch.cat([V, pad], dim=0)


# -- GPT-2 -------------------------------------------------------------


def _build_gpt2(teacher, profile, student_cfg: StudentConfig, absorbed_init: bool):
    student = student_like(
        teacher,
        n_embd=int(student_cfg.hidden_size),
        n_layer=int(student_cfg.num_hidden_layers),
        n_head=int(student_cfg.num_attention_heads),
        n_inner=int(student_cfg.intermediate_size),
    )

    if not absorbed_init:
        return student

    return _gpt2_absorb(teacher, student, profile)


def gpt2_absorb_targets(teacher, student, profile):
    """Yield ``(name, t_module, s_module, V_in, V_out)`` for every absorbed weight.

    Used both by initial absorption (:func:`_gpt2_absorb`) and by periodic
    re-absorption (:mod:`substill.training.reabsorb`). The bases are derived
    purely from ``profile`` and the *fixed* teacher/student hidden dims —
    re-running this with a refreshed profile gives a new set of bases on
    the same module structure, which is exactly what PRA needs.

    The attention coordinates (``c_attn``'s q/k/v outputs, ``attn.c_proj``'s input) get their
    own basis, the leading ``n_embd`` coordinates: the student's leading heads, whole when
    ``n_embd`` is a multiple of the teacher's head width. They share the residual stream's
    dimension but not its coordinates, so a variance-ranked residual selection would mix
    parts of different heads (``absorb_gpt2``'s ``head_bases`` makes the same separation).
    With the default profile the residual basis is that same truncation.
    """
    t_h = teacher.transformer.h
    s_h = student.transformer.h
    if len(t_h) < len(s_h):
        raise ValueError(
            f"teacher has {len(t_h)} blocks but student needs {len(s_h)} — "
            f"use depth_policy='keep' or a teacher with >= student depth"
        )
    t_hidden = int(teacher.config.n_embd)
    s_hidden = int(student.config.n_embd)
    t_interm = int(teacher.config.n_inner or 4 * t_hidden)
    s_interm = int(student.config.n_inner or 4 * s_hidden)

    V_r = _residual_basis(profile, t_hidden, s_hidden)
    V_r_full = _pad_rows_to(V_r, t_hidden)
    V_head = torch.eye(t_hidden)[:, :s_hidden]
    V_qkv = torch.block_diag(V_head, V_head, V_head)

    for i, s_block in enumerate(s_h):
        t_block = t_h[i]
        prefix = f"transformer.h.{i}"
        V_up = _pad_rows_to(_channel_select_basis(profile, f"{prefix}.ffn.up", s_interm), t_interm)
        yield (f"{prefix}.attn.c_attn", t_block.attn.c_attn, s_block.attn.c_attn, V_r_full, V_qkv)
        yield (
            f"{prefix}.attn.c_proj",
            t_block.attn.c_proj,
            s_block.attn.c_proj,
            V_head,
            V_r_full,
        )
        yield (f"{prefix}.mlp.c_fc", t_block.mlp.c_fc, s_block.mlp.c_fc, V_r_full, V_up)
        yield (f"{prefix}.mlp.c_proj", t_block.mlp.c_proj, s_block.mlp.c_proj, V_up, V_r_full)


def gpt2_residual_basis(teacher, student, profile) -> Tensor:
    """Return the (t_hidden, s_hidden) residual basis used by the GPT-2 absorb."""
    return _residual_basis(profile, int(teacher.config.n_embd), int(student.config.n_embd))


def _gpt2_absorb(teacher, student, profile):
    """Fill student weights using V_out^T W_T V_in per GPT-2 linear."""
    t_hidden = int(teacher.config.n_embd)
    s_hidden = int(student.config.n_embd)
    V_r = _residual_basis(profile, t_hidden, s_hidden)

    # Embeddings + position table.
    with torch.no_grad():
        W_emb_t = teacher.transformer.wte.weight.detach()
        Vr_e = V_r.to(device=W_emb_t.device, dtype=W_emb_t.dtype)
        student.transformer.wte.weight.data.copy_(
            (W_emb_t @ Vr_e)
            .to(student.transformer.wte.weight.dtype)
            .to(student.transformer.wte.weight.device)
        )
        W_pos_t = teacher.transformer.wpe.weight.detach()
        student.transformer.wpe.weight.data.copy_(
            (W_pos_t @ Vr_e)
            .to(student.transformer.wpe.weight.dtype)
            .to(student.transformer.wpe.weight.device)
        )

    # Per-block absorption via the shared iterator.
    for _name, t_mod, s_mod, V_in, V_out in gpt2_absorb_targets(teacher, student, profile):
        absorbed_linear_init(t_mod, s_mod, V_in=V_in, V_out=V_out)

    # LayerNorms (diagonal projection — not part of the absorbed-target set).
    s_h = student.transformer.h
    t_h = teacher.transformer.h
    for i, s_block in enumerate(s_h):
        _copy_layernorm(t_h[i].ln_1, s_block.ln_1, V_r)
        _copy_layernorm(t_h[i].ln_2, s_block.ln_2, V_r)
    _copy_layernorm(teacher.transformer.ln_f, student.transformer.ln_f, V_r)

    # lm_head is tied to wte in GPT-2; HF's GPT2LMHeadModel ties automatically.
    return student


def _col_basis(profile, branch_name: str, cols_needed: int) -> Tensor:
    """Return the top ``cols_needed`` eigenvectors of branch ``branch_name``.

    ``principal_components`` is stored as the full ``(C, C)`` descending
    eigenvector matrix (see ``substill.api.profile``), so for any ``cols_needed <= C`` we
    slice directly from the teacher's PCA — no random padding needed. The
    ``_pad_cols_orthogonal`` fallback only triggers if a future caller asks
    for more columns than the branch's channel count, which a sensible
    width-pruner config should never produce; it warns loudly when it does.
    """
    for b in profile.branches:
        if b.name == branch_name:
            V = b.principal_components.float()
            if cols_needed <= V.shape[1]:
                return V[:, :cols_needed].contiguous()
            warnings.warn(
                f"_col_basis({branch_name!r}, cols_needed={cols_needed}) > "
                f"channels={V.shape[1]}; falling back to random-orthogonal padding. "
                "This indicates a width-pruner / profile mismatch.",
                stacklevel=2,
            )
            return _pad_cols_orthogonal(V.contiguous(), cols_needed)
    raise KeyError(f"branch {branch_name!r} not in profile")


@torch.no_grad()
def _copy_layernorm(src: nn.Module, dst: nn.Module, V_r: Tensor) -> None:
    """Project a teacher norm's diagonal scale (and bias, if any) into the student.

    Serves LayerNorm and RMSNorm alike: an RMSNorm simply has no bias.
    """
    w = getattr(src, "weight", None)
    b = getattr(src, "bias", None)
    dw = getattr(dst, "weight", None)
    db = getattr(dst, "bias", None)
    if w is not None and dw is not None and dw.shape[0] == V_r.shape[1]:
        Vr = V_r.to(device=w.device, dtype=w.dtype)
        proj = (Vr.pow(2) * w.detach().unsqueeze(1)).sum(dim=0)
        dw.data.copy_(proj)
    if b is not None and db is not None and db.shape[0] == V_r.shape[1]:
        Vr = V_r.to(device=b.device, dtype=b.dtype)
        db.data.copy_(Vr.T @ b.detach())  # copy_ converts dtype and device


# -- Llama -------------------------------------------------------------


def _build_llama(teacher, profile, student_cfg: StudentConfig, absorbed_init: bool):
    hidden, heads = int(student_cfg.hidden_size), int(student_cfg.num_attention_heads)
    kv, head_dim = (
        int(student_cfg.num_key_value_heads),
        int(student_cfg.head_dim or hidden // heads),
    )

    def build(heads: int, kv: int):
        # Every non-size setting comes from the teacher, `tie_word_embeddings` included:
        # this path folds no norm gain into the head, so a tied teacher's absorbed head
        # equals its absorbed embedding and the student can share the one tensor.
        return student_like(
            teacher,
            hidden_size=hidden,
            intermediate_size=int(student_cfg.intermediate_size),
            num_hidden_layers=int(student_cfg.num_hidden_layers),
            num_attention_heads=heads,
            num_key_value_heads=kv,
            head_dim=head_dim,
        )

    student = build(heads, kv)
    if student.model.layers[0].self_attn.q_proj.out_features != heads * head_dim:
        # The class ignores head_dim and makes its heads hidden_size / heads wide (Qwen2 in
        # older transformers releases). Keep whole groups at the head count that allows.
        fit, group = hidden // head_dim, heads // kv
        if hidden % head_dim or fit % group:
            raise ValueError(
                f"{type(student).__name__} in this transformers version derives head_dim from "
                f"hidden_size / num_attention_heads, so it can't hold heads of width "
                f"{head_dim} in groups of {group} at hidden_size {hidden}. Upgrade transformers."
            )
        warnings.warn(
            f"{type(student).__name__} in this transformers version derives head_dim from "
            f"hidden_size / num_attention_heads, so the student has {fit} heads and "
            f"{fit // group} kv heads rather than the {heads} and {kv} the profile asks for",
            UserWarning,
            stacklevel=3,
        )
        student = build(fit, fit // group)
    t_cfg, s_cfg = teacher.config, student.config

    if not absorbed_init:
        return student

    t_hidden, s_hidden = int(t_cfg.hidden_size), int(s_cfg.hidden_size)
    V_r = _residual_basis(profile, t_hidden, s_hidden)

    with torch.no_grad():
        emb_t = teacher.model.embed_tokens.weight.detach()
        Vr = V_r.to(emb_t.device, emb_t.dtype)
        student.model.embed_tokens.weight.data.copy_(
            (emb_t @ Vr)
            .to(student.model.embed_tokens.weight.dtype)
            .to(student.model.embed_tokens.weight.device)
        )

    for _name, t_mod, s_mod, V_in, V_out in llama_absorb_targets(teacher, student, profile):
        absorbed_linear_init(t_mod, s_mod, V_in=V_in, V_out=V_out)
    whole_heads = _keeps_whole_heads(t_cfg, s_cfg)
    head_norms = [n for n in ("q_norm", "k_norm") if hasattr(teacher.model.layers[0].self_attn, n)]
    if head_norms and not whole_heads:
        warnings.warn(
            f"the student's heads are not whole teacher heads, so the teacher's per-head "
            f"{'/'.join(head_norms)} gains do not apply to them; the student's keep their "
            f"initial weights",
            UserWarning,
            stacklevel=3,
        )
    for t_block, s_block in zip(teacher.model.layers, student.model.layers, strict=False):
        # RMSNorm scale is a diagonal, project it.
        _copy_layernorm(t_block.input_layernorm, s_block.input_layernorm, V_r)
        _copy_layernorm(t_block.post_attention_layernorm, s_block.post_attention_layernorm, V_r)
        if whole_heads:  # Qwen3's per-head gains apply to every head alike
            for name in head_norms:
                s_block.self_attn.get_submodule(name).weight.data.copy_(
                    t_block.self_attn.get_submodule(name).weight.detach()
                )

    _copy_layernorm(teacher.model.norm, student.model.norm, V_r)

    # lm_head (on a tied student this writes the embedding again, with the same values)
    with torch.no_grad():
        W_lm = teacher.lm_head.weight.detach()
        Vr_lm = V_r.to(device=W_lm.device, dtype=W_lm.dtype)
        student.lm_head.weight.data.copy_(
            (W_lm @ Vr_lm).to(student.lm_head.weight.dtype).to(student.lm_head.weight.device)
        )

    return student


def _keeps_whole_heads(t_cfg, s_cfg) -> bool:
    """Whether every student attention head is a whole teacher head.

    True when the student keeps the teacher's head_dim and grouped-query group size with no
    more kv heads than the teacher, so leading heads can be copied as they are.
    """
    t_heads, s_heads = int(t_cfg.num_attention_heads), int(s_cfg.num_attention_heads)
    t_kv = int(getattr(t_cfg, "num_key_value_heads", None) or t_heads)
    s_kv = int(getattr(s_cfg, "num_key_value_heads", None) or s_heads)
    return (
        head_dim_of(s_cfg) == head_dim_of(t_cfg)
        and t_heads % t_kv == 0
        and s_kv <= t_kv
        and s_heads == (t_heads // t_kv) * s_kv
    )


def llama_absorb_targets(teacher, student, profile):
    """Yield ``(name, t_module, s_module, V_in, V_out)`` for every absorbed weight.

    The bases ``_build_llama`` absorbs with, for a Llama-family student. Mirror of
    :func:`gpt2_absorb_targets` for the Llama path — lets the CPSD manifold-training
    conversion recover each linear's ``(V_in, V_out)`` to wrap it as a Stiefel-trainable
    :class:`TeacherFactoredLinear`. Layout is ``"linear"``.

    When the student keeps the teacher's head dimension (``config.head_dim`` when set) and
    grouped-query group size, each student head is a whole teacher head: q/k/v keep the
    leading head rows and o_proj the matching columns, one head map for all four, as
    `absorb_llama` does. That keeps each query paired with its own key/value head and the
    rotary layout intact. The student built by `_build_llama` then computes the teacher's
    function (up to floating point) when, in addition, the residual stream is kept whole
    (``hidden_size`` equal to the teacher's, so the residual basis is the identity), every
    FFN unit is kept (``intermediate_size`` equal to the teacher's) and every head is kept;
    `_build_llama` also copies Qwen3's per-head ``q_norm``/``k_norm`` then, and the tied or
    untied head of the teacher's config. Otherwise heads are shattered
    and the attention bases are the legacy approximation: q's output and o's input keep
    their leading coordinates, and so do k's and v's when both models' kv width equals
    their residual width; otherwise k and v take their profiled PCA bases. The attention
    bases never reuse the residual basis, whose coordinates are not head coordinates.
    Gate, up and down keep one unit selection between them.
    """
    t_cfg, s_cfg = teacher.config, student.config
    t_hidden, s_hidden = int(t_cfg.hidden_size), int(s_cfg.hidden_size)
    s_interm = int(s_cfg.intermediate_size)
    t_interm = int(getattr(t_cfg, "intermediate_size", 4 * t_hidden))
    t_heads, s_heads = int(t_cfg.num_attention_heads), int(s_cfg.num_attention_heads)
    t_kv_heads = int(getattr(t_cfg, "num_key_value_heads", None) or t_heads)
    s_kv_heads = int(getattr(s_cfg, "num_key_value_heads", None) or s_heads)
    t_hd, s_hd = head_dim_of(t_cfg), head_dim_of(s_cfg)
    whole_heads = _keeps_whole_heads(t_cfg, s_cfg)
    t_q, s_q = t_heads * t_hd, s_heads * s_hd
    t_kv, s_kv_out = t_kv_heads * t_hd, s_kv_heads * s_hd

    V_r_full = _pad_rows_to(_residual_basis(profile, t_hidden, s_hidden), t_hidden)
    # Attention coordinates are not residual coordinates: q/o keep their leading ones.
    E_q, E_kv = torch.eye(t_q)[:, :s_q], torch.eye(t_kv)[:, :s_kv_out]
    t_layers, s_layers = teacher.model.layers, student.model.layers
    for i, s_block in enumerate(s_layers):
        t_block = t_layers[i]
        prefix = f"model.layers.{i}"
        attn, s_attn = t_block.self_attn, s_block.self_attn
        mlp, s_mlp = t_block.mlp, s_block.mlp
        kv_k = kv_v = E_kv
        if not whole_heads and (t_kv != t_hidden or s_kv_out != s_hidden):  # GQA, shattered
            kv_k = _pad_rows_to(_col_basis(profile, f"{prefix}.attn.k", s_kv_out), t_kv)
            kv_v = _pad_rows_to(_col_basis(profile, f"{prefix}.attn.v", s_kv_out), t_kv)
        q, k, v, o = (V_r_full, E_q), (V_r_full, kv_k), (V_r_full, kv_v), (E_q, V_r_full)
        E = _pad_rows_to(
            _channel_select_basis(profile, [f"{prefix}.ffn.gate", f"{prefix}.ffn.up"], s_interm),
            t_interm,
        )
        yield (f"{prefix}.self_attn.q_proj", attn.q_proj, s_attn.q_proj, *q)
        yield (f"{prefix}.self_attn.k_proj", attn.k_proj, s_attn.k_proj, *k)
        yield (f"{prefix}.self_attn.v_proj", attn.v_proj, s_attn.v_proj, *v)
        yield (f"{prefix}.self_attn.o_proj", attn.o_proj, s_attn.o_proj, *o)
        yield (f"{prefix}.mlp.gate_proj", mlp.gate_proj, s_mlp.gate_proj, V_r_full, E)
        yield (f"{prefix}.mlp.up_proj", mlp.up_proj, s_mlp.up_proj, V_r_full, E)
        yield (f"{prefix}.mlp.down_proj", mlp.down_proj, s_mlp.down_proj, E, V_r_full)


# -- dispatcher --------------------------------------------------------


def _resolve_template(teacher: nn.Module, template: Template) -> Literal["gpt2", "llama"]:
    """The builder family for ``teacher``: ``template`` itself, or for ``"auto"`` its class."""
    check_choice("template", template, Template)
    if template != "auto":
        return template
    cls_name = type(teacher).__name__
    if "GPT2" in cls_name:
        return "gpt2"
    if "Llama" in cls_name or "Mistral" in cls_name or "Qwen" in cls_name:
        return "llama"
    raise ValueError(
        f"build_student could not auto-detect template for {cls_name}; "
        "pass template='gpt2' or 'llama' explicitly"
    )


def build_student(
    teacher: nn.Module,
    profile: TeacherProfile,
    *,
    arch_multiplier: float = 1.0,
    absorbed_init: bool = True,
    template: Template = "auto",
    depth_policy: DepthPolicy = "keep",
    depth_keep: int | None = None,
    rank_map: dict[str, int] | None = None,
    preserve_head_dim: bool = True,
) -> nn.Module:
    """Construct a compressed student from a teacher profile.

    ``rank_map`` (optional): per-branch rank dict keyed by branch name, as produced by
    :func:`substill.compression.rank_allocator.allocate_ranks` (not
    ``substill.experimental.allocate_ranks``, which allocates attention-route ranks) or
    :func:`substill.compression.cpi.cpi_rank_map`. When provided, it overrides each branch's
    stored ``behavioral_rank``, disables ``arch_multiplier`` scaling and ignores
    ``preserve_head_dim`` (the map encodes its own head geometry). The student has one
    width per branch kind, the largest rank the map gives that kind, so the map encodes the
    budget only when its ranks agree within each kind; a warning says when they don't. A
    key that names no branch raises ``ValueError``; the map
    :meth:`substill.FSDPipeline.fold_for_inference` returns is keyed by module name and is
    not a rank map for this function.

    ``preserve_head_dim`` (default ``True``): keep the teacher's head_dim and drop whole
    heads (on a grouped-query teacher, whole groups), rather than keeping the teacher's head
    count and shrinking head_dim; ``hidden_size`` is rounded to a multiple of the head_dim.
    Absorbed init then copies the teacher's leading heads whole. Worth ~7% final PPL at
    matched parameters on GPT-2; see
    :func:`substill.compression.width_pruner.profile_to_student_config`.
    """
    template = _resolve_template(teacher, template)
    check_choice("depth_policy", depth_policy, DepthPolicy)
    if depth_keep is not None and depth_keep < 1:
        raise ValueError(f"depth_keep must be at least 1 (or None); got {depth_keep!r}")
    if depth_policy == "contiguous_middle" and absorbed_init:
        raise NotImplementedError(
            "depth_policy='contiguous_middle' can't absorb teacher weights: build_student "
            "always takes the teacher's first layers. Use 'contiguous_tail', or pass "
            "absorbed_init=False."
        )
    cfg = profile_to_student_config(
        profile,
        teacher_config=teacher.config,
        arch_multiplier=arch_multiplier,
        depth_policy=depth_policy,
        depth_keep=depth_keep,
        rank_map=rank_map,
        preserve_head_dim=preserve_head_dim,
    )
    if template == "gpt2":
        return _build_gpt2(teacher, profile, cfg, absorbed_init)
    return _build_llama(teacher, profile, cfg, absorbed_init)


__all__ = [
    "build_student",
    "Template",
    "StudentConfig",
    "gpt2_absorb_targets",
    "gpt2_residual_basis",
]

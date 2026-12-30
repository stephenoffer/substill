"""Absorbed init for Llama-family students -- the control for the GPT-2 findings.

`docs/init_findings.md` §2 reports that on GPT-2 a PCA rotation of the residual stream
*diverges* (initial PPL >1e16) and that variance-ranked coordinate selection loses to
plain truncation. The mechanism proposed there is specific to two GPT-2 properties:

  * **LayerNorm centers across coordinates.** GPT-2's residual stream is dominated by a
    single coordinate carrying 73.7% of its variance, so the top principal component
    aligns with it and the normalized rotated stream collapses onto one axis.
  * **`lm_head` is tied to `wte`.** That blocks the mean-removal fold (SliceGPT,
    2401.15024) which would otherwise make the rotation legitimate.

`JackFram/llama-160m` has GPT-2's exact shape -- hidden 768, 12 layers, 12 heads,
head_dim 64 -- but **RMSNorm** (no centering) and **untied embeddings**. If the mechanism
is right, rotations should stop diverging here and the inversion should weaken. If
identity truncation still wins, the phenomenon is deeper than LayerNorm and none of §2's
explanation survives.

That is why this module exists: to make the GPT-2 results falsifiable. What it found
(docs/init_findings.md 10, 10a):

  * **The basis inversion is a GPT-2 artifact.** On Llama the ordering is conventional --
    final PPL tracks retained variance, and PCA beats identity truncation 80.94 +/- 0.90 to
    96.22 +/- 1.11 (n=3, 3.07x). So the profiled subspace this library was designed around
    is worth ~16% on its real targets, and only looked worthless on the GPT-2 testbed.
  * **The layerwise-refit inversion is NOT an artifact.** Refitting each block (a helper
    since removed) gives a 22x
    better initialization (895 vs 19,514 PPL) and a 61% worse distilled model
    (129.84 +/- 1.54 vs 80.44 +/- 0.40) at equal wall-clock. Same direction as GPT-2.

The two together isolate the mechanism. Changing the basis *restricts* the teacher's
operator -- ``V_out^T W V_in`` is still the teacher's weight, seen through a subspace.
Two restricted layers compose to ``V^T W_2 (V V^T) W_1 V``, which is the teacher's
``W_2 W_1`` seen through the subspace only at ``k = d`` (``V V^T = I``); below that the
projector ``V V^T`` sits between them and the composition is approximate (norms and
nonlinearities between the layers aside). Refitting *replaces* the operator with a
regression solution that merely reproduces the teacher's activations on a calibration
set. Restriction transfers through distillation; replacement does not, on either
architecture.
"""

from __future__ import annotations

import contextlib
import copy

import torch
import torch.nn as nn
from torch import Tensor

from ..util.batches import attention_mask_of
from ..util.device import accum_device, eval_mode, resolve_device, to_float64
from ..util.hf import head_dim_of, student_like
from .mlp_width import _full_precision

__all__ = [
    "gamma_fold_llama",
    "untie_lm_head",
    "check_head_geometry",
    "build_narrow_llama",
    "absorb_llama",
    "llama_residual_second_moment",
    "llama_norm_input_second_moments",
    "rms_gain",
    "llama_logit_metric",
]


def check_head_geometry(teacher: nn.Module, n_head: int, n_kv: int) -> None:
    """Raise unless ``(n_head, n_kv)`` preserves the teacher's grouped-query group size.

    Under GQA a query head does not stand alone: teacher query head ``i`` was trained to
    attend against key/value head ``i // G``, for the teacher's group size
    ``G = n_head / n_kv``. `absorb_llama` copies teacher q head ``i`` and teacher kv head
    ``j`` into the student *verbatim*, and the student's attention then re-derives the
    pairing from **its own** ``G' = n_head' / n_kv'``. Unless ``G' == G``, student q head
    ``i`` attends against a kv head whose keys its query weights have never seen: the student
    is not the teacher seen through a subspace, it is a different operator, and the premise
    of the whole method is void.

    Nothing about this fails loudly -- the shapes are all valid, the KD loss still descends,
    and the student still folds. It surfaces only as quality that is quietly worse than it
    should be, and only on GQA teachers (Llama-3, Mistral, Qwen). Every teacher benchmarked
    in ``docs/learned_restriction.md`` is MHA (``G == 1``), where the constraint is vacuous,
    which is why it went unnoticed. Hence this guard, called from both
    :class:`~substill.compression.restricted.RestrictedLlama` and `absorb_llama`.
    """
    c = teacher.config
    heads = int(c.num_attention_heads)
    kv_heads = int(getattr(c, "num_key_value_heads", heads))
    if heads % kv_heads != 0:
        raise ValueError(f"teacher's {heads} query heads do not partition over {kv_heads} kv heads")
    group = heads // kv_heads
    if not 1 <= n_kv <= kv_heads or not 1 <= n_head <= heads:
        raise ValueError(
            f"student heads out of range: n_head={n_head} (teacher has {heads}), "
            f"n_kv={n_kv} (teacher has {kv_heads})"
        )
    if n_head != group * n_kv:
        got = n_head / n_kv
        raise ValueError(
            f"n_head={n_head}, n_kv={n_kv} gives the student {got:g} queries per kv head, but "
            f"the teacher has {group}. The restriction copies teacher q head i and teacher kv "
            f"head j verbatim, so the student would attend q head i against kv head "
            f"i//{got:g} while the teacher trained it against kv head i//{group} -- that is a "
            f"different operator, not a restriction of the teacher. "
            f"Keep whole groups: n_head = {group} * n_kv (here n_kv={n_kv} -> "
            f"n_head={group * n_kv})."
        )


@torch.no_grad()
def llama_logit_metric(teacher: nn.Module) -> Tensor:
    """Return ``W_lm^T W_lm``, the Gauss-Newton metric of the logits.

    The metric is taken w.r.t. the final residual state. Unlike GPT-2's, this head
    is untied, so it is a genuinely separate operator from the input embedding.
    Normalized to unit mean diagonal.
    """
    W = teacher.lm_head.weight.detach().float()
    M = W.T @ W
    M = 0.5 * (M + M.T)
    return M / M.diagonal().mean().clamp_min(1e-12)


@torch.no_grad()
def untie_lm_head(model: nn.Module) -> nn.Module:
    """Give ``model`` an ``lm_head`` that is a *separate tensor* from the input embedding.

    Mutates and returns ``model`` (call it on a copy). A no-op when the head is already
    untied.

    Weight tying is not a detail here, it is a correctness precondition. When
    ``tie_word_embeddings`` is set, HuggingFace makes ``lm_head.weight`` **the same
    ``nn.Parameter`` object** as ``embed_tokens.weight`` -- not a copy. Any in-place write to
    the head therefore rewrites the embedding as a side effect. `gamma_fold_llama` folds the
    final norm's gain into the head; on a tied teacher that silently rescales the embedding
    too and the "function-preserving" fold changes the teacher's function (measured: 20%
    relative logit error on a tied toy Llama; pinned by
    ``tests/compression/test_lrd_soundness.py``).

    Untying is itself exactly function-preserving -- it only stops two roles from sharing one
    tensor -- so it is always safe to do first. Llama-3.2-1B/3B and most small Llamas ship
    tied, so this is the common case, not the exotic one.
    """
    emb = model.get_input_embeddings()
    head = model.get_output_embeddings()
    if head is None or head.weight.data_ptr() != emb.weight.data_ptr():
        return model
    head.weight = nn.Parameter(emb.weight.detach().clone(), requires_grad=emb.weight.requires_grad)
    model.config.tie_word_embeddings = False
    if hasattr(model.config, "get_text_config"):
        # Nested (multimodal) configs carry their own copy of the flag.
        with contextlib.suppress(Exception):
            model.config.get_text_config().tie_word_embeddings = False
    # Stop `tie_weights()` (called by `.from_pretrained`, `.save_pretrained`, `resize_*`)
    # from re-tying them behind our back.
    keys = getattr(type(model), "_tied_weights_keys", None)
    if keys is not None:
        model._tied_weights_keys = [] if isinstance(keys, (list, tuple)) else {}
    return model


@torch.no_grad()
def gamma_fold_llama(teacher: nn.Module) -> nn.Module:
    """Fold every RMSNorm's diagonal gain into the linear that consumes it.

    Function-preserving. Afterwards every norm has ``weight == 1``, so projecting a
    student's norm into a *rotated* basis needs no diagonal approximation of
    ``V^T diag(g) V`` -- the gain lives inside q/k/v (and gate/up, and ``lm_head``),
    where the absorbed projection handles it exactly.

    The final norm folds into ``lm_head``, which is only legitimate once the head is a
    tensor of its own: on a **tied** teacher the head *is* the input embedding, and scaling
    it corrupts the embedding. `untie_lm_head` is therefore run first, on the copy. (This is
    the same tied-embedding obstruction SliceGPT hits on GPT-2 -- there it blocks the
    mean-removal fold; here it would silently poison the gamma fold.)

    Raises:
        NotImplementedError: If a norm does not compute ``weight * norm0(x)`` (Gemma's
            RMSNorm scales by ``1 + weight``) or a layer has a ``pre_feedforward_layernorm``
            (Gemma2 on), where ``post_attention_layernorm`` does not feed the MLP. Checked
            before anything is copied or changed.
    """
    from ..profiling.gamma_fold import _require_weight_scaled

    for i, layer in enumerate(teacher.model.layers):
        if hasattr(layer, "pre_feedforward_layernorm"):
            raise NotImplementedError(
                f"model.layers.{i} has a pre_feedforward_layernorm, so its "
                f"post_attention_layernorm does not feed the MLP; gamma_fold_llama does not "
                f"support this layout"
            )
        for norm in (layer.input_layernorm, layer.post_attention_layernorm):
            _require_weight_scaled(norm, f"model.layers.{i}")
    _require_weight_scaled(teacher.model.norm, "model.norm")
    t = untie_lm_head(copy.deepcopy(teacher))
    for layer in t.model.layers:
        g = layer.input_layernorm.weight.detach().clone()
        for lin in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj):
            lin.weight.data.mul_(g.unsqueeze(0))  # W (out, in): scale input columns
        layer.input_layernorm.weight.data.fill_(1.0)

        g2 = layer.post_attention_layernorm.weight.detach().clone()
        for lin in (layer.mlp.gate_proj, layer.mlp.up_proj):
            lin.weight.data.mul_(g2.unsqueeze(0))
        layer.post_attention_layernorm.weight.data.fill_(1.0)

    g3 = t.model.norm.weight.detach().clone()
    t.lm_head.weight.data.mul_(g3.unsqueeze(0))
    t.model.norm.weight.data.fill_(1.0)
    return t


def calib_forward(model, batch, device, **kwargs):
    """Run one calibration batch; return ``(output, keep)``.

    ``keep`` is a flat boolean mask over the batch's ``B*T`` positions: ``True`` for real
    tokens. A batch without an ``attention_mask`` keeps every position. Statistics computed
    from calibration data select rows with it, so padding never counts as data.
    """
    ids = batch["input_ids"].to(device)
    mask = attention_mask_of(batch)  # a dict or a BatchEncoding, which is not a dict
    if mask is not None:
        mask = mask.to(device)
        kwargs["attention_mask"] = mask
    out = model(input_ids=ids, **kwargs)
    keep = (torch.ones_like(ids, dtype=torch.bool) if mask is None else mask.bool()).reshape(-1)
    return out, keep


@torch.no_grad()
def llama_residual_second_moment(teacher, calib, *, device=None) -> Tensor:
    """``E[h h^T]`` pooled over all of Hugging Face's ``hidden_states``.

    The last entry is the output of the final norm (folded to a scalar gain by
    ``gamma_fold_llama``), not of the last block, so that block's raw output is not pooled.
    """
    dev = resolve_device(teacher, device)
    d = int(teacher.config.hidden_size)
    acc = torch.zeros(d, d, dtype=torch.float64, device=accum_device(dev))
    n = 0
    with eval_mode(teacher):
        for b in calib:
            out, keep = calib_forward(teacher, b, dev, output_hidden_states=True)
            for h in out.hidden_states:
                x = to_float64(h.reshape(-1, d)[keep], acc.device)
                acc += x.T @ x
                n += x.shape[0]
    return (acc / max(n, 1)).float().to(dev)


def norm_param_names(teacher: nn.Module) -> list[str]:
    """The student parameter names of every RMSNorm, in forward order.

    ``2L + 1`` of them: each block's ``input_layernorm`` and ``post_attention_layernorm``,
    then the final ``norm``.
    """
    names = []
    for li in range(int(teacher.config.num_hidden_layers)):
        names.append(f"layers.{li}.input_layernorm.weight")
        names.append(f"layers.{li}.post_attention_layernorm.weight")
    names.append("norm.weight")
    return names


@torch.no_grad()
def llama_norm_input_second_moments(teacher, calib, *, device=None) -> Tensor:
    """``E[h h^T]`` at the input of *each* RMSNorm: a ``(2L+1, d, d)`` stack.

    `llama_residual_second_moment` pools every residual state into one matrix. That is the
    right object for choosing a *single shared* basis ``V``, but it is the wrong object for
    the norm gains, which are ``2L+1`` *separate* scalars sitting at ``2L+1`` different
    points in the network. The residual stream's energy and its alignment with ``V`` both
    change sharply with depth -- most sharply between the raw embedding and everything after
    it -- and the pooled moment, being dominated by the high-norm deep layers, describes none
    of them well. Measured on ``JackFram/llama-160m`` at 3.07x: the single pooled gain is
    **39% too large at layer 0's norms** and 1-5% off at the other 23.

    Memory is ``(2L+1) * d^2 * 4`` bytes (59 MB on llama-160m; 1.7 GB on a 2560-wide, 32-layer
    teacher). :attr:`substill.LRDConfig.per_norm_gain` turns this off and falls back to the
    single pooled gain when that does not fit.

    Accumulated in **fp32**, unlike `llama_residual_second_moment`'s fp64. The pooled moment is
    eigendecomposed to choose the basis, where conditioning matters; these are only ever
    contracted to the trace ratio ``<S_l, V V^T> / tr(S_l)``, whose fp32 error is ~1e-6 --
    irrelevant to a gain, and worth halving a transient that would otherwise be 3.4 GB on a
    2.7B teacher.
    """
    dev = resolve_device(teacher, device)
    d = int(teacher.config.hidden_size)
    names = norm_param_names(teacher)
    acc = torch.zeros(len(names), d, d, dtype=torch.float32, device=dev)
    n = torch.zeros(len(names), dtype=torch.float64, device=accum_device(dev))
    keep: list[Tensor] = []  # the current batch's real-token mask, set before each forward

    def mk(i):
        def pre(_m, inp):
            x = inp[0].detach().to(dev).float().reshape(-1, d)
            if keep:
                x = x[keep[0]]
            with _full_precision(x.device):  # hooks run inside the caller's autocast
                acc[i] += x.T @ x
            n[i] += x.shape[0]

        return pre

    mods = [
        m
        for layer in teacher.model.layers
        for m in (layer.input_layernorm, layer.post_attention_layernorm)
    ]
    mods.append(teacher.model.norm)
    hooks = [m.register_forward_pre_hook(mk(i)) for i, m in enumerate(mods)]
    try:
        with eval_mode(teacher):
            for b in calib:
                mask = attention_mask_of(b)
                keep[:] = [] if mask is None else [mask.to(dev).bool().reshape(-1)]
                calib_forward(teacher, b, dev)
    finally:
        for h in hooks:
            h.remove()
    return acc / n.clamp_min(1).float().to(dev).view(-1, 1, 1)


@torch.no_grad()
def llama_balanced_second_moment(teacher, calib, *, device=None) -> Tensor:
    """``E[h h^T]`` pooled over the residual stream with each layer weighted **equally**.

    `llama_residual_second_moment` *sums* the raw second moment of every residual state. But a
    transformer's residual norm grows steeply with depth -- often by an order of magnitude -- and
    a sum is dominated by its largest terms. So the "activation covariance" the whole
    subspace-compression literature (and this library) computes is, in effect, the covariance of
    the **last few layers**, and the shared basis it induces barely sees the early ones. Measured
    on ``JackFram/llama-160m`` at 3.07x: the resulting PCA basis retains **97.8% of the pooled
    energy but only ~51% of the embedding's**.

    Nothing about that is intended. It is an artifact of adding together quantities with wildly
    different scales. Normalizing each layer's moment by its own trace before averaging asks the
    question that was meant all along -- *which subspace serves every layer* -- and it is a
    one-line change:

        S_balanced = mean_l  S_l / tr(S_l)

    It is worth more than any other single fix in ``docs/learned_restriction.md`` §9-§11: the
    absorbed init improves 4.6x (17,529 -> 3,840 PPL), and the **frozen-basis baseline** gains
    **4.5 PPL** of final quality (79.46 -> 74.94, n=3), which is most of the margin LRD's entire
    Stiefel machinery was reported to buy. See §11.

    Uses the ``2L+1`` norm inputs as its sample of the stream (the points the student's geometry
    actually cares about), so it costs the same pass as `llama_norm_input_second_moments`.
    """
    return balance_second_moments(llama_norm_input_second_moments(teacher, calib, device=device))


def balance_second_moments(norm_S: Tensor) -> Tensor:
    """``mean_l S_l / tr(S_l)`` over a ``(L, d, d)`` stack: each layer's moment gets one vote."""
    tr = norm_S.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-12)
    return (norm_S / tr.view(-1, 1, 1)).mean(0)


@torch.no_grad()
def rms_gain(S: Tensor, V: Tensor) -> float:
    """Constant to put in the student's RMSNorm weights.

    The student normalizes by ``rms(V^T h) = ||V^T h|| / sqrt(k)``; the absorbed weights
    were derived assuming the input is ``V^T (h / rms(h))``, i.e. ``V^T h * sqrt(d)/||h||``.
    The two differ by ``sqrt(d/k) * ||V^T h|| / ||h||``, a per-token factor
    ``sqrt(d/k) * sqrt(rho_t)`` with ``rho_t`` the token's retained energy fraction. A
    scale-only norm can hold one constant, and this returns ``sqrt(d/k) * sqrt(rho)`` with
    ``rho = tr(V^T S V) / tr(S)`` the *pooled* fraction: an energy-weighted average, so
    high-norm tokens count more than in the per-token mean of ``sqrt(rho_t)``. The two agree
    when ``rho_t`` barely varies; where a few tokens carry outsized norms (llama-160m's
    layer-6 input) the pooled gain is a few percent larger. Applied identically to every
    basis, so it cannot favor one.
    """
    d, k = V.shape
    rho = float(torch.trace(V.T @ S @ V) / torch.trace(S).clamp_min(1e-12))
    return (d / k) ** 0.5 * rho**0.5


@torch.no_grad()
def build_narrow_llama(teacher, k: int, interm: int, n_head: int, n_kv: int):
    """Construct an empty narrowed model of the teacher's class with the given geometry.

    The config starts from the teacher's, so everything that is not a width carries over:
    RoPE scaling (Llama-3.x's ``llama3`` rope type), the bos/eos/pad token ids that
    ``generate()`` stops on, the norm epsilon, the activation, a Mistral teacher's sliding
    window, and whether the projections carry biases. A Mistral teacher gets a Mistral student.
    """
    return student_like(
        teacher,
        hidden_size=int(k),
        intermediate_size=int(interm),
        num_attention_heads=int(n_head),
        num_key_value_heads=int(n_kv),
        head_dim=head_dim_of(teacher.config),
        tie_word_embeddings=False,
    )


@torch.no_grad()
def absorb_llama(
    teacher,
    student,
    V: Tensor,
    interm_bases: list[Tensor],
    *,
    norm_gain: float | dict[str, float] = 1.0,
) -> None:
    """``W_s = V_out^T W V_in`` for every weight of a narrow Llama.

    ``teacher`` must already be gamma-folded. Attention heads are kept whole: the student
    inherits the teacher's first ``n_head`` heads (and first ``n_kv`` kv-heads), which is
    the arbitrary choice `docs/init_findings.md` §9a-9b found no rule beats. Taking both as
    *prefixes* is what makes the query/kv pairing survive -- but only when the student keeps
    the teacher's group size, which `check_head_geometry` enforces.

    Biases follow their weights (a q/k/v bias keeps its head rows, an output bias is projected
    onto ``V``), and Qwen3's per-head ``q_norm``/``k_norm`` are copied as they are.
    """
    dev = V.device
    V = V.float()
    t, s = teacher, student
    tc, sc = t.config, s.config
    head_dim = head_dim_of(tc)
    nh, nkv = int(sc.num_attention_heads), int(sc.num_key_value_heads)
    check_head_geometry(t, nh, nkv)
    q_rows, kv_rows = nh * head_dim, nkv * head_dim

    s.model.embed_tokens.weight.data.copy_(t.model.embed_tokens.weight.detach().to(dev).float() @ V)
    s.lm_head.weight.data.copy_(t.lm_head.weight.detach().to(dev).float() @ V)

    def w(lin):
        return lin.weight.detach().to(dev).float()

    def b(lin):
        return lin.bias.detach().to(dev).float()

    for i, (tl, sl) in enumerate(zip(t.model.layers, s.model.layers, strict=True)):
        E = interm_bases[i].to(dev).float()  # (t_interm, s_interm) selection
        ta, sa = tl.self_attn, sl.self_attn
        # q/k/v: (out, in) -> keep leading head rows, project input columns onto V
        sa.q_proj.weight.data.copy_(w(ta.q_proj)[:q_rows] @ V)
        sa.k_proj.weight.data.copy_(w(ta.k_proj)[:kv_rows] @ V)
        sa.v_proj.weight.data.copy_(w(ta.v_proj)[:kv_rows] @ V)
        # o_proj: (d, n_head*head_dim) -> project output onto V, keep the same head cols
        sa.o_proj.weight.data.copy_(V.T @ w(ta.o_proj)[:, :q_rows])
        # Biases (Qwen2's q/k/v; `attention_bias`) follow their rows; whole heads are kept, so
        # Qwen3's per-head q_norm/k_norm carry over as they are.
        for name, rows in (("q_proj", q_rows), ("k_proj", kv_rows), ("v_proj", kv_rows)):
            if ta.get_submodule(name).bias is not None:
                sa.get_submodule(name).bias.data.copy_(b(ta.get_submodule(name))[:rows])
        if ta.o_proj.bias is not None:
            sa.o_proj.bias.data.copy_(V.T @ b(ta.o_proj))
        for name in ("q_norm", "k_norm"):
            if hasattr(ta, name):
                sa.get_submodule(name).weight.data.copy_(ta.get_submodule(name).weight.detach())

        tm, sm = tl.mlp, sl.mlp
        sm.gate_proj.weight.data.copy_(E.T @ w(tm.gate_proj) @ V)
        sm.up_proj.weight.data.copy_(E.T @ w(tm.up_proj) @ V)
        sm.down_proj.weight.data.copy_(V.T @ w(tm.down_proj) @ E)
        if tm.gate_proj.bias is not None:  # `mlp_bias`
            sm.gate_proj.bias.data.copy_(E.T @ b(tm.gate_proj))
            sm.up_proj.bias.data.copy_(E.T @ b(tm.up_proj))
            sm.down_proj.bias.data.copy_(V.T @ b(tm.down_proj))

        # Norms are affine-free after the gamma fold; `norm_gain` restores the scale the
        # truncated stream loses (see `rms_gain`). A dict gives each norm its own gain, the
        # scale its *own* input distribution loses (see `llama_norm_input_second_moments`);
        # a float applies one pooled gain to all of them.
        sl.input_layernorm.weight.data.fill_(
            _gain_at(norm_gain, f"layers.{i}.input_layernorm.weight")
        )
        sl.post_attention_layernorm.weight.data.fill_(
            _gain_at(norm_gain, f"layers.{i}.post_attention_layernorm.weight")
        )
    s.model.norm.weight.data.fill_(_gain_at(norm_gain, "norm.weight"))


def _gain_at(norm_gain: float | dict[str, float], name: str) -> float:
    return float(norm_gain[name] if isinstance(norm_gain, dict) else norm_gain)

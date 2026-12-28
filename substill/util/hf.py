"""Small readers for Hugging Face model configs, shared by the Llama-family code paths."""

from __future__ import annotations

import copy


def head_dim_of(config) -> int:
    """Per-head width: the config's ``head_dim`` when set, else ``hidden_size // num_heads``.

    Most Llama-family checkpoints have ``head_dim * num_attention_heads == hidden_size``, but
    some (Mistral-Nemo, Qwen3) set ``head_dim`` independently, and deriving it from the hidden
    size then slices the wrong rows out of ``q_proj``.
    """
    head_dim = getattr(config, "head_dim", None)
    if head_dim:
        return int(head_dim)
    return int(config.hidden_size) // int(config.num_attention_heads)


def student_like(teacher, **sizes):
    """An untrained model of the teacher's own class: the teacher's config with ``sizes`` changed.

    Everything that is not a size carries over (RoPE scaling, bos/eos/pad ids, norm epsilon,
    activation, sliding window, dropout, eager or SDPA attention), and a Mistral or Qwen2
    teacher gets a Mistral or Qwen2 student. Pass every size that differs, including
    ``head_dim`` when the head count changes.
    """
    config = copy.deepcopy(teacher.config)
    fields = config.to_dict()
    # transformers 4.x lists _attn_implementation_autoset without the choice it marks as made,
    # which would leave the student on eager attention.
    for key in (
        "_name_or_path",
        "transformers_version",
        "architectures",
        "_attn_implementation_autoset",
    ):
        fields.pop(key, None)
    if "num_hidden_layers" in sizes:
        fields.pop("layer_types", None)  # per-layer lists re-derive from the new depth
    fields.update(sizes)
    student_config = type(config)(**fields)
    attn = getattr(config, "_attn_implementation", None)
    if attn in ("eager", "sdpa"):  # flash kernels need a half-precision GPU model; a new one isn't
        student_config._attn_implementation = attn
    return type(teacher)(student_config)

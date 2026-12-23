"""Small readers for Hugging Face model configs, shared by the Llama-family code paths."""

from __future__ import annotations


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

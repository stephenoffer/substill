"""What kind of model a network is, so a function can use the settings measured on that kind.

A function that takes ``kind=None`` asks :func:`model_kind` and uses the defaults measured on
that kind of model. Any argument passed explicitly wins over those defaults, and passing
``kind`` skips the guess.
"""

from __future__ import annotations

from typing import Literal

from torch import nn

Kind = Literal["language", "vision", "policy"]
KINDS: tuple[Kind, ...] = ("language", "vision", "policy")


def model_kind(model: nn.Module) -> Kind | None:
    """Guess whether ``model`` is a language model, a vision model or a robot policy.

    The checks, in order:

    1. A robot policy: a LeRobot policy, or a class whose name contains ``Policy``, ``VLA`` or
       ``ActionPrediction``.
    2. None for a model with both a text and a vision tower (CLIP, LLaVA, Gemma 3's multimodal
       model): its kind is not one of the three.
    3. A vision model: a timm or torchvision model, or a Hugging Face model whose config gives
       ``num_channels`` and no ``vocab_size``.
    4. A language model: a generative one, whose class name contains ``ForCausalLM`` or
       ``LMHeadModel`` (Mamba and mixture-of-experts models included). Any other model with a
       Hugging Face ``vocab_size``, such as an encoder classifier, is None.
    5. Otherwise the first embedding or convolution in ``model.modules()``: an ``nn.Conv2d`` or
       ``nn.Conv3d`` means a vision model; an ``nn.Embedding`` means a language model when the
       last ``nn.Linear`` predicts that embedding's vocabulary.

    Args:
        model: Any network.

    Returns:
        ``"language"``, ``"vision"``, ``"policy"``, or ``None`` when no check applies.
    """
    cls = type(model)
    where = " ".join(c.__module__ for c in cls.__mro__)
    if "lerobot" in where or any(s in cls.__name__ for s in ("Policy", "VLA", "ActionPrediction")):
        return "policy"
    config = getattr(model, "config", None)
    if hasattr(config, "text_config") and hasattr(config, "vision_config"):
        return None
    if cls.__module__.startswith(("timm.", "torchvision.models")):
        return "vision"
    if getattr(config, "num_channels", None) and getattr(config, "vocab_size", None) is None:
        return "vision"
    if "ForCausalLM" in cls.__name__ or "LMHeadModel" in cls.__name__:
        return "language"
    if getattr(config, "vocab_size", None):
        return None
    layers = (nn.Embedding, nn.Conv1d, nn.Conv2d, nn.Conv3d)
    first = next((m for m in model.modules() if isinstance(m, layers)), None)
    if isinstance(first, (nn.Conv2d, nn.Conv3d)):
        return "vision"
    if isinstance(first, nn.Embedding):
        heads = [m for m in model.modules() if isinstance(m, nn.Linear)]
        if heads and heads[-1].out_features == first.num_embeddings:
            return "language"
    return None

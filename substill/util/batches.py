"""One way to handle the batches and outputs a training or calibration loop meets.

Loaders hand over a mapping (``{"input_ids": ..., "attention_mask": ..., "labels": ...}``: a
dict or a Hugging Face ``BatchEncoding``), a bare tensor of token ids, or a tuple such as a
``TensorDataset`` row ``(input_ids, attention_mask)``. Models return an HF output with
``.logits``, a tensor, or a tuple. These helpers give every caller the same answer for each
shape.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch import Tensor

IGNORE_INDEX = -100


def to_device(batch, device, dtype: torch.dtype | None = None):
    """Move a batch's tensors to ``device``, and its floating-point ones to ``dtype`` if given.

    Any mapping comes back as a plain dict.
    """

    def move(v):
        if not isinstance(v, Tensor):
            return v
        return v.to(device, dtype) if dtype is not None and v.is_floating_point() else v.to(device)

    if isinstance(batch, Mapping):
        return {k: move(v) for k, v in batch.items()}
    if isinstance(batch, (tuple, list)):
        return tuple(move(b) for b in batch)
    return move(batch)


def _tuple_mask(batch) -> Tensor | None:
    """The attention mask of a tuple batch: its second item, when shaped like the ids."""
    if len(batch) > 1 and isinstance(batch[1], Tensor) and batch[1].shape == batch[0].shape:
        return batch[1]
    return None


def run(model, batch):
    """Call ``model`` on a batch.

    A dict is passed by name (``model(**batch)``), a tensor as the only argument. A tuple or
    list is read as ``(input_ids, attention_mask, ...)``: the mask goes by name, because HF
    models disagree on positional order (GPT-2's second argument is ``past_key_values``).
    Later items, and a second item that isn't a mask (``(images, labels)``), are not passed.
    """
    if isinstance(batch, Mapping):
        return model(**batch)
    if isinstance(batch, (tuple, list)):
        mask = _tuple_mask(batch)
        return model(batch[0]) if mask is None else model(batch[0], attention_mask=mask)
    return model(batch)


def logits_of(output) -> Tensor:
    """The logits of a model output: ``.logits``, the tensor itself, or a tuple's first item."""
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, Tensor):
        return output
    if isinstance(output, (tuple, list)) and output:
        return output[0]
    raise TypeError(f"model output has no logits: {type(output).__name__}")


def attention_mask_of(batch) -> Tensor | None:
    """The attention mask of a mapping or tuple batch (see :func:`run`), or ``None``."""
    if isinstance(batch, Mapping):
        return batch.get("attention_mask")
    if isinstance(batch, (tuple, list)):
        return _tuple_mask(batch)
    return None


def next_token_mask(batch) -> Tensor | None:
    """``(..., T - 1)`` booleans for ``logits[..., :-1, :]``: the position and the next are real.

    The logits at a padding position predict from no real context, even where the next token is
    real (the first token after left padding), so both ends of a pair must be real tokens.
    ``None`` when the batch carries no attention mask.
    """
    mask = attention_mask_of(batch)
    return None if mask is None else (mask[..., :-1] != 0) & (mask[..., 1:] != 0)


def labels_of(batch) -> Tensor | None:
    """Next-token targets for a batch, with padding set to ``IGNORE_INDEX``.

    A dict's ``labels`` are used as given. Without them, ``input_ids`` are the targets, and
    positions the ``attention_mask`` marks as padding are ignored. A tuple's first item and a
    bare tensor are token ids. A target whose previous position is padding is ignored too, as in
    :func:`next_token_mask`. Returns ``None`` when the batch holds no token ids.
    """
    mask = attention_mask_of(batch)
    if isinstance(batch, Mapping):
        labels = batch.get("labels", batch.get("input_ids"))
        if labels is None:
            return None
    elif isinstance(batch, (tuple, list)):
        if not batch or not isinstance(batch[0], Tensor):
            return None
        labels = batch[0]
    elif isinstance(batch, Tensor):
        return batch
    else:
        return None
    if mask is None or mask.shape != labels.shape:
        return labels
    if not (isinstance(batch, Mapping) and "labels" in batch):
        labels = labels.masked_fill(mask == 0, IGNORE_INDEX)
    prev_pad = torch.zeros_like(mask, dtype=torch.bool)
    prev_pad[..., 1:] = mask[..., :-1] == 0
    return labels.masked_fill(prev_pad, IGNORE_INDEX)


def shift_ce(logits: Tensor, labels: Tensor, ignore_index: int = IGNORE_INDEX) -> Tensor:
    """Next-token cross-entropy: logits at position ``t`` predict ``labels[t + 1]``."""
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=ignore_index,
    )


__all__ = [
    "IGNORE_INDEX",
    "attention_mask_of",
    "labels_of",
    "logits_of",
    "next_token_mask",
    "run",
    "shift_ce",
    "to_device",
]

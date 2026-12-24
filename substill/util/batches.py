"""One way to handle the batches and outputs a training or calibration loop meets.

Loaders hand over a mapping (``{"input_ids": ..., "attention_mask": ..., "labels": ...}``: a
dict or a Hugging Face ``BatchEncoding``), a bare tensor of token ids, or a tuple such as a
``TensorDataset`` row ``(input_ids, attention_mask)``. Models return an HF output with
``.logits``, a tensor, or a tuple. These helpers give every caller the same answer for each
shape.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch.nn.functional as F
from torch import Tensor

IGNORE_INDEX = -100


def to_device(batch, device):
    """Move a batch's tensors to ``device``. Any mapping comes back as a plain dict."""
    if isinstance(batch, Mapping):
        return {k: (v.to(device) if isinstance(v, Tensor) else v) for k, v in batch.items()}
    if isinstance(batch, (tuple, list)):
        return tuple(b.to(device) if isinstance(b, Tensor) else b for b in batch)
    if isinstance(batch, Tensor):
        return batch.to(device)
    return batch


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


def labels_of(batch) -> Tensor | None:
    """Next-token targets for a batch, with padding set to ``IGNORE_INDEX``.

    A dict's ``labels`` are used as given. Without them, ``input_ids`` are the targets, and
    positions the ``attention_mask`` marks as padding are ignored. A tuple's first item and a
    bare tensor are token ids. Returns ``None`` when the batch holds no token ids.
    """
    if isinstance(batch, Mapping):
        if "labels" in batch:
            return batch["labels"]
        ids = batch.get("input_ids")
        if ids is None:
            return None
        mask = batch.get("attention_mask")
        return ids if mask is None else ids.masked_fill(mask == 0, IGNORE_INDEX)
    if isinstance(batch, (tuple, list)):
        if not batch or not isinstance(batch[0], Tensor):
            return None
        mask = _tuple_mask(batch)
        return batch[0] if mask is None else batch[0].masked_fill(mask == 0, IGNORE_INDEX)
    if isinstance(batch, Tensor):
        return batch
    return None


def shift_ce(logits: Tensor, labels: Tensor, ignore_index: int = IGNORE_INDEX) -> Tensor:
    """Next-token cross-entropy: logits at position ``t`` predict ``labels[t + 1]``."""
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=ignore_index,
    )


__all__ = ["IGNORE_INDEX", "labels_of", "logits_of", "run", "shift_ce", "to_device"]

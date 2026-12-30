"""Argument checks shared by the public entry points."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, get_args


def check_choice(name: str, value: object, choices: Any) -> None:
    """Raise ``ValueError`` unless ``value`` is one of a ``Literal`` type's values."""
    allowed = get_args(choices)
    if value not in allowed:
        raise ValueError(f"{name} must be one of {', '.join(map(repr, allowed))}; got {value!r}")


def check_reiterable(name: str, loader: object) -> None:
    """Raise ``TypeError`` if ``loader`` is a one-shot iterator, which a cycling loop exhausts."""
    if isinstance(loader, Iterator):
        raise TypeError(
            f"{name} must be re-iterable, such as a list or a DataLoader; a "
            f"{type(loader).__name__} runs out after one pass"
        )


__all__ = ["check_choice", "check_reiterable"]

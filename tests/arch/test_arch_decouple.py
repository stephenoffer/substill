"""Tests for the `arch_multiplier` knob in `profiles_to_stage_widths`."""

from __future__ import annotations

import torch

from substill.profiling.svd_analysis import (
    LayerProfile,
)


def _mk_profile(channels: int, rank: int) -> LayerProfile:
    return LayerProfile(
        name=f"layer_{channels}",
        eigenvalues=torch.linspace(float(channels), 0.1, channels),
        principal_components=torch.eye(channels)[:, :rank],
        effective_rank=rank,
        total_channels=channels,
        compression_ratio=rank / channels,
        source="output",
    )

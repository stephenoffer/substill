"""Experimental tools: anything here may change or disappear in any release.

Two ways to add capacity that a distilled student is missing (``docs/capacity.md``):

* **Attention routes:** shared-query attention at a fixed parameter budget, fitted to a
  final-output metric. Built for the action experts of vision-language-action policies.
* **Prefix copy route:** an output correction, for undertrained language-model students, that
  copies from the prefix.

Import it explicitly::

    from substill import experimental
"""

from __future__ import annotations

from .compression.capacity import (
    RouteBudget,
    RouteSpectrum,
    SharedQuery,
    allocate_ranks,
    euler_adjoint_metric,
    route_budget,
    route_spectrum,
    synthesize_routes,
)
from .compression.prefix import (
    PrefixDesign,
    fit_prefix,
    prefix_design,
    prefix_step,
    preserve_prefix_mass,
    set_prefix_mass,
    sparse_gain,
)

__all__ = [
    # --- Attention routes ---
    "SharedQuery",
    "RouteBudget",
    "RouteSpectrum",
    "route_budget",
    "route_spectrum",
    "synthesize_routes",
    "allocate_ranks",
    "euler_adjoint_metric",
    # --- Prefix copy route ---
    "PrefixDesign",
    "prefix_design",
    "fit_prefix",
    "prefix_step",
    "preserve_prefix_mass",
    "set_prefix_mass",
    "sparse_gain",
]

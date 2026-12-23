"""Deprecated import alias for :mod:`substill`.

The package was renamed ``fasd`` -> ``substill`` in v0.4. ``import fasd`` still resolves
to :mod:`substill` (including submodules such as ``fasd.lrd``) but emits a
:class:`DeprecationWarning`; update imports to ``import substill``. The alias will be
removed in a future release.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
import warnings

warnings.warn(
    "The 'fasd' package was renamed to 'substill'. Import 'substill' instead; "
    "the 'fasd' alias will be removed in a future release.",
    DeprecationWarning,
    stacklevel=2,
)


class _SubmoduleAlias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Resolve ``fasd.<sub>`` to the already-imported ``substill.<sub>`` module object.

    Without it, Python finds ``fasd.lrd`` through ``substill.__path__`` and executes
    ``substill/lrd.py`` a second time, so ``fasd.lrd.LRDConfig is not substill.LRDConfig``.
    """

    def find_spec(self, name, path=None, target=None):
        if name.startswith("fasd."):
            return importlib.util.spec_from_loader(name, self)
        return None

    def create_module(self, spec):
        return importlib.import_module("substill" + spec.name[len("fasd") :])

    def exec_module(self, module):
        pass


if not any(isinstance(f, _SubmoduleAlias) for f in sys.meta_path):
    sys.meta_path.insert(0, _SubmoduleAlias())

# Re-point 'fasd' (and every 'fasd.<sub>' path) at the real package so existing imports
# keep working unchanged.
sys.modules[__name__] = importlib.import_module("substill")

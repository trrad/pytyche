"""Static visualization primitives for pytyche result objects.

Five matplotlib-backed primitives: ``plot_cells``, ``plot_policy_tree``,
``plot_segment_intervals``, ``plot_calibration``, and
``experiment_evolution_gif``.  Each static primitive accepts an optional
``ax`` for subplot composition and returns the axes it drew into.

matplotlib resolves lazily via PEP 562: importing this package (or
``pytyche``) does not pay the matplotlib import cost — the host module
loads on first attribute access.
"""

from typing import TYPE_CHECKING

_LAZY: dict[str, str] = {
    "plot_cells": "pytyche.viz._cells",
    "plot_policy_tree": "pytyche.viz._policy_tree",
    "plot_segment_intervals": "pytyche.viz._segments",
    "plot_calibration": "pytyche.viz._calibration",
    "experiment_evolution_gif": "pytyche.viz._gif",
}

if TYPE_CHECKING:
    from pytyche.viz._calibration import plot_calibration  # noqa: F401
    from pytyche.viz._cells import plot_cells  # noqa: F401
    from pytyche.viz._gif import experiment_evolution_gif  # noqa: F401
    from pytyche.viz._policy_tree import plot_policy_tree  # noqa: F401
    from pytyche.viz._segments import plot_segment_intervals  # noqa: F401


def __getattr__(name: str):
    import importlib

    module_path = _LAZY.get(name)
    if module_path is None:
        raise AttributeError(f"module 'pytyche.viz' has no attribute {name!r}")
    value = getattr(importlib.import_module(module_path), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(__all__) | set(globals()))


__all__ = [
    "experiment_evolution_gif",
    "plot_calibration",
    "plot_cells",
    "plot_policy_tree",
    "plot_segment_intervals",
]

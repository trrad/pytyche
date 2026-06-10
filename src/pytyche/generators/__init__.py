"""Programmatic DGP generator surface (``pytyche.generators``).

The canonical registries live in :mod:`pytyche.generators.scenarios`
(``TEMPLATES`` / ``PROFILES``); new templates are added by registration,
not by hardcoded branches.

For notebook and tutorial ergonomics, every registered template name is
also reachable as a callable attribute on this module:
``pytyche.generators.<name>(...)`` is syntactic sugar resolving to
``TEMPLATES["<name>"](...)`` — same function object, same kwargs, same
return value. The dict-access form remains canonical for registration,
iteration, and dynamic lookup. Attribute names match the dict keys
exactly; unknown names raise ``AttributeError`` pointing at the registry.
"""


def __getattr__(name: str):
    from pytyche.generators.scenarios import TEMPLATES

    template = TEMPLATES.get(name)
    if template is None:
        raise AttributeError(
            f"module 'pytyche.generators' has no attribute {name!r}; "
            "registered template names are available via "
            "pytyche.TEMPLATES.keys()"
        )
    return template

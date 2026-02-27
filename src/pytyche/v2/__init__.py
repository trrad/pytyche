"""v2 contract surface for pytyche analysis pipeline.

This package defines the typed contract types that serve as the foundation
for the v2 analysis pipeline. All types are frozen dataclasses with precise
field types — no ``dict[str, Any]`` escape hatches.

The contracts encode a four-level containment chain::

    Visitor → Variant → Experiment → Program

with **Segment** as a cross-cutting partitioning lens applied over visitor
sets at any scope.

See ``contracts.py`` for type definitions, ``validation.py`` for runtime
validators.
"""

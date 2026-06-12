"""Freeze helper for :class:`~pytyche.contracts.ObservedExperimentData`.

Provides :func:`freeze_observed`, which stashes a snapshot of observed data
on posterior result objects.  Three modes control the copy depth:

- ``"view"`` (default): zero-copy read-only view — shared buffers, mutation
  through the stashed clone raises ``ValueError``.
- ``"deep"``: ``copy.deepcopy`` — bit-independent, full memory cost.
- ``"ref"``: identity — no copy, no protection.

JAX arrays are immutable by construction and would pass through every mode
unchanged.  No current :class:`~pytyche.contracts.ObservedExperimentData`
field carries a JAX array, so this is a vacuous note: task 4.4 is closed as
a no-op because the contract type carries only pandas DataFrames and Python
scalars.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Literal

import pandas as pd

from pytyche.contracts import (
    ObservedExperimentData,
    VariantData,
)


def freeze_observed(
    observed: ObservedExperimentData,
    mode: Literal["view", "deep", "ref"] = "view",
) -> ObservedExperimentData:
    """Return a snapshot of *observed* for stashing on a posterior result.

    The three modes give callers control over the copy-depth trade-off:

    - ``"view"`` (default): Rebuilds each ``VariantData.visitors`` DataFrame
      over read-only numpy views of the original columns — zero data-buffer
      copy (``np.shares_memory`` holds for numeric columns), but in-place
      mutation through the clone raises ``ValueError: assignment destination
      is read-only``.  Does NOT protect against mutation through the original
      *observed* handle (shared buffers mean both sides see the change).
    - ``"deep"``: ``copy.deepcopy(observed)`` — bit-independent forever;
      doubles the memory cost of the input data.
    - ``"ref"``: Returns *observed* unchanged (identity).  No copy overhead;
      no mutation protection on either side.

    JAX arrays are immutable by construction and pass through every mode
    unchanged.  No current :class:`~pytyche.contracts.ObservedExperimentData`
    field carries a JAX array (task 4.4 is vacuous).

    Args:
        observed: The experiment data to snapshot.
        mode: Copy depth — ``"view"``, ``"deep"``, or ``"ref"``.

    Returns:
        A snapshot of *observed* at the requested copy depth.

    Raises:
        ValueError: If *mode* is not one of ``"view"``, ``"deep"``, ``"ref"``.
    """
    if mode == "ref":
        return observed

    if mode == "deep":
        return copy.deepcopy(observed)

    if mode != "view":
        raise ValueError(
            f"freeze_observed: mode must be one of 'view', 'deep', 'ref'; "
            f"got {mode!r}"
        )

    # mode == "view": rebuild each visitors DataFrame over read-only views of
    # the original column arrays.  Column ORDER is preserved by iterating
    # variant.visitors.columns directly.  A fresh RangeIndex is acceptable
    # (row count matches, so VariantData.__post_init__ revalidation passes).
    frozen_variants: list[VariantData] = []
    for variant in observed.variants:
        cols: dict[str, object] = {}
        for col_name in variant.visitors.columns:
            arr = variant.visitors[col_name].to_numpy(copy=False).view()
            arr.setflags(write=False)
            cols[col_name] = arr
        frozen_df = pd.DataFrame(cols, copy=False)
        frozen_variants.append(dataclasses.replace(variant, visitors=frozen_df))

    return dataclasses.replace(observed, variants=frozen_variants)

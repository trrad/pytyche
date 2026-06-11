"""Policy-tree rendering."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import sklearn.tree
from matplotlib.axes import Axes

from pytyche._internal.extraction import extract_fit_arrays

if TYPE_CHECKING:
    from pytyche.analysis import PolicyTreeResult


def plot_policy_tree(
    tree_policy: PolicyTreeResult, ax: Axes | None = None
) -> Axes:
    """Render the fitted policy tree with readable split and leaf labels.

    Splits are labeled with the extraction-adapter feature names (the
    encoding the tree was fit on); leaves with the recommended variant
    name.

    Args:
        tree_policy: A fitted :class:`~pytyche.analysis.PolicyTreeResult`.
        ax: Existing axes to draw into; ``None`` creates a new figure.

    Returns:
        The axes containing the rendered tree-node annotations.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 6))
    observed = tree_policy.observed
    feature_names = list(extract_fit_arrays(observed).feature_names)
    variant_names = (observed.control_name, *observed.treatment_names)
    class_names = [
        variant_names[int(label)] for label in tree_policy.tree.classes_
    ]
    sklearn.tree.plot_tree(
        tree_policy.tree,
        feature_names=feature_names,
        class_names=class_names,
        impurity=False,
        filled=True,
        ax=ax,
    )
    return ax

"""PolicyTreeResult — the frozen output of ``posterior.fit_policy_tree(...)``.

The v0.2 tree data model is sklearn-direct: ``PolicyTreeResult.tree`` is a
``sklearn.tree.DecisionTreeClassifier``.  A future change may swap this for
a pytyche wrapper preserving the same predict / decision_path surface; until
persistence lands, sklearn-direct holds (see the l2-power-user-api design,
"PolicyTreeResult and the tree data model").
"""

from __future__ import annotations

import dataclasses

from sklearn.tree import DecisionTreeClassifier

from pytyche.contracts import DiscoveredSegment, ObservedExperimentData


@dataclasses.dataclass(frozen=True)
class PolicyTreeResult:
    """Policy-tree segmentation output.  Tight — no optional fields.

    Produced by ``posterior.fit_policy_tree(...)``.  The tree partitions
    feature space; treatment metadata (allocations, stability) is per-leaf
    data layered on top, keyed by sklearn leaf id.

    Level: experiment.

    Fields:
        tree: The fitted policy tree partitioning feature space
            (sklearn-direct for v0.2).
        segments: One ``DiscoveredSegment`` per leaf, ordered by leaf id —
            ``segments[i].id == sorted(allocation_map.keys())[i]``.
        allocation_map: Leaf id → per-variant Thompson weight dict; each
            leaf's weights sum to 1.0 within 1e-6.
        stability_scores: Leaf id → bootstrap-replicability score (the
            fraction of bootstrap tree refits in which some leaf has
            Jaccard overlap >= 0.5 with the leaf's member set).  Keyed
            exactly by the allocation_map leaves.
        observed: The observed data the underlying posterior was fit on
            (shared reference to ``posterior.observed``; no re-cloning).
    """

    tree: DecisionTreeClassifier
    segments: list[DiscoveredSegment]
    allocation_map: dict[int, dict[str, float]]
    stability_scores: dict[int, float]
    observed: ObservedExperimentData

    def __post_init__(self) -> None:
        for leaf_id, weights in self.allocation_map.items():
            total = sum(weights.values())
            if abs(total - 1.0) > 1e-6:
                raise ValueError(
                    f"PolicyTreeResult: allocation_map[{leaf_id}] weights "
                    f"must sum to 1.0 within 1e-6, got {total}"
                )
        segment_ids = [s.id for s in self.segments]
        leaf_ids = sorted(self.allocation_map.keys())
        if segment_ids != leaf_ids:
            raise ValueError(
                f"PolicyTreeResult: segments ids {segment_ids} must equal "
                f"the sorted allocation_map leaf ids {leaf_ids}"
            )
        if set(self.stability_scores.keys()) != set(self.allocation_map.keys()):
            raise ValueError(
                f"PolicyTreeResult: stability_scores keys "
                f"{sorted(self.stability_scores.keys())} must equal the "
                f"allocation_map leaf ids {leaf_ids}"
            )

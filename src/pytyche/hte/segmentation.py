"""
Policy tree segmentation — extract interpretable segments from a fitted causal forest.

extract_segments(result, X, ...) -> list[SegmentResult]

Uses econml's SingleTreePolicyInterpreter to fit a shallow decision tree on the
CATE surface, then extracts per-leaf segment statistics (GATE estimate, CI, size).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from econml.cate_interpreter import SingleTreePolicyInterpreter

from pytyche.contracts import SegmentResult
from pytyche.hte.estimation import CATEResult


def extract_segments(
    result: CATEResult,
    X: pd.DataFrame,
    max_depth: int = 2,
    min_segment_pct: float = 0.05,
    sample_treatment_costs: float = 0.0,
    ci_alpha: float = 0.05,
) -> list[SegmentResult]:
    """Extract interpretable segments from a fitted causal forest.

    Uses a SingleTreePolicyInterpreter to partition the feature space into
    segments with distinct treatment effects. For each leaf segment, computes
    the Group Average Treatment Effect (GATE) with confidence intervals.

    Args:
        result: Output of estimate_cates() with a fitted CausalForestDML.
        X: Dummy-encoded feature DataFrame (same as used for CATE fitting).
        max_depth: Maximum depth of the policy tree (controls segment count).
        min_segment_pct: Minimum segment size as fraction of total N. Segments
            smaller than this are filtered out.
        sample_treatment_costs: Per-sample treatment cost passed to the
            policy tree interpreter.
        ci_alpha: Significance level for GATE confidence intervals (default 0.05
            for 95% CI).

    Returns:
        List of SegmentResult objects, one per qualifying leaf segment.
    """
    total_n = len(X)
    X_values = X.values if hasattr(X, "values") else np.asarray(X)

    # 1. Fit the policy tree interpreter
    interpreter = SingleTreePolicyInterpreter(max_depth=max_depth)
    interpreter.interpret(
        result.estimator, X_values, sample_treatment_costs=sample_treatment_costs
    )

    tree = interpreter.tree_model_

    # 2. Assign each observation to a leaf
    leaf_ids = tree.apply(X_values)
    unique_leaves = np.unique(leaf_ids)

    # 3. Build feature rules for each leaf (encoded column names)
    encoded_leaf_rules = _extract_leaf_rules(tree, result.feature_names)

    # 3b. Decode one-hot rules to semantic rules using encoding metadata
    leaf_rules = {
        leaf_id: _decode_rules(rules, result.encoding_map, result.category_values)
        for leaf_id, rules in encoded_leaf_rules.items()
    }

    # 4. Compute per-leaf GATE statistics with proper group-level inference
    cate_predictions = result.cate_predictions

    segments: list[SegmentResult] = []
    for leaf_id in unique_leaves:
        mask = leaf_ids == leaf_id
        segment_size = int(mask.sum())
        segment_pct = segment_size / total_n

        if segment_pct < min_segment_pct:
            continue

        gate_estimate = float(cate_predictions[mask].mean())

        # Group-level CI via econml's population_summary — uses the estimator's
        # own variance model (honest splitting for CausalForestDML) rather than
        # averaging per-observation CI bounds (which is not statistically valid).
        leaf_inference = result.estimator.effect_inference(X_values[mask])
        summary = leaf_inference.population_summary()
        ci_bounds = summary.conf_int_mean(alpha=ci_alpha)
        gate_ci_low = float(np.asarray(ci_bounds[0]).item())
        gate_ci_high = float(np.asarray(ci_bounds[1]).item())

        rules = leaf_rules.get(leaf_id, {})
        description = _rules_to_description(rules)

        segments.append(
            SegmentResult(
                description=description,
                feature_rules=rules,
                gate_estimate=gate_estimate,
                gate_ci_low=gate_ci_low,
                gate_ci_high=gate_ci_high,
                segment_size=segment_size,
                segment_pct=segment_pct,
            )
        )

    return segments


def _extract_leaf_rules(
    tree: object, feature_names: list[str]
) -> dict[int, dict[str, dict[str, float]]]:
    """Extract the decision rules leading to each leaf node.

    Walks the sklearn tree structure to trace the path from root to each leaf,
    collecting the feature thresholds along the way.

    Returns:
        Mapping from leaf node ID to feature_rules dict.
        Each feature_rules dict maps feature name -> {operator: threshold}.
    """
    tree_ = tree.tree_
    features = tree_.feature
    thresholds = tree_.threshold
    children_left = tree_.children_left
    children_right = tree_.children_right

    # Build parent map and direction map
    n_nodes = tree_.node_count
    parent = np.full(n_nodes, -1, dtype=int)
    direction = np.full(n_nodes, 0, dtype=int)  # 0=root, -1=left, 1=right

    for node_id in range(n_nodes):
        left = children_left[node_id]
        right = children_right[node_id]
        if left != right:  # not a leaf
            parent[left] = node_id
            direction[left] = -1  # left child: feature <= threshold
            parent[right] = node_id
            direction[right] = 1  # right child: feature > threshold

    leaf_rules: dict[int, dict[str, dict[str, float]]] = {}

    for node_id in range(n_nodes):
        # Leaf nodes have children_left == children_right (both are TREE_LEAF = -1)
        if children_left[node_id] == children_right[node_id]:
            rules: dict[str, dict[str, float]] = {}
            current = node_id

            while parent[current] != -1:
                p = parent[current]
                feat_idx = features[p]
                thresh = float(thresholds[p])
                feat_name = feature_names[feat_idx] if feat_idx < len(feature_names) else f"feature_{feat_idx}"

                if direction[current] == -1:
                    # Went left: feature <= threshold
                    op = "<="
                else:
                    # Went right: feature > threshold
                    op = ">"

                if feat_name not in rules:
                    rules[feat_name] = {}
                rules[feat_name][op] = thresh

                current = p

            leaf_rules[node_id] = rules

    return leaf_rules


def _rules_to_description(rules: dict[str, Any]) -> str:
    """Convert feature rules to a human-readable description string.

    Handles both semantic rules (string equality) and numeric threshold rules.
    """
    if not rules:
        return "all observations"

    parts: list[str] = []
    for feature, value in sorted(rules.items()):
        if isinstance(value, str):
            parts.append(f"{feature} = {value}")
        elif isinstance(value, dict):
            for op, threshold in sorted(value.items()):
                parts.append(f"{feature} {op} {threshold:.4g}")
        else:
            parts.append(f"{feature} = {value}")

    return " AND ".join(parts)


def _decode_rules(
    encoded_rules: dict[str, dict[str, float]],
    encoding_map: dict[str, tuple[str, str]],
    category_values: dict[str, list[str]],
) -> dict[str, Any]:
    """Reverse-map one-hot encoded tree rules to semantic feature rules.

    For indicator columns created by ``pd.get_dummies(drop_first=True)``:
    - ``encoded_col > 0.5`` → ``{original_col: category_value}``
    - ``encoded_col <= 0.5`` → eliminates that category; if all non-dropped
      indicators are ``<= 0.5``, resolves to the dropped (first) category.

    Numeric features pass through unchanged.
    """
    if not encoding_map:
        return encoded_rules  # type: ignore[return-value]

    semantic: dict[str, Any] = {}

    # Group encoded indicator rules by their original column
    # Each entry: {orig_col: {"included": set, "excluded": set}}
    cat_groups: dict[str, dict[str, set[str]]] = {}

    for feat, ops in encoded_rules.items():
        if feat not in encoding_map:
            # Numeric feature — keep threshold rules as-is
            semantic[feat] = ops
            continue

        orig_col, cat_value = encoding_map[feat]
        if orig_col not in cat_groups:
            cat_groups[orig_col] = {"included": set(), "excluded": set()}

        if ">" in ops:
            cat_groups[orig_col]["included"].add(cat_value)
        elif "<=" in ops:
            cat_groups[orig_col]["excluded"].add(cat_value)

    # Resolve each categorical column to a single value
    for orig_col, group in cat_groups.items():
        all_cats = category_values.get(orig_col, [])
        dropped_cat = all_cats[0] if all_cats else None

        if group["included"]:
            # At least one indicator > 0.5 — this IS that category
            # (with proper one-hot encoding, at most one can be included)
            semantic[orig_col] = next(iter(group["included"]))
        elif group["excluded"]:
            # All indicators <= 0.5 — remaining candidates
            remaining = [c for c in all_cats if c not in group["excluded"]]
            if len(remaining) == 1:
                semantic[orig_col] = remaining[0]
            elif dropped_cat and dropped_cat not in group["excluded"]:
                # The dropped category is still possible — if all non-dropped
                # indicators are excluded, it must be the dropped one
                non_dropped = [c for c in all_cats if c != dropped_cat]
                if group["excluded"] == set(non_dropped):
                    semantic[orig_col] = dropped_cat
                else:
                    semantic[orig_col] = remaining[0] if remaining else dropped_cat
            else:
                # Ambiguous — keep first remaining
                semantic[orig_col] = remaining[0] if remaining else dropped_cat

    return semantic

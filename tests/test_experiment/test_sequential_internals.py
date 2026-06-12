"""Unit tests for the SequentialExperiment cumulative-assembly helpers.

Fast tier — pure pandas/numpy, no MCMC. The contract suite pins the
helpers' end-to-end effects (cumulative row counts, truth alignment via
``cate_rmse == 0``); these tests pin the helpers' own contracts directly:
the variant-major cumulative order, the per-round position map, the
summed summary fields, and the cumulative-truth scalar weighting.
"""

from __future__ import annotations

import numpy as np
import pytest

from pytyche.experiment.sequential import _build_cumulative, _cumulative_truth
from tests.test_experiment._loop_builders import make_round_data, make_truth_for


def test_build_cumulative_orders_rows_variant_major():
    rounds = [
        make_round_data(0, n_per_variant=4),
        make_round_data(1, n_per_variant=6),
    ]
    cumulative, positions = _build_cumulative(rounds)

    # All rounds of variant 0, then all rounds of variant 1.
    assert [v.name for v in cumulative.variants] == ["control", "treatment"]
    control = cumulative.variants[0].visitors["revenue"].to_numpy()
    np.testing.assert_array_equal(
        control[:4],
        rounds[0].variants[0].visitors["revenue"].to_numpy(),
    )
    np.testing.assert_array_equal(
        control[4:],
        rounds[1].variants[0].visitors["revenue"].to_numpy(),
    )

    # positions[r] maps round r's local concat rows to cumulative rows.
    np.testing.assert_array_equal(
        positions[0], np.concatenate([np.arange(0, 4), np.arange(10, 14)])
    )
    np.testing.assert_array_equal(
        positions[1], np.concatenate([np.arange(4, 10), np.arange(14, 20)])
    )


def test_build_cumulative_sums_summary_fields():
    rounds = [
        make_round_data(0, n_per_variant=4),
        make_round_data(1, n_per_variant=6),
    ]
    cumulative, _ = _build_cumulative(rounds)
    for j, variant in enumerate(cumulative.variants):
        assert variant.n_visitors == 10
        assert variant.n_conversions == 10
        expected_revenue = sum(r.variants[j].total_revenue for r in rounds)
        assert variant.total_revenue == pytest.approx(expected_revenue)


def test_cumulative_truth_weights_scalars_by_row_count():
    rounds = [
        make_round_data(0, n_per_variant=4),
        make_round_data(1, n_per_variant=6),
    ]
    truths = [make_truth_for(r) for r in rounds]
    _, positions = _build_cumulative(rounds)
    merged = _cumulative_truth(truths, positions, n_total=20)

    weights = np.array([8.0, 12.0])
    expected_effect = float(
        (weights * np.array([t.effect for t in truths])).sum() / weights.sum()
    )
    assert merged.effect == pytest.approx(expected_effect)
    assert set(merged.effect_components) == {"conv_effect", "aov_effect"}
    expected_aov = float(
        (
            weights
            * np.array([t.effect_components["aov_effect"] for t in truths])
        ).sum()
        / weights.sum()
    )
    assert merged.effect_components["aov_effect"] == pytest.approx(expected_aov)

    # Arrays land in cumulative (variant-major) order.
    assert merged.cate_per_visitor is not None
    assert merged.cate_per_visitor.n_visitors == 20
    truth_0, truth_1 = truths[0].cate_per_visitor, truths[1].cate_per_visitor
    assert truth_0 is not None and truth_1 is not None
    np.testing.assert_array_equal(
        merged.cate_per_visitor.values[positions[0]], truth_0.values
    )
    np.testing.assert_array_equal(
        merged.cate_per_visitor.values[positions[1]], truth_1.values
    )


def test_cumulative_truth_rejects_mixed_field_presence():
    import dataclasses

    rounds = [
        make_round_data(0, n_per_variant=4),
        make_round_data(1, n_per_variant=4),
    ]
    truths = [make_truth_for(r) for r in rounds]
    truths[1] = dataclasses.replace(truths[1], aov_cate_per_visitor=None)
    _, positions = _build_cumulative(rounds)
    with pytest.raises(ValueError, match="aov_cate_per_visitor"):
        _cumulative_truth(truths, positions, n_total=16)


def test_cumulative_truth_rejects_metric_mismatch():
    import dataclasses

    rounds = [
        make_round_data(0, n_per_variant=4),
        make_round_data(1, n_per_variant=4),
    ]
    truths = [make_truth_for(r) for r in rounds]
    truths[1] = dataclasses.replace(truths[1], metric_id="other_metric")
    _, positions = _build_cumulative(rounds)
    with pytest.raises(ValueError, match="metric"):
        _cumulative_truth(truths, positions, n_total=16)

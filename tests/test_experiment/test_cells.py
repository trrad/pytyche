"""Layer 0/1 contract tests — Cell, Policy protocol, shipped policy variants.

Pins the `experiment-cells` delta's Cell / Policy requirements: frozen
dataclass shapes, the cell-weight sum-to-1 validation utility, per-policy
assignment behavior (Baseline constant-0, Uniform empirical frequencies,
TreePolicy leaf-routed Thompson sampling), and structural (duck-typed)
acceptance of custom policies. Pure Python + sklearn — no MCMC, no JAX.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier

from pytyche.experiment.cells import (
    BaselinePolicy,
    Cell,
    Policy,
    TreePolicy,
    UniformPolicy,
    validate_cell_weights,
)

TREATMENTS = ["control", "low_promo", "free_ship"]


class TestCell:
    def test_fields_and_frozen(self) -> None:
        cell = Cell(id="control", policy=BaselinePolicy(), weight=0.5)
        assert cell.id == "control"
        assert isinstance(cell.policy, BaselinePolicy)
        assert cell.weight == 0.5
        for field, value in (("id", "x"), ("policy", BaselinePolicy()), ("weight", 0.1)):
            with pytest.raises(dataclasses.FrozenInstanceError):
                setattr(cell, field, value)

    @pytest.mark.parametrize("bad_weight", [-0.1, 1.2])
    def test_weight_bounds_rejected(self, bad_weight: float) -> None:
        with pytest.raises(ValueError, match="weight"):
            Cell(id="c", policy=BaselinePolicy(), weight=bad_weight)


class TestValidateCellWeights:
    def test_sum_to_one_passes(self) -> None:
        cells = [
            Cell("c", BaselinePolicy(), 0.3),
            Cell("e", UniformPolicy(over=TREATMENTS), 0.3),
            Cell("opt", BaselinePolicy(), 0.4),
        ]
        validate_cell_weights(cells)  # must not raise

    def test_bad_sum_raises_naming_the_sum(self) -> None:
        cells = [
            Cell("c", BaselinePolicy(), 0.3),
            Cell("e", UniformPolicy(over=TREATMENTS), 0.3),
        ]
        with pytest.raises(ValueError, match="sum"):
            validate_cell_weights(cells)

    def test_tolerance_is_1e6(self) -> None:
        cells = [Cell("c", BaselinePolicy(), 0.5 + 5e-7), Cell("e", BaselinePolicy(), 0.5)]
        validate_cell_weights(cells)  # within 1e-6: ok
        cells_off = [Cell("c", BaselinePolicy(), 0.501), Cell("e", BaselinePolicy(), 0.5)]
        with pytest.raises(ValueError, match="sum"):
            validate_cell_weights(cells_off)


class TestBaselinePolicy:
    def test_always_returns_control_index(self) -> None:
        policy = BaselinePolicy()
        rng = np.random.default_rng(0)
        for features in (np.zeros(3), np.array([5.0, -2.0]), np.ones(1)):
            assert policy.assign(features, rng) == 0

    def test_describe_non_empty(self) -> None:
        assert BaselinePolicy().describe()


class TestUniformPolicy:
    def test_uniform_over_full_universe(self) -> None:
        policy = UniformPolicy(over=TREATMENTS)
        rng = np.random.default_rng(42)
        draws = [policy.assign(np.zeros(2), rng) for _ in range(100)]
        assert set(draws) <= {0, 1, 2}
        for idx in (0, 1, 2):
            fraction = draws.count(idx) / 100
            assert 0.20 <= fraction <= 0.46, (idx, fraction)

    def test_subset_with_explicit_universe_maps_to_universe_indices(self) -> None:
        policy = UniformPolicy(over=["low_promo"], treatments=TREATMENTS)
        rng = np.random.default_rng(0)
        assert all(policy.assign(np.zeros(1), rng) == 1 for _ in range(10))

    def test_over_name_outside_universe_rejected(self) -> None:
        with pytest.raises(ValueError, match="low_promo"):
            UniformPolicy(over=["low_promo"], treatments=["control", "free_ship"])

    def test_empty_over_rejected(self) -> None:
        with pytest.raises(ValueError, match="over"):
            UniformPolicy(over=[])

    def test_describe_non_empty(self) -> None:
        assert UniformPolicy(over=TREATMENTS).describe()


def _two_leaf_tree() -> tuple[DecisionTreeClassifier, int, int]:
    """Depth-1 tree splitting on feature 0 at 0.5; returns (tree, leaf_lo, leaf_hi)."""
    tree = DecisionTreeClassifier(max_depth=1, random_state=0)
    tree.fit(np.array([[0.0], [0.0], [1.0], [1.0]]), np.array([0, 0, 1, 1]))
    leaf_lo = int(tree.apply(np.array([[0.0]]))[0])
    leaf_hi = int(tree.apply(np.array([[1.0]]))[0])
    assert leaf_lo != leaf_hi
    return tree, leaf_lo, leaf_hi


class TestTreePolicy:
    def test_routes_to_leaf_allocation(self) -> None:
        tree, leaf_lo, leaf_hi = _two_leaf_tree()
        policy = TreePolicy(
            tree=tree,
            allocation_map={
                leaf_lo: {"control": 0.05, "low_promo": 0.9, "free_ship": 0.05},
                leaf_hi: {"control": 0.5, "low_promo": 0.25, "free_ship": 0.25},
            },
        )
        rng = np.random.default_rng(7)
        draws = [policy.assign(np.array([0.0]), rng) for _ in range(100)]
        fraction_low_promo = draws.count(1) / 100
        assert 0.85 <= fraction_low_promo <= 0.95, fraction_low_promo

    def test_explicit_treatments_overrides_key_order(self) -> None:
        tree, leaf_lo, leaf_hi = _two_leaf_tree()
        # Keys deliberately NOT in universe order; explicit treatments= wins.
        policy = TreePolicy(
            tree=tree,
            allocation_map={
                leaf_lo: {"free_ship": 1.0, "control": 0.0, "low_promo": 0.0},
                leaf_hi: {"free_ship": 1.0, "control": 0.0, "low_promo": 0.0},
            },
            treatments=TREATMENTS,
        )
        rng = np.random.default_rng(0)
        assert policy.assign(np.array([0.0]), rng) == 2  # free_ship in universe order

    def test_leaf_weights_must_sum_to_one(self) -> None:
        tree, leaf_lo, leaf_hi = _two_leaf_tree()
        with pytest.raises(ValueError, match="sum"):
            TreePolicy(
                tree=tree,
                allocation_map={
                    leaf_lo: {"control": 0.5, "low_promo": 0.1},
                    leaf_hi: {"control": 1.0, "low_promo": 0.0},
                },
            )

    def test_describe_non_empty(self) -> None:
        tree, leaf_lo, leaf_hi = _two_leaf_tree()
        policy = TreePolicy(
            tree=tree,
            allocation_map={
                leaf_lo: {"control": 1.0},
                leaf_hi: {"control": 1.0},
            },
        )
        assert policy.describe()


class TestCustomPolicy:
    def test_duck_typed_policy_accepted_on_cell(self) -> None:
        class AlwaysFreeShip:
            def assign(self, features: np.ndarray, rng: np.random.Generator) -> int:
                return 2

            def describe(self) -> str:
                return "always free_ship (hypothesis cell)"

        custom = AlwaysFreeShip()
        assert isinstance(custom, Policy)
        cell = Cell(id="hypothesis_a", policy=custom, weight=1.0)
        validate_cell_weights([cell])
        rng = np.random.default_rng(0)
        assert cell.policy.assign(np.zeros(1), rng) == 2


class TestTopLevelReExports:
    def test_resolve_from_pytyche(self) -> None:
        from pytyche import (
            BaselinePolicy as B,
        )
        from pytyche import (
            Cell as C,
        )
        from pytyche import (
            TreePolicy as T,
        )
        from pytyche import (
            UniformPolicy as U,
        )

        assert C is Cell
        assert B is BaselinePolicy
        assert U is UniformPolicy
        assert T is TreePolicy

"""Layer 0/1 contract tests — Schedule protocol + shipped variants.

Pins the `sequential-experiment-loop` delta's "Schedule protocol drives
per-round visitor counts" requirement: protocol shape, the three shipped
frozen dataclasses, exhaustion-to-None semantics, and open-ended behavior.
Pure Python — no MCMC, no JAX.
"""

from __future__ import annotations

import dataclasses

import pytest

from pytyche.experiment.schedule import (
    ExplicitSchedule,
    FixedSchedule,
    GeometricSchedule,
    Schedule,
)


class TestGeometricSchedule:
    def test_doubling_sizes_then_none(self) -> None:
        schedule = GeometricSchedule(initial=10_000, growth=2.0, n_rounds=3)
        assert schedule.next_round_size(0) == 10_000
        assert schedule.next_round_size(1) == 20_000
        assert schedule.next_round_size(2) == 40_000
        assert schedule.next_round_size(3) is None

    def test_n_rounds_attribute(self) -> None:
        assert GeometricSchedule(initial=10_000, growth=2.0, n_rounds=3).n_rounds == 3

    def test_open_ended_keeps_producing(self) -> None:
        schedule = GeometricSchedule(initial=10_000, growth=2.0)
        assert schedule.n_rounds is None
        assert schedule.next_round_size(0) == 10_000
        assert schedule.next_round_size(10) == 10_000 * 2**10

    def test_non_integer_growth_rounds_to_int(self) -> None:
        schedule = GeometricSchedule(initial=1_000, growth=1.5, n_rounds=2)
        assert schedule.next_round_size(0) == 1_000
        assert schedule.next_round_size(1) == 1_500
        assert schedule.next_round_size(2) is None

    def test_frozen(self) -> None:
        schedule = GeometricSchedule(initial=10_000, growth=2.0, n_rounds=3)
        with pytest.raises(dataclasses.FrozenInstanceError):
            schedule.initial = 5_000  # type: ignore[misc]


class TestFixedSchedule:
    def test_flat_sequence_then_none(self) -> None:
        schedule = FixedSchedule(per_round=20_000, n_rounds=3)
        assert schedule.next_round_size(0) == 20_000
        assert schedule.next_round_size(1) == 20_000
        assert schedule.next_round_size(2) == 20_000
        assert schedule.next_round_size(3) is None

    def test_frozen(self) -> None:
        schedule = FixedSchedule(per_round=20_000, n_rounds=3)
        with pytest.raises(dataclasses.FrozenInstanceError):
            schedule.per_round = 1  # type: ignore[misc]


class TestExplicitSchedule:
    def test_honors_user_list(self) -> None:
        schedule = ExplicitSchedule(sizes=[12_000, 18_000, 35_000])
        assert schedule.n_rounds == 3
        assert schedule.next_round_size(0) == 12_000
        assert schedule.next_round_size(1) == 18_000
        assert schedule.next_round_size(2) == 35_000
        assert schedule.next_round_size(3) is None

    def test_frozen(self) -> None:
        schedule = ExplicitSchedule(sizes=[1_000])
        with pytest.raises(dataclasses.FrozenInstanceError):
            schedule.sizes = (2_000,)  # type: ignore[misc]


class TestScheduleProtocol:
    def test_shipped_variants_conform(self) -> None:
        for schedule in (
            GeometricSchedule(initial=10, growth=2.0),
            FixedSchedule(per_round=10, n_rounds=2),
            ExplicitSchedule(sizes=[10]),
        ):
            assert isinstance(schedule, Schedule)

    def test_custom_implementation_conforms(self) -> None:
        class EveryOtherRoundBigger:
            n_rounds = None

            def next_round_size(self, rounds_completed: int) -> int | None:
                return 1_000 * (2 if rounds_completed % 2 else 1)

        assert isinstance(EveryOtherRoundBigger(), Schedule)

    def test_non_schedule_rejected_by_protocol(self) -> None:
        assert not isinstance(object(), Schedule)


class TestTopLevelReExports:
    def test_resolve_from_pytyche(self) -> None:
        from pytyche import (  # noqa: F401
            ExplicitSchedule as E,
        )
        from pytyche import (
            FixedSchedule as F,
        )
        from pytyche import (
            GeometricSchedule as G,
        )

        assert G is GeometricSchedule
        assert F is FixedSchedule
        assert E is ExplicitSchedule

"""bench.vram tests — peak-VRAM model + batch planner.

Fast tier — pure arithmetic, no GPU required.
"""

from __future__ import annotations

import pytest

from bench.vram import (
    BYTES_PER_NSC,
    BYTES_PER_NSC_PATCHED,
    DEFAULT_BUDGET_FRACTION,
    FIXED_OVERHEAD_MB,
    PER_CHAIN_BASE_MB,
    estimate_joint_hurdle_peak_vram_mb,
    plan_vmap_batches,
)


# ---------------------------------------------------------------------------
# Empirical-model sanity
# ---------------------------------------------------------------------------


def test_estimate_includes_fixed_overhead() -> None:
    """At n=0, n_chains=0 the estimate equals only the fixed overhead."""
    assert estimate_joint_hurdle_peak_vram_mb(0, 200, 0) == FIXED_OVERHEAD_MB


def test_estimate_per_chain_init_dominates_at_small_n() -> None:
    """At small n, per-chain init term ~508 MB/chain is the dominant cost."""
    pred = estimate_joint_hurdle_peak_vram_mb(1_000, 200, 4)
    expected_per_chain = FIXED_OVERHEAD_MB + 4 * PER_CHAIN_BASE_MB
    assert pred == pytest.approx(expected_per_chain, rel=0.02)


def test_estimate_scales_linearly_in_nsc() -> None:
    """Doubling n × n_chains doubles the working-set component."""
    base_full = estimate_joint_hurdle_peak_vram_mb(50_000, 200, 4)
    base_overhead = FIXED_OVERHEAD_MB + 4 * PER_CHAIN_BASE_MB
    base_linear = base_full - base_overhead
    doubled = estimate_joint_hurdle_peak_vram_mb(100_000, 200, 4)
    doubled_linear = doubled - base_overhead
    assert doubled_linear == pytest.approx(2 * base_linear, rel=1e-9)


def test_estimate_matches_dev_box_calibration_data() -> None:
    """Default unpatched constants are conservative against dev-box probes.

    The K=30 bytes/nSC slope is calibrated against the 750k×4ch OOM-point
    demand (~32 bytes/nSC), not the steady-state success peak — so the
    model OVER-predicts at small n by up to ~80%. That's intentional:
    correctness against OOM is the planner's primary job; it's OK to
    over-split at small n where memory headroom is plentiful.

    Probe data at num_mcmc=200:
    - 20k × 1ch → 536 MB observed → predicted 630 MB (1.18×)
    - 20k × 4ch → 2119 MB observed → predicted 2498 MB (1.18×)
    - 100k × 4ch → 2439 MB observed → predicted 4329 MB (1.78×) — small-n over
    - 750k × 4ch → OOM at 19 GB demand → predicted 19.2 GB (correctly rejects)
    """
    p1 = estimate_joint_hurdle_peak_vram_mb(20_000, 200, 1)
    p2 = estimate_joint_hurdle_peak_vram_mb(20_000, 200, 4)
    p3 = estimate_joint_hurdle_peak_vram_mb(100_000, 200, 4)
    # Conservative ≥ observed; tolerance widens at small n where over-prediction
    # is expected (steady-state peak is well below OOM-demand ceiling).
    assert 536 <= p1 <= 1.30 * 536, f"20k×1ch predicted {p1:.0f}, observed 536"
    assert 2119 <= p2 <= 1.30 * 2119, f"20k×4ch predicted {p2:.0f}, observed 2119"
    assert 2439 <= p3 <= 2.00 * 2439, f"100k×4ch predicted {p3:.0f}, observed 2439"


def test_estimate_predicts_2m_4ch_oom_at_p5000() -> None:
    """Empirical OOM ceiling: 2M × 4ch fails on P5000 with 19.4 GB single alloc.

    The model must predict > 16 GB at this point so the planner refuses
    to attempt a single 4-chain batch.
    """
    pred = estimate_joint_hurdle_peak_vram_mb(2_000_000, 200, 4)
    assert pred > 16 * 1024, (
        f"2M×4ch predicted {pred:.0f} MB; should exceed 16 GB to match OOM"
    )


def test_estimate_predicts_500k_4ch_fits_p5000_at_95pct() -> None:
    """User confirmed: 500k × 4ch fits at 95% of 16 GB = 15.2 GB."""
    pred = estimate_joint_hurdle_peak_vram_mb(500_000, 200, 4)
    p5000_95pct = 0.95 * 16 * 1024
    assert pred < p5000_95pct, (
        f"500k×4ch predicted {pred:.0f} MB > P5000 95% budget {p5000_95pct:.0f} MB"
    )


# ---------------------------------------------------------------------------
# Batch planner
# ---------------------------------------------------------------------------


def test_plan_single_batch_when_fits() -> None:
    """4 chains fit a 14 GB budget at 50k → one 4-chain batch."""
    plan = plan_vmap_batches(50_000, 200, 4, budget_mb=14_400)
    assert plan == [4]


def test_plan_splits_when_exceeds_budget() -> None:
    """1.5M × 4ch exceeds 14 GB; planner splits."""
    plan = plan_vmap_batches(1_500_000, 200, 4, budget_mb=14_400)
    assert sum(plan) == 4
    for batch_chains in plan:
        est = estimate_joint_hurdle_peak_vram_mb(1_500_000, 200, batch_chains)
        assert est <= 14_400


def test_plan_returns_uniform_batch_sizes() -> None:
    """Batches are equal-size divisors of n_chains for evenness."""
    plan = plan_vmap_batches(1_500_000, 200, 4, budget_mb=14_400)
    assert len(set(plan)) == 1, f"expected uniform batch sizes, got {plan}"


def test_plan_falls_back_to_single_chain_below_budget() -> None:
    """When a 1-chain batch alone exceeds budget, planner returns ones."""
    plan = plan_vmap_batches(100_000_000, 200, 4, budget_mb=1_000)
    assert plan == [1, 1, 1, 1]


def test_plan_rejects_non_positive_chains() -> None:
    with pytest.raises(ValueError):
        plan_vmap_batches(50_000, 200, 0, budget_mb=14_400)


def test_default_budget_fraction_is_aggressive() -> None:
    """95% — bench runs on a headless compute box with no other GPU consumers."""
    assert 0.85 <= DEFAULT_BUDGET_FRACTION <= 0.98


def test_default_constants_are_positive() -> None:
    assert FIXED_OVERHEAD_MB > 0
    assert PER_CHAIN_BASE_MB > 0
    assert BYTES_PER_NSC > 0


def test_patched_constant_smaller_than_unpatched() -> None:
    """unroll=1 patch removes 4 of 5 traverse buffers → lower bytes/nSC."""
    assert BYTES_PER_NSC_PATCHED < BYTES_PER_NSC


def test_patched_estimate_matches_clean_ladder() -> None:
    """Patched K=22 should reproduce the fresh-process 1ch ladder within 30%.

    Clean fresh-process probes on P5000 with patch applied:
    - 1M × 1 → 4274 MB (22.4 bytes/nSC)
    - 1.5M × 1 → 6180 MB (21.6 bytes/nSC)
    - 2M × 1 → 8465 MB (22.2 bytes/nSC)
    - 2.5M × 1 → 10311 MB (21.6 bytes/nSC)
    """
    for n, observed in [
        (1_000_000, 4274),
        (1_500_000, 6180),
        (2_000_000, 8465),
        (2_500_000, 10311),
    ]:
        pred = estimate_joint_hurdle_peak_vram_mb(
            n, 200, 1, bytes_per_nsc=BYTES_PER_NSC_PATCHED,
        )
        ratio = pred / observed
        assert 0.85 <= ratio <= 1.30, (
            f"patched K={BYTES_PER_NSC_PATCHED}: predicted {pred:.0f} MB "
            f"vs observed {observed} MB at n={n} × 1ch (ratio {ratio:.2f})"
        )

"""Bench harness tests — CSV round-trip, resume logic, scorecard math.

Fast-tier. No MCMC fits — these tests exercise harness plumbing
(serialisation, resume key parsing, projection arithmetic) using fabricated
``ResultsRow`` and ``BenchResult`` dataclasses.
"""

from __future__ import annotations

import csv
import dataclasses
from pathlib import Path

import numpy as np
import pytest

from bench.harness import (
    CSV_FIELDS,
    KEY_FIELDS,
    GRIDS,
    PUBLICATION_GRID,
    SMOKE_GRID,
    ResultsRow,
    append_row,
    compute_scorecard,
    project_wallclock_seconds,
    read_existing_keys,
)
from bench.runners import BenchResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


_BASE_ROW = ResultsRow(
    algorithm="continuous",
    estimator="gpu",
    n=10_000,
    n_chains=4,
    fixture="stochtree_canonical_continuous",
    seed=2026,
    hardware_id="test-hw",
    hardware_label="test box",
    total_seconds=12.5,
    fit_seconds=11.0,
    gfr_seconds=2.0,
    mcmc_seconds=9.0,
    peak_vram_mb_jax=1234.5,
    peak_vram_mb_nvidia=None,
    cpu_seconds_total=None,
    vmap_batch_plan="4",
    coverage_90=0.92,
    rmse=0.15,
    sign_accuracy=0.88,
    n_samples_total=800,
    git_sha="abc123",
    timestamp_iso="2026-05-07T12:00:00+00:00",
    pytyche_version="0.1.0",
    stochtree_version="0.4.0",
    stochtree_local_sha="def456",
    jax_version="0.4.30",
)


def _row_factory(**overrides) -> ResultsRow:
    return dataclasses.replace(_BASE_ROW, **overrides)


# ---------------------------------------------------------------------------
# CSV round-trip
# ---------------------------------------------------------------------------


def test_csv_fields_match_dataclass() -> None:
    """CSV_FIELDS is exactly the ResultsRow field list."""
    declared = tuple(f.name for f in dataclasses.fields(ResultsRow))
    assert CSV_FIELDS == declared


def test_key_fields_subset_of_csv_fields() -> None:
    assert set(KEY_FIELDS).issubset(set(CSV_FIELDS))


def test_csv_round_trip(tmp_path: Path) -> None:
    """Write a row, read it back, fields equal."""
    csv_path = tmp_path / "results.csv"
    row = _row_factory()
    append_row(csv_path, row)
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        records = list(reader)
    assert len(records) == 1
    parsed = ResultsRow.from_csv_dict(records[0])
    assert parsed == row


def test_csv_round_trip_with_none_optionals(tmp_path: Path) -> None:
    """None-valued optionals serialise to empty string and deserialise to None."""
    csv_path = tmp_path / "results.csv"
    row = _row_factory(
        gfr_seconds=None,
        mcmc_seconds=None,
        peak_vram_mb_jax=None,
        coverage_90=None,
    )
    append_row(csv_path, row)
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        records = list(reader)
    parsed = ResultsRow.from_csv_dict(records[0])
    assert parsed.gfr_seconds is None
    assert parsed.mcmc_seconds is None
    assert parsed.peak_vram_mb_jax is None
    assert parsed.coverage_90 is None


def test_csv_appends_with_existing_header(tmp_path: Path) -> None:
    """Second append does not duplicate header."""
    csv_path = tmp_path / "results.csv"
    append_row(csv_path, _row_factory(seed=1))
    append_row(csv_path, _row_factory(seed=2))
    text = csv_path.read_text()
    # Header should appear exactly once.
    assert text.count("algorithm,estimator,n,n_chains") == 1


# ---------------------------------------------------------------------------
# Resume / dedupe
# ---------------------------------------------------------------------------


def test_read_existing_keys_returns_natural_keys(tmp_path: Path) -> None:
    csv_path = tmp_path / "results.csv"
    append_row(csv_path, _row_factory(seed=1))
    append_row(csv_path, _row_factory(seed=2, n=20_000))
    keys = read_existing_keys(csv_path)
    assert len(keys) == 2
    # Each key has exactly len(KEY_FIELDS) elements.
    for k in keys:
        assert len(k) == len(KEY_FIELDS)


def test_read_existing_keys_empty_when_missing(tmp_path: Path) -> None:
    keys = read_existing_keys(tmp_path / "absent.csv")
    assert keys == set()


# ---------------------------------------------------------------------------
# Scorecard math
# ---------------------------------------------------------------------------


def test_scorecard_perfect_estimates() -> None:
    """When estimates match truth exactly: rmse=0, sign_accuracy=1.0."""
    truth = np.array([0.5, -0.3, 0.0, 0.8])
    score = compute_scorecard(
        cate_estimates=truth.copy(),
        cate_lower_q05=truth - 0.1,
        cate_upper_q95=truth + 0.1,
        true_cate=truth,
    )
    assert score["rmse"] == pytest.approx(0.0)
    assert score["sign_accuracy"] == pytest.approx(1.0)
    assert score["coverage_90"] == pytest.approx(1.0)


def test_scorecard_coverage_correct() -> None:
    """Half the truth values inside the band → coverage 0.5."""
    truth = np.array([0.0, 1.0, 2.0, 3.0])
    estimates = np.array([0.5, 0.5, 0.5, 0.5])
    lower = np.array([-1.0, -1.0, 1.5, 1.5])
    upper = np.array([1.0, 1.0, 2.5, 2.5])
    score = compute_scorecard(estimates, lower, upper, truth)
    # Truth=0 in [-1,1] yes; truth=1 in [-1,1] yes; truth=2 in [1.5,2.5] yes;
    # truth=3 in [1.5,2.5] no. Coverage = 3/4.
    assert score["coverage_90"] == pytest.approx(0.75)


def test_scorecard_no_quantiles_means_no_coverage() -> None:
    truth = np.array([0.5, -0.3])
    score = compute_scorecard(
        cate_estimates=truth.copy(),
        cate_lower_q05=None,
        cate_upper_q95=None,
        true_cate=truth,
    )
    assert score["coverage_90"] is None


# ---------------------------------------------------------------------------
# Wallclock projection
# ---------------------------------------------------------------------------


def test_projection_with_no_priors_returns_none() -> None:
    grid_row = ("continuous", "fix", 50_000, 4, "gpu", 2026)
    assert project_wallclock_seconds(grid_row, []) is None


def test_projection_uses_exact_n_match_when_available() -> None:
    """Prior row at the same n,algorithm,estimator,n_chains is used directly."""
    prior = _row_factory(n=50_000, total_seconds=42.0)
    grid_row = ("continuous", "fix", 50_000, 4, "gpu", 2026)
    proj = project_wallclock_seconds(grid_row, [prior])
    assert proj == pytest.approx(42.0)


def test_projection_extrapolates_linearly() -> None:
    """Two priors at different n's → linear extrapolation."""
    p1 = _row_factory(n=10_000, total_seconds=10.0)
    p2 = _row_factory(n=20_000, total_seconds=20.0)
    grid_row = ("continuous", "fix", 30_000, 4, "gpu", 2026)
    proj = project_wallclock_seconds(grid_row, [p1, p2])
    assert proj == pytest.approx(30.0, rel=1e-6)


def test_projection_filters_by_estimator_and_chains() -> None:
    """Priors with different estimator/chains are not used."""
    wrong_estimator = _row_factory(
        n=50_000, total_seconds=999.0, estimator="cpu_stochtree",
    )
    wrong_chains = _row_factory(
        n=50_000, total_seconds=999.0, n_chains=1,
    )
    grid_row = ("continuous", "fix", 50_000, 4, "gpu", 2026)
    proj = project_wallclock_seconds(grid_row, [wrong_estimator, wrong_chains])
    assert proj is None


# ---------------------------------------------------------------------------
# Grid contracts
# ---------------------------------------------------------------------------


def test_grids_registry_has_smoke_and_publication() -> None:
    assert "smoke" in GRIDS
    assert "publication" in GRIDS


def test_smoke_grid_is_small() -> None:
    """Smoke grid is tiny so end-to-end runs in minutes."""
    assert 1 <= len(SMOKE_GRID) <= 6
    for _algo, _fix, n, _chains, _est, _seed in SMOKE_GRID:
        assert n <= 10_000


def test_publication_grid_includes_all_three_algorithms() -> None:
    algos_in_grid = {row[0] for row in PUBLICATION_GRID}
    assert algos_in_grid == {"continuous", "binary", "joint_hurdle"}


def test_publication_grid_uses_per_algorithm_chain_methodology() -> None:
    """Continuous/binary at 1ch (kernel speed); joint_hurdle at 4ch (full inference).

    The underlying ``fit_continuous_bcf`` / ``fit_binary_bcf`` don't support
    vmap'd multi-chain — 1ch is their native fast path. Joint hurdle is the
    only algorithm with vmap multi-chain support, so it gets the 4-chain
    headline rows.
    """
    for algo, _fix, _n, n_chains, _est, _seed in PUBLICATION_GRID:
        if algo in ("continuous", "binary"):
            assert n_chains == 1, (
                f"{algo} grid row should use 1ch (no vmap support); got {n_chains}"
            )
        elif algo == "joint_hurdle":
            assert n_chains in (1, 4), (
                f"joint_hurdle grid row should use 1ch or 4ch; got {n_chains}"
            )


def test_publication_grid_pairs_gpu_with_cpu() -> None:
    """Most (algo, fixture, n, n_chains, seed) combos have both estimator sides.

    Exception: the joint_hurdle 1ch max-throughput row at 2.5M is GPU-only
    because the CPU counterpart would take ~10 hours sequential.
    """
    by_pair_key: dict[tuple, set[str]] = {}
    for algo, fix, n, chains, est, seed in PUBLICATION_GRID:
        key = (algo, fix, n, chains, seed)
        by_pair_key.setdefault(key, set()).add(est)
    unpaired = {k: v for k, v in by_pair_key.items() if v != {"gpu", "cpu_stochtree"}}
    # Allow at most one GPU-only outlier (the max-throughput demo).
    for key, estimators in unpaired.items():
        assert estimators == {"gpu"}, (
            f"unexpectedly unpaired estimators for {key}: {estimators}"
        )
    assert len(unpaired) <= 1, (
        f"expected at most 1 GPU-only row, got {len(unpaired)}: {list(unpaired.keys())}"
    )


# ---------------------------------------------------------------------------
# BenchResult contract
# ---------------------------------------------------------------------------


def test_bench_result_carries_minimum_fields() -> None:
    """BenchResult has the wallclock + cate fields harness depends on."""
    res = BenchResult(
        total_seconds=1.0, fit_seconds=0.9,
        gfr_seconds=None, mcmc_seconds=None,
        peak_vram_mb_jax=None, peak_vram_mb_nvidia=None,
        cate_estimates=np.zeros(3),
        cate_lower_q05=np.zeros(3) - 0.1,
        cate_upper_q95=np.zeros(3) + 0.1,
        n_chains_actual=1, n_samples_total=100,
    )
    assert res.cate_estimates.shape == (3,)

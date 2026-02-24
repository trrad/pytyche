# pytyche — Area Context

Bayesian experiment analysis library. Python, pytest, lives in `pytyche/`.

## Tolerance Hierarchy

Assertions on statistical/numerical results use tolerance constants from `tests/conftest.py`:

| Constant | Value | Use For |
|----------|-------|---------|
| `EXACT` | 1e-10 | Mathematical identities |
| `TIGHT` | 1e-6 | Numerical computations |
| `NUMERICAL` | 1e-4 | Floating point operations |
| `STATISTICAL` | 0.01 | Statistical estimates (posterior means with large n) |
| `RECOVERY` | 0.1 | Parameter recovery (posterior covers true value) |
| `BUSINESS` | 0.2 | High-level metrics (expected loss ordering) |

The tolerance IS the design contract. `abs(result - expected) < RECOVERY` means the test passes if the posterior recovers the true parameter within 0.1. Choose the tightest tolerance that reliably passes — don't default to `BUSINESS` when `STATISTICAL` works.

## Sampling Conventions

Standard MCMC sampling parameters for reproducible tests:
- `cores=2` — matches CI environment
- `random_seed=42` — deterministic chains
- `chains=2` — minimum for convergence diagnostics

## Markers

| Marker | Meaning | Default pytest behavior |
|--------|---------|------------------------|
| `@pytest.mark.statistical` | MCMC sampling or ML model fitting | Included in standard run |
| `@pytest.mark.slow` | Calibration suites, live-service tests | Excluded by default (`addopts` in `pyproject.toml`) |
| `@pytest.mark.integration` | End-to-end pipeline tests | Subset of `statistical` |

Unmarked tests are pure unit logic (data structures, math, transforms).

## Fixture Scoping

- **Module-scope** for shared expensive fits (e.g., a single MCMC fit reused across all tests in a module). Avoids redundant 30s+ sampling runs.
- **Class-scope** for per-class fits when different test classes need different model configurations.
- Don't use session-scope — module isolation prevents cross-test contamination.

## Reference

- `tests/conftest.py` — tolerance constants and fixtures
- `pyproject.toml` — markers, default `addopts`
- `src/pytyche/` — source package

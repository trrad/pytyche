"""
Contract tests for `pytyche.v2.gpu_bcf` — locks in the public surface and numerical
behavior of the GPU BCF inference engine across the gpu-bcf-decomposition refactor.

Tests are organized into four layers, each catching a different class of regression:

- **Layer 0: Public surface** — Pure import and attribute checks. CPU only (no JAX
  backend required); runs in seconds. Catches missing re-exports, signature drift,
  and dataclass-field-set drift after module moves.

- **Layer 1: Pure-math characterization** — Hand-constructed inputs with known
  outputs for `_solve_gamma_prior`, `compute_num_trees_tau`, `_log_marginal_*`, and
  `_hurdle_sufficient_stats*`. CPU JAX, runs in seconds. Catches off-by-one bugs in
  array reshaping and conjugate-formula breaks.

- **Layer 2: End-to-end numerical fingerprints** — Tiny seeded fits whose aggregate
  statistics are pinned to baseline values within `1e-3` tolerance. GPU required;
  marked `@pytest.mark.gpu` and skipped at collection time when no CUDA-capable JAX
  backend is present. Catches behavioral regression — the killer case for a refactor.

- **Layer 3: Module-level invariants** — JIT cache hit on identical config, RPV
  decomposition identity, probability bounds, variance positivity, multi-chain shape.
  GPU required; marked `@pytest.mark.gpu`. Catches "subtle thing the move broke that
  recovery tests would still pass."

JAX is NOT imported at module top — Layer 0 is pure CPU and we don't want JAX import
overhead bleeding into the fast tier. Layer 1+ imports JAX inside the test body or via
fixtures.
"""

from __future__ import annotations

# Test-body imports (pytest, dataclasses, inspect, numpy, jax) are added by the
# group 2-5 subagents alongside the tests that use them; keeping the skeleton
# import-free avoids unused-import noise during the setup phase.

# ============== BASELINE constants — populated by Stage 0 (group 6 of the change) ==============
# These dicts are filled in by `_record_gpu_bcf_baselines.py` (or its fixture form,
# activated by `RECORD_BASELINES=1`) running on the canonical dev GPU. Each dict holds
# the aggregate statistics and first-five-element fingerprints captured from a single
# seeded fit; the Layer 2 tests assert post-refactor results match within `1e-3`.

BASELINE_CONTINUOUS: dict = {}  # populated by Stage 0
BASELINE_BINARY: dict = {}  # populated by Stage 0
BASELINE_HURDLE: dict = {}  # populated by Stage 0
BASELINE_JOINT_SINGLE: dict = {}  # populated by Stage 0
BASELINE_JOINT_MULTI: dict = {}  # populated by Stage 0


# ============== Layer 0: Public Surface ==============
# Pure import / attribute / signature / dataclass-field checks. CPU only, no JAX.
# Tests added in group 2 of the change.


# ============== Layer 1: Pure-Math Characterization ==============
# CPU-runnable JAX tests for `_solve_gamma_prior`, `compute_num_trees_tau`,
# `_log_marginal_*`, `_hurdle_sufficient_stats*`. Import JAX inside the test body.
# Tests added in group 3 of the change.


# ============== Layer 2: End-to-End Numerical Fingerprints ==============
# `@pytest.mark.gpu` — skipped at collection time when no CUDA-capable JAX backend
# is present. Locks aggregate statistics from tiny seeded fits to BASELINE_* within
# `1e-3` tolerance. Tests added in group 4 of the change.


# ============== Layer 3: Module-Level Invariants ==============
# `@pytest.mark.gpu` — JIT cache hit, RPV decomposition identity, probability bounds,
# variance positivity, multi-chain shape. Tests added in group 5 of the change.

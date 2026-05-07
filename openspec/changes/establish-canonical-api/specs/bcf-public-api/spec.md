# BCF Public API

This delta is the migrated form of stoa-stack's `gpu-bcf-public-api` standing spec, with module paths and symbol locations updated for pytyche's canonical shape (no `v2/` namespace, `bcf/` subpackage with `hurdle/` substructure).

The fresh session refining this change should:
1. Read stoa's archived `gpu-bcf-public-api` spec for the full requirement + scenario set
2. Adapt every `pytyche.v2.gpu_bcf` reference to its canonical destination (e.g. `pytyche.bcf` for the public surface; `pytyche.bcf.preprocess._compute_basis`, `pytyche.bcf.hurdle.proposals._init_hurdle_forest` for the underscore-prefixed helpers)
3. Update test path references from `pytyche/tests/test_v2/test_gpu_bcf_contract.py` to `tests/test_bcf/test_contract.py`
4. Preserve the four-layer contract test discipline as the durable verification mechanism

## ADDED Requirements

### Requirement: BCF public surface is canonicalized at `pytyche.bcf.*`

After this change, BCF's public symbols SHALL live under canonical `pytyche.bcf.*` paths (no `v2/` namespace). The four entry points (`fit_continuous_bcf`, `fit_binary_bcf`, `fit_hurdle_bcf`, `fit_joint_hurdle_bcf`) SHALL be importable from the top-level `pytyche` package via `__init__.py` re-exports, and from their submodule locations directly. The four-layer contract test discipline (public surface, pure-math characterization, end-to-end fingerprint at 1e-3 tolerance, module-level invariants) established by stoa's `gpu-bcf-public-api` SHALL be preserved verbatim, with module paths updated.

#### Scenario: Top-level imports succeed
- **WHEN** `from pytyche import fit_continuous_bcf, fit_binary_bcf, fit_hurdle_bcf, fit_joint_hurdle_bcf, GPUBCFConfig` is executed in a fresh interpreter
- **THEN** all five names resolve without ImportError
- **AND** each callable has the same `inspect.signature` shape (parameter names, kinds, defaults, annotations) as the corresponding stoa-side implementation captured at change-start

#### Scenario: BCF subpackage paths are stable
- **WHEN** the four-layer contract suite at `tests/test_bcf/test_contract.py` runs on the canonical dev GPU
- **THEN** all 17 tests pass within the locked tolerances (1e-3 for end-to-end fingerprints, 1e-5 for module-level identities like RPV decomposition)
- **AND** the JIT cache invariant from Layer 3 holds (second `fit_joint_hurdle_bcf` call with same config does not grow `_chunk_fn_cache`)

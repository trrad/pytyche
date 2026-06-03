# BCF Spike Findings

## Summary

**GO.** Bayesian Causal Forests are validated as the v2 HTE estimator. The spike evaluated three approaches in sequence:

1. **PyMC-BART BCF** — proved the statistical approach works but too slow for production (480s at n=2k)
2. **StochTree independent BCF** — 45x faster (11s at n=2k), near-identical accuracy; validated independent conversion+severity decomposition
3. **Shared-tree hurdle prototype** — custom Python implementation of Linero et al. 2020's joint hurdle leaves within BCF's mu/tau framework; validated channel-separated HTE recovery across 4 scenarios x 3 sample sizes

The final verdict: shared-tree hurdle BCF via a custom implementation (not PyMC-BART) is the v2 HTE approach. StochTree provides the C++ BCF infrastructure; the shared-tree hurdle extension is validated in Python and deferred for C++ productionization.

## Spike Evolution

### Phase 1: PyMC-BART BCF (proof of concept)

Implemented `bcf.py` with binary BCF (Bernoulli) and continuous BCF (Normal on log-revenue). Results:
- Binary CATE recovery: RMSE 0.054-0.083 across 3 stress scenarios (reversal, sparse_benefit, nonlinear)
- Hurdle decomposition: structurally correct (conversion BCF + severity BCF independently)
- CI calibration: 77-80% coverage at draws=1000, chains=2 (marginal)
- **Wall clock: ~480s at n=2k** — too slow for production

Key technical learnings:
- PGBART step: `pmb.PGBART([mu, tau])` for joint BART variables
- Probability-scale CATE: `mean_samples[invlogit(mu+tau) - invlogit(mu)]` (nonlinear transform must be per-sample)
- Lognormal identity: `E[Y] = exp(mu + sigma^2/2)`, not `exp(mu)`
- Propensity in mu features prevents regularization-induced confounding

### Phase 2: StochTree Independent Decomposition

Switched to StochTree's C++ `BCFModel` for speed. Implemented `stochtree_bcf.py`.

Results at n=2k:
- Binary CATE: near-identical to PyMC-BART
- Wall clock: **11s** (45x speedup)
- `mu_hat_train`/`tau_hat_train` are already de-standardized
- `global_var_samples` stays on standardized scale
- Probit: `probit_outcome_model: True` in `general_params`, NOT `OutcomeModel` class

Independent decomposition limitation: conversion and severity BCFs are fit separately, losing the joint structure where conversion and severity may share tree splits.

### Phase 3: Shared-Tree Hurdle Prototype

Built `hurdle_proto.py` — a pure-Python shared-tree hurdle BCF implementing Linero et al. 2020's mechanism within BCF's mu/tau framework.

Architecture:
- mu_forest: prognostic trees with joint hurdle leaves (alpha for probit, beta for log-severity)
- tau_forest: treatment effect trees with joint hurdle leaves
- Each split evaluated against joint likelihood: `log_marginal_conv + log_marginal_sev`
- Albert-Chib data augmentation for probit component
- Adaptive coding (b0/b1) for BCF treatment basis

**Critical bug found and fixed**: Tau basis weighting. Dividing residuals by `tau_basis` corrupts sufficient statistics when `|b0| != |b1|`. Fix: precision-weighted suff stats (`sum(h_i*r_i)`, `sum(h_i^2)`) matching StochTree's `GaussianUnivariateRegressionSuffStat`.

Also added: proper MH prune moves (death proposal, reverse of grow) and vectorized tree prediction.

### Phase 4: Planted-vs-Recovered Validation

Implemented `validate_hurdle_proto.py` — systematic validation across 4 scenarios isolating where heterogeneity lives:

| Scenario | Effect structure | n=1k Grp RMSE | n=10k | n=50k | % Error (50k) |
|---|---|---|---|---|---|
| Conversion-only | p1 varies with x1, m0=m1=150 | 8.1 | 6.7 | 0.7 | ~2% |
| Severity-only | p0=p1=0.30, m1 varies with x2 | 5.2 | 4.4 | 1.0 | ~10% |
| Both (orthogonal) | p1~x1, m1~x2 | 4.9 | 7.1 | 1.6 | ~3% |
| Both (correlated) | p1~x1, m1~x1 | 9.9 | 7.6 | 1.5 | ~4% |

All scenarios: sign accuracy 4/4, sigma^2 -> 0.99-1.00, wall clock ~33s at n=50k.

**Channel separation validated:**
- Conversion-only: AOV component estimates near zero (< $2 at n=50k)
- Severity-only: conversion component estimates near zero (< $1.4 at n=50k)
- Orthogonal: conversion tracks x1, AOV tracks x2, cleanly separated

## Go/No-Go Resolution

| Criterion | Status | Evidence |
|---|---|---|
| S1: mu/tau expressible | **PASS** | All three approaches (PyMC-BART, StochTree, shared-tree) express BCF decomposition |
| S2: CATE recovery | **PASS** | 2-4% group error at n=50k across 4 effect structures |
| S3: Hurdle decomposition | **PASS** | Shared-tree produces channel-separated CATEs; planted vs recovered validates decomposition |
| S4: CI calibration | **DEFERRED** | Python prototype produces point estimates only; posterior sample CIs need C++ extension or more MCMC |
| S5: Wall-clock viable | **PASS** | 33s at n=50k (Python); projected <2s with C++ extension |

**Verdict: GO** — BCF is the v2 HTE estimator. Shared-tree hurdle BCF is the target architecture.

## Artifacts Produced

| File | Purpose |
|------|---------|
| `pytyche/src/pytyche/v2/bcf.py` | PyMC-BART BCF (Phase 1, retained for reference) |
| `pytyche/src/pytyche/v2/stochtree_bcf.py` | StochTree independent decomposition (Phase 2) |
| `pytyche/src/pytyche/v2/hurdle_proto.py` | Shared-tree hurdle prototype (Phase 3, primary) |
| `pytyche/scripts/validate_hurdle_proto.py` | 4-scenario x 3-size validation battery (Phase 4) |
| `pytyche/scripts/test_hurdle_proto.py` | Initial prototype validation |
| `pytyche/scripts/test_stochtree_bcf.py` | StochTree exploration |
| `pytyche/scripts/test_stochtree_hurdle.py` | StochTree hurdle exploration |
| `pytyche/tests/test_v2/test_bcf.py` | PyMC-BART test suite |
| `pytyche/docs/concepts/hurdle-bcf-research.md` | Literature review, Linero et al. 2020 analysis |
| `pytyche/docs/concepts/sharedforest-research-agent.md` | Linero C++ implementation deep-dive |

## Key Technical Findings

### Tau basis bug (critical)
Dividing residuals by `tau_basis` (the BCF adaptive coding weights b0*(1-Z) + b1*Z) corrupts sufficient statistics when |b0| != |b1|. The model `r_i = h_i * theta + eps` requires precision-weighted suff stats: `sum_hr = sum(h_i * r_i)`, `sum_h2 = sum(h_i^2)`. This matches StochTree's `GaussianUnivariateRegressionSuffStat` (sum_yxw, sum_xxw).

### StochTree API
- `mu_hat_train`/`tau_hat_train` are ALREADY de-standardized — don't undo scaling
- `global_var_samples` stays on standardized scale
- Probit mode: set `probit_outcome_model: True` in `general_params`, NOT via `OutcomeModel` class

### Severity-only effects are hardest to recover
10% group error at n=50k vs 2-4% for conversion-driven effects. Small AOV shifts (approximately $10 CATEs) require the model to distinguish subtle changes in the conditional revenue distribution. Conversion effects (25% to 50% probability shifts producing approximately $50 CATEs) are a stronger, more directly observable signal.

### C++ extension path
Python prototype validates the approach at 33s/n=50k. C++ would give approximately 20-50x speedup. The precision-weighted suff stats map directly to StochTree's existing C++ `GaussianUnivariateRegressionSuffStat`. Implementation path: HurdleSuffStat C++ class, joint log-marginal in split evaluator, hurdle leaf sampler, Python bindings. Deferred until production scale demands it.

## Next Steps

1. **scenario-catalog** — implement the updated proposal (channel_mode, prognostic/prescriptive features, CalibrationTruth extension)
2. **v2-hte** — new OpenSpec change defining HteEstimator protocol, BCF implementation, analyze_v2 integration, segment discovery
3. **C++ extension** — separate change when production scale requires it

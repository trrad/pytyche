# Pytyche

Bayesian causal inference for zero-inflated outcomes — GPU-accelerated joint hurdle BCF with simulation-based calibration.

**Documentation:** <https://tradcliffe2.gitlab.io/tyche/>

**Status:** alpha. API not yet stable. Open-source under MIT.

## What it is

Pytyche fits Bayesian Causal Forests (BCF) for hurdle-distributed outcomes — the kind that show up in e-commerce revenue, healthcare costs, insurance claims, and other domains where most observations are zero and the non-zero values are continuous. The core algorithm is a JAX-based MCMC over two interleaved BART forests with shared tree structure and dual leaves: one for the conversion channel (probit), one for the severity channel (continuous, log-scale).

Around the algorithm sits the apparatus that makes it useful in practice:

- **Simulation-based calibration (SBC)** — diagnose whether posterior credible intervals deliver the coverage they claim, recalibrate via isotonic regression when they don't.
- **Sequential targeting** — Thompson allocation that respects calibrated posterior uncertainty.
- **DGP generators** — programmatic data-generating processes for SBC sweeps and methodology development.
- **Honest contracts** — type-level separation of observed data from ground truth, so analysis code structurally cannot peek at what it shouldn't see.

## Why it exists

BCF posteriors at production scale are structurally miscalibrated — BART's regularization prior narrows credible intervals for better point estimation at the cost of honest uncertainty. The standard fix (run more chains, better sampler) doesn't help. The actual fix is empirical: SBC across realistic DGPs, then isotonic recalibration. This requires hundreds of full posterior fits, which is a multi-week research project on CPU.

GPU BCF makes that loop cheap enough to run routinely. Speed isn't the contribution — speed is what unlocks the contribution.

## Install

```bash
# Library only (CPU JAX, no BCF backend)
pip install pytyche

# With GPU JAX (CUDA 12)
pip install pytyche[gpu]

# With CPU BCF backend (StochTree)
pip install pytyche[cpu-bcf]
```

## Quick start

*(Will be filled in once the first end-to-end usage works in this repo.)*

## Documentation

Sphinx docs at `docs/`. Build with:

```bash
pip install -e '.[docs]'
sphinx-build docs docs/_build
```

## Development

See `CLAUDE.md` for project principles, `CLAUDE-AGENT.md` for the implementation subagent guide, and `docs/concepts/testing-philosophy.md` for the rationale behind pytyche's testing practices. OpenSpec workflow under `openspec/`.

## License

MIT — see `LICENSE`. Built on [bartz](https://github.com/Gattocrucco/bartz) (MIT) by Petrillo.

Source: https://gitlab.com/tradcliffe2/tyche  (package name `pytyche` on PyPI; repo name `tyche` on GitLab)

## Citation

*(Will be filled in once a methodology paper is up.)*

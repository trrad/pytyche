# Concept Docs

Explanation-tier documentation for pytyche — the "why" and "how things relate"
material that doesn't fit in tutorials, how-to guides, or API reference.

## Index

| Document | What it covers |
|---|---|
| [bartz-bcf-gpu-plan.md](bartz-bcf-gpu-plan.md) | Why GPU BCF via bartz, what bartz already provides, the two-forest architecture for hurdle outcomes |
| [bcf-calibration-at-scale.md](bcf-calibration-at-scale.md) | Empirical findings on BCF posterior coverage at scale, the structural miscalibration story, where SBC R(p) recalibration fits in |
| [hurdle-bcf-research.md](hurdle-bcf-research.md) | Joint hurdle BCF research — Linero shared-trees, dual-leaf MCMC, severity calibration |
| [sequential-targeting.md](sequential-targeting.md) | Thompson allocation methodology — within-experiment optimization using calibrated posteriors |
| [severity-calibration-decision-framework.md](severity-calibration-decision-framework.md) | Decision framework for severity calibration — when each correction approach applies |
| [severity-calibration-research.md](severity-calibration-research.md) | Empirical research notes on severity calibration approaches and their failure modes |
| [sharedforest-research-agent.md](sharedforest-research-agent.md) | Detailed analysis of Linero's C++ SharedForest implementation — the reference for joint hurdle BCF |
| [statistical-honesty.md](statistical-honesty.md) | The contracts.py honest-uncertainty system — type-level separation of observed data from ground truth |
| [synthetic-pre-optimization.md](synthetic-pre-optimization.md) | LLM-driven session generation + SBC recalibration → screening real experiments before they touch real traffic |

## What goes here vs. elsewhere

- **Concept (here):** *why* something works the way it does, *how* it relates to other components, *what* the design tradeoffs are. No code listings beyond illustrative snippets.
- **Tutorials (`../tutorials/`):** end-to-end walkthroughs that produce a working result. Written *alongside* the work, not upfront.
- **How-to (`../how-to/`):** task-oriented recipes (e.g., "how to add a custom DGP generator"). Written *alongside* the work.
- **Reference (`../reference/`):** auto-generated from docstrings via Sphinx.
- **Specs (`../../openspec/specs/`):** behavioral contracts with testable scenarios.

If something has testable scenarios, it's a spec. If it explains *why*, it's a concept doc.

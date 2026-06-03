---
title: Installation
review-state: drafting
last-human-review: 2026-06-03
depends-on:
  - pyproject.toml
owner: tradcliffe
---

# Installation

## Library only (CPU JAX)

```bash
pip install pytyche
```

This pulls JAX on the CPU path. Fine for small experiments, the
testable subset of the tutorials, and prototyping. **For anything
larger than a few thousand rows you want the GPU extra below.**

## With GPU JAX

```bash
pip install 'pytyche[gpu]'
```

Requires a CUDA-12-capable JAX wheel. The library is designed
around GPU execution at scale — the per-round joint hurdle fit hits
4.5–8.6× speedup at n=750k versus the CPU StochTree backend, and the
single-channel paths hit 17–63× from n=250k through n=2M. The
calibration loop (hundreds of fits per SBC sweep) only becomes
practical on a GPU.

## Development install (editable, all extras)

```bash
git clone --recurse-submodules https://gitlab.com/tradcliffe2/tyche
cd tyche
uv sync --all-extras
```

This pulls the [bartz](https://github.com/Gattocrucco/bartz) fork as
a submodule (the GPU BART kernels pytyche fits on top of). The
`--all-extras` flag installs the `docs`, `dev`, `gpu`, and
`cpu-bcf` extras together — the canonical setup for working on the
library itself.

:::{note}
`uv sync --extra <name>` removes packages from extras you don't
list — that's `uv`'s documented behavior but a footgun in this repo
because the editable `[tool.uv.sources]` for bartz + stochtree get
clobbered. **Always use `uv sync --all-extras`** for environment
work in this repo, or explicitly name every extra you need.
:::

## Verify

```bash
python -c "import pytyche; print(pytyche.__version__)"
```

Should print a version string and exit cleanly. If it doesn't, JAX
is probably misconfigured for your CUDA install — see the [JAX
installation guide](https://docs.jax.dev/en/latest/installation.html)
for platform-specific troubleshooting.

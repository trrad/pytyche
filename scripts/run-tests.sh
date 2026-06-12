#!/usr/bin/env bash
# Run pytyche tests at a chosen tier.
#
# Usage:
#   ./scripts/run-tests.sh [tier] [-- extra args...]
#
# Tiers:
#   lint         ruff check src tests — the exact CI lint invocation (< 2s)
#   docs         sphinx -W html build — the exact CI docs-build gate (needs [docs] extra)
#   fast         Unit logic only — no statistical/MCMC/GPU (parallel via xdist)
#   standard     Default — includes statistical, excludes slow/calibration/gpu
#   full         Everything including slow + calibration
#   calibration  Calibration scorecard tests only
#   gpu          Runs pytest inside localhost/pytyche-gpu:latest with GPU access
#
# Extra args after tier (or after --) are passed through to pytest.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

info()  { printf '\033[1;34m==> %s\033[0m\n' "$1"; }
ok()    { printf '\033[1;32m  ✓ %s\033[0m\n' "$1"; }
fail()  { printf '\033[1;31m  ✗ %s\033[0m\n' "$1"; exit 1; }

usage() {
  cat <<EOF
Usage: $(basename "$0") [tier] [-- extra args...]

Tiers:
  lint         ruff check src tests (exactly what CI runs)
  docs         sphinx -W html build (exactly what CI docs-build runs)
  fast         Unit logic only (excludes statistical, slow, gpu)
  standard     Default — statistical included, gpu/slow/calibration excluded
  full         Everything including slow + calibration
  calibration  Calibration scorecard tests only
  gpu          Runs pytest inside localhost/pytyche-gpu:latest

Examples:
  $(basename "$0") fast                    # all fast-tier tests
  $(basename "$0") standard tests/test_bcf # single subtree, standard tier
  $(basename "$0") fast -- -k "test_name"  # fast + pytest -k filter
  $(basename "$0") gpu tests/test_bcf/test_contract.py
EOF
  exit 1
}

# ── Parse arguments ────────────────────────────────────────────────────
TIER="standard"
if [[ $# -gt 0 ]]; then
  case "$1" in
    lint|docs|fast|standard|full|calibration|gpu) TIER="$1"; shift ;;
    -h|--help) usage ;;
  esac
fi

# Strip optional -- separator
[[ ${1:-} == "--" ]] && shift

cd "$REPO_ROOT"

# ── Run ────────────────────────────────────────────────────────────────
PYTEST="uv run python -m pytest"

case "$TIER" in
  lint)
    info "pytyche lint (ruff check src tests — identical to CI)"
    uv run --no-sync ruff check src tests "$@"
    ok "Lint passed: ruff (src tests)"
    exit 0
    ;;
  docs)
    info "pytyche docs build (sphinx -W -b html — identical to CI docs-build)"
    uv run --no-sync sphinx-build -W -b html docs/ docs/_build/html "$@"
    ok "Docs build passed: sphinx -W (no warnings)"
    exit 0
    ;;
  fast)
    # Parallel via xdist: fast tier is pure unit logic (the conftest tripwire
    # + marker discipline keep MCMC out), so worker processes are safe.
    # JAX_PLATFORMS=cpu — the tier excludes GPU tests by definition, and
    # without it every worker initializes CUDA at import time and XLA's
    # per-process preallocation OOMs the device.
    # Statistical/GPU tiers stay sequential — never run GPU fits concurrently.
    info "pytyche tests (fast — no statistical, no slow, no gpu; -n auto, CPU JAX)"
    JAX_PLATFORMS=cpu $PYTEST -n auto -m "not statistical and not slow and not gpu" "$@"
    ;;
  standard)
    info "pytyche tests (standard — statistical included; gpu/slow/calibration/benchmark excluded)"
    $PYTEST -m "not gpu and not slow and not calibration and not benchmark" "$@"
    ;;
  full)
    info "pytyche tests (full — including slow + calibration + gpu)"
    $PYTEST -o "addopts=-v" "$@"
    ;;
  calibration)
    info "pytyche tests (calibration scorecard only)"
    $PYTEST -m calibration "$@"
    ;;
  gpu)
    PYTYCHE_GPU_IMAGE="${PYTYCHE_GPU_IMAGE:-localhost/pytyche-gpu:latest}"
    info "pytyche tests (gpu) inside $PYTYCHE_GPU_IMAGE"
    if [[ $# -eq 0 ]]; then
      set -- tests/test_bcf
    fi
    podman run --rm \
      --device nvidia.com/gpu=all \
      --security-opt label=disable \
      -v "$REPO_ROOT":/workspace:Z \
      -w /workspace \
      -e PYTHONPATH=/workspace/src \
      -e XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 \
      "$PYTYCHE_GPU_IMAGE" \
      bash -c "pip install -q pytest pytest-cov >/dev/null 2>&1 && python -m pytest $*"
    ;;
  *)
    fail "Unknown tier: $TIER"
    ;;
esac

ok "Tests passed: pytyche ($TIER)"

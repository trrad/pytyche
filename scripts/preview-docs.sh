#!/usr/bin/env bash
# Preview the pytyche docs site locally with live-reload.
#
# Usage:
#   ./scripts/preview-docs.sh [port]
#
# Binds to all interfaces (0.0.0.0) so the site is reachable from
# any device on the Tailscale mesh / local network. Default port is
# 8765 (uncommon, avoids collision with the usual 8000/8080).
#
# Exposes a sphinx-autobuild process: rebuilds + reloads when files
# in docs/ change. No caddy / TLS wrapper here; expose through your
# existing caddy + tailscale setup if you want https.
#
# First run:
#   uv sync --all-extras   (pulls sphinx-autobuild from the docs extra)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PORT="${1:-8765}"

DOCS_SRC="${REPO_ROOT}/docs"
DOCS_OUT="${REPO_ROOT}/docs/_build/html"

info()  { printf '\033[1;34m==> %s\033[0m\n' "$1"; }
ok()    { printf '\033[1;32m  ✓ %s\033[0m\n' "$1"; }
fail()  { printf '\033[1;31m  ✗ %s\033[0m\n' "$1"; exit 1; }

# Resolve the tailscale IP if available, for the URL we print.
TS_IP=""
if command -v tailscale >/dev/null 2>&1; then
    TS_IP="$(tailscale ip -4 2>/dev/null | head -n1 || true)"
fi
HOSTNAME_FQDN="$(hostname -f 2>/dev/null || hostname)"

# Ignore patterns: keep the autobuilder from chasing _build/ or scratch/
IGNORE_GLOBS=(
    "${DOCS_OUT}/*"
    "${DOCS_SRC}/scratch/*"
    "${DOCS_SRC}/_autosummary/*"
    "${DOCS_SRC}/.doctrees/*"
)

info "pytyche docs preview"
echo "  Source:  ${DOCS_SRC}"
echo "  Output:  ${DOCS_OUT}"
echo "  Bind:    0.0.0.0:${PORT}"
echo "  Local:   http://localhost:${PORT}"
[ -n "${TS_IP}" ] && echo "  Tailnet: http://${TS_IP}:${PORT}"
echo "  Host:    http://${HOSTNAME_FQDN}:${PORT}"
echo

# Build the --ignore flag list
IGNORE_ARGS=()
for pat in "${IGNORE_GLOBS[@]}"; do
    IGNORE_ARGS+=(--ignore "${pat}")
done

cd "${REPO_ROOT}"
exec uv run --extra docs sphinx-autobuild \
    --host 0.0.0.0 \
    --port "${PORT}" \
    "${IGNORE_ARGS[@]}" \
    "${DOCS_SRC}" \
    "${DOCS_OUT}"

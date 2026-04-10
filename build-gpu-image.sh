#!/usr/bin/env bash
# Build the pytyche GPU image for RunPod.
# Copies stochtree source into the build context temporarily.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
STOCHTREE_SRC="${STOCHTREE_SRC:-$HOME/projects/stochtree-src}"

if [ ! -d "$STOCHTREE_SRC" ]; then
    echo "Error: stochtree source not found at $STOCHTREE_SRC"
    echo "Set STOCHTREE_SRC env var to the correct path"
    exit 1
fi

echo "Copying stochtree source into build context..."
rm -rf "$SCRIPT_DIR/stochtree-src"
cp -r "$STOCHTREE_SRC" "$SCRIPT_DIR/stochtree-src"

cleanup() { rm -rf "$SCRIPT_DIR/stochtree-src"; }
trap cleanup EXIT

TAG="sweep-$(date +%Y%m%d-%H%M%S)"

echo "Building pytyche-gpu image..."
podman build -f Containerfile.gpu \
    -t pytyche-gpu:latest \
    -t "pytyche-gpu:$TAG" \
    "$SCRIPT_DIR"

echo "Done. Images: pytyche-gpu:latest + pytyche-gpu:$TAG"
echo "For RunPod, use the versioned tag: pytyche-gpu:$TAG"

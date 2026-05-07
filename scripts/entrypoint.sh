#!/bin/bash
# Pod entrypoint: use volume scripts if present, else fall back to baked-in.
# First arg can be a script name (e.g., calibration_sweep_v2.py); defaults to calibration_sweep.py.
SCRIPT_NAME="${SWEEP_SCRIPT:-calibration_sweep.py}"

SCRIPT_DIR=/opt/pytyche/scripts
if [ -d /workspace/scripts ] && [ -f "/workspace/scripts/$SCRIPT_NAME" ]; then
    SCRIPT_DIR=/workspace/scripts
    echo "[entrypoint] Using volume scripts from /workspace/scripts/"
else
    echo "[entrypoint] Using baked-in scripts from /opt/pytyche/scripts/"
fi
exec python "$SCRIPT_DIR/$SCRIPT_NAME" "$@"

#!/bin/bash
# Pod entrypoint: use volume scripts if present, else fall back to baked-in
SCRIPT_DIR=/opt/pytyche/scripts
if [ -d /workspace/scripts ] && [ -f /workspace/scripts/calibration_sweep.py ]; then
    SCRIPT_DIR=/workspace/scripts
    echo "[entrypoint] Using volume scripts from /workspace/scripts/"
else
    echo "[entrypoint] Using baked-in scripts from /opt/pytyche/scripts/"
fi
exec python "$SCRIPT_DIR/calibration_sweep.py" "$@"

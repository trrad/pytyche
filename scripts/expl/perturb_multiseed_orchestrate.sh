#!/bin/bash
# Multi-seed Stage A vs Stage B sweep at the n=5000 matched config.
# Runs sequentially (single GPU). Logs per-fit to fit.log.
set -euo pipefail

ROOT=/var/home/tim/projects/pytyche/runs/perturb-multiseed-stageA-vs-B-2026-05-26
RUNNER=/var/home/tim/projects/pytyche/scripts/expl/perturb_multiseed_runner.py
STAGE_A_BARTZ=/tmp/bartz-4253a6a/src
STAGE_B_BARTZ=/var/home/tim/projects/bartz-ref/src

SEEDS="20260514 20260515 20260516 20260517"

mkdir -p "$ROOT"
echo "# multi-seed Stage A vs Stage B sweep — started $(date -u +%FT%TZ)" \
    > "$ROOT/MANIFEST.txt"
echo "# seeds: $SEEDS" >> "$ROOT/MANIFEST.txt"
echo "" >> "$ROOT/MANIFEST.txt"

for SEED in $SEEDS; do
    for IMPL in stageA stageB; do
        OUT="$ROOT/${IMPL}/seed_${SEED}"
        if [ -f "$OUT/summary.json" ]; then
            echo "[skip] $IMPL seed=$SEED — summary.json exists"
            continue
        fi
        if [ "$IMPL" = "stageA" ]; then
            BARTZ_PATH=$STAGE_A_BARTZ
        else
            BARTZ_PATH=$STAGE_B_BARTZ
        fi
        mkdir -p "$OUT"
        echo "[run]  $IMPL seed=$SEED  bartz=$BARTZ_PATH  -> $OUT"
        t0=$(date +%s)
        SEED=$SEED OUT_DIR="$OUT" PYTHONPATH="$BARTZ_PATH" \
            python "$RUNNER" > "$OUT/fit.log" 2>&1 || {
                echo "  FAILED — see $OUT/fit.log"
                continue
            }
        wall=$(( $(date +%s) - t0 ))
        cov90=$(jq -r '.cov90' "$OUT/summary.json" 2>/dev/null || echo "?")
        echo "  done in ${wall}s, cov90=$cov90"
        echo "$IMPL,seed=$SEED,wall=${wall}s,cov90=$cov90" \
            >> "$ROOT/MANIFEST.txt"
    done
done

echo "" >> "$ROOT/MANIFEST.txt"
echo "# done $(date -u +%FT%TZ)" >> "$ROOT/MANIFEST.txt"
echo "ALL DONE — manifest at $ROOT/MANIFEST.txt"

#!/usr/bin/env bash
# Batch experiment: GFR sweep × multiple seeds
# Tests coverage calibration across GFR levels (0, 3, 5, 10) and 5 seeds.
# Expected runtime: ~5 hours at 250k visitors, 4 chains on P5000.
#
# Usage: bash scripts/batch_gfr_sweep.sh 2>&1 | tee runs/batch_gfr_sweep.log

set -euo pipefail

SEEDS=(42 123 456 789 1024)
GFR_LEVELS=(0 3 5 10)
N=250000
CHAINS=4
MCMC=500
BATCH_DIR="runs/batch_gfr_sweep_$(date -u +%Y%m%d_%H%M%S)"

mkdir -p "$BATCH_DIR"

echo "================================================"
echo "GFR Sweep Batch Experiment"
echo "  N=$N, chains=$CHAINS, mcmc=$MCMC"
echo "  GFR levels: ${GFR_LEVELS[*]}"
echo "  Seeds: ${SEEDS[*]}"
echo "  Total runs: $(( ${#SEEDS[@]} * ${#GFR_LEVELS[@]} ))"
echo "  Output: $BATCH_DIR"
echo "  Started: $(date -u)"
echo "================================================"

run_idx=0
total=$(( ${#SEEDS[@]} * ${#GFR_LEVELS[@]} ))

for gfr in "${GFR_LEVELS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        run_idx=$((run_idx + 1))

        # No GFR needs more burn-in for cold-start convergence
        if [ "$gfr" -eq 0 ]; then
            burnin=2000
        else
            burnin=200
        fi

        label="gfr${gfr}_seed${seed}"
        echo ""
        echo "--- [$run_idx/$total] $label (burnin=$burnin) --- $(date -u)"

        python scripts/run_bcf_diagnostics.py \
            --estimator gpu \
            --n "$N" \
            --num-chains "$CHAINS" \
            --num-gfr "$gfr" \
            --num-burnin "$burnin" \
            --num-mcmc "$MCMC" \
            --gfr-backend cpu \
            --seed "$seed" \
            2>&1

        # Find the most recent run directory and symlink it
        latest=$(ls -td runs/*_bcf_diag/ | head -1)
        ln -sfn "$(realpath "$latest")" "$BATCH_DIR/$label"
        echo "  -> $latest"
    done
done

echo ""
echo "================================================"
echo "Batch complete: $(date -u)"
echo "================================================"

# Summary table
echo ""
echo "Extracting summary..."
python3 scripts/summarize_gfr_sweep.py "$BATCH_DIR" 2>&1 | tee "$BATCH_DIR/summary_table.txt"

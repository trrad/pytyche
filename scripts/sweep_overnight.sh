#!/usr/bin/env bash
# Overnight calibration sweep — March 2026
# ~8h budget, ordered by priority (250k last)
set -e

SCRIPT="pytyche/scripts/diag_multichain.py"
cd /var/home/tim/projects/stoa-stack

echo "=== Sweep started: $(date) ==="

# --- 50k: chain count scaling ---
echo "=== [1/6] 50k 12ch 500mcmc ===" && date
python $SCRIPT --n 50000 --chains 12 --num-gfr 10 --num-burnin 50 --num-mcmc 500 \
  --out runs/sweep_50k_12ch_mcmc500.pkl 2>&1

echo "=== [2/6] 50k 16ch 500mcmc ===" && date
python $SCRIPT --n 50000 --chains 16 --num-gfr 10 --num-burnin 50 --num-mcmc 500 \
  --out runs/sweep_50k_16ch_mcmc500.pkl 2>&1

# --- 50k: MCMC length ---
echo "=== [3/6] 50k 8ch 1000mcmc ===" && date
python $SCRIPT --n 50000 --chains 8 --num-gfr 10 --num-burnin 50 --num-mcmc 1000 \
  --out runs/sweep_50k_8ch_mcmc1000.pkl 2>&1

# --- 100k: scale test ---
echo "=== [4/6] 100k 8ch 500mcmc ===" && date
python $SCRIPT --n 100000 --chains 8 --num-gfr 10 --num-burnin 50 --num-mcmc 500 \
  --out runs/sweep_100k_8ch_mcmc500.pkl 2>&1

echo "=== [5/6] 100k 8ch 1000mcmc ===" && date
python $SCRIPT --n 100000 --chains 8 --num-gfr 10 --num-burnin 50 --num-mcmc 1000 \
  --out runs/sweep_100k_8ch_mcmc1000.pkl 2>&1

# --- 250k: last (longest) ---
echo "=== [6/6] 250k 4ch 500mcmc ===" && date
python $SCRIPT --n 250000 --chains 4 --num-gfr 10 --num-burnin 50 --num-mcmc 500 \
  --out runs/sweep_250k_4ch_mcmc500.pkl 2>&1

echo "=== Sweep complete: $(date) ==="

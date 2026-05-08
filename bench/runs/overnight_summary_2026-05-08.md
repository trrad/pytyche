# Overnight bench summary — 2026-05-08 12:30

Hardware: `Quadro RTX 5000 16GB / Xeon Gold 6130 / 192GB` (id `rtx5000-32core`)

Chart: `bench/results/chart.png`

## Speedup ratios (cpu_stochtree wallclock / gpu wallclock)

### continuous

| n | n_chains | speedup |
|---|---:|---:|
| 50,000 | 1 | 5.23× |
| 250,000 | 1 | 17.56× |
| 1,000,000 | 1 | 46.36× |
| 2,000,000 | 1 | 62.67× |

### binary

| n | n_chains | speedup |
|---|---:|---:|
| 50,000 | 1 | 6.24× |
| 250,000 | 1 | 19.42× |

### joint_hurdle

| n | n_chains | speedup |
|---|---:|---:|
| 250,000 | 1 | 4.79× |
| 500,000 | 1 | 7.09× |
| 750,000 | 1 | 8.67× |
| 50,000 | 4 | 2.35× |
| 250,000 | 4 | 3.98× |
| 500,000 | 4 | 4.55× |
| 750,000 | 4 | 4.53× |


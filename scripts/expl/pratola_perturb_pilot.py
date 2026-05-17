"""Perturb pilot — does bartz's plain-perturb step (Pratola §3) bump cov90?

Runs bartz on the Friedman setup twice at identical config: baseline
(grow/prune only) vs perturb-enabled (the new per-sweep all-internal-nodes
cutpoint-perturbation step). Reports cov90 + mean width for both — the
"real test" of whether perturb delivers the OpenBT-style coverage bump.

OpenBT reference (matched n=5000 seed 20260513): cell A 0.650 -> cell C
(rot+pcv) 0.847. We expect perturb-on to lift cov90 well above baseline.

Usage:
  PYTHONPATH=src python3 scripts/expl/pratola_perturb_pilot.py \\
    --n 2000 --ntree 100 --nskip 2000 --ndpost 2000 --seed 20260513
"""
from __future__ import annotations

import argparse
import time

from pratola_friedman_replication import (
    make_data,
    fit_bartz_nonlocal,
    coverage_and_width,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--p", type=int, default=10)
    ap.add_argument("--sigma2", type=float, default=0.1)
    ap.add_argument("--ntree", type=int, default=100)
    ap.add_argument("--nskip", type=int, default=2000)
    ap.add_argument("--ndpost", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20260513)
    ap.add_argument("--sigest", type=float, default=2.4049,
                    help="match OpenBT-Pratola-HP sigest")
    args = ap.parse_args()

    print(f"Perturb pilot — Friedman n={args.n} ntree={args.ntree} "
          f"nskip={args.nskip} ndpost={args.ndpost} seed={args.seed}", flush=True)
    X_tr, y_tr, f_tr, X_te, y_te, f_te = make_data(
        args.n, args.p, args.sigma2, args.seed
    )

    for label, perturb in [("baseline (grow/prune)", False),
                           ("perturb-enabled", True)]:
        print(f"\n=== {label} ===", flush=True)
        t0 = time.time()
        draws, elapsed, _ = fit_bartz_nonlocal(
            X_tr, y_tr, X_te,
            ntree=args.ntree, ndpost=args.ndpost, nskip=args.nskip,
            seed=args.seed, rotate_prob=0.0, perturb_cv_prob=0.0,
            perturb=perturb, sigest=args.sigest,
        )
        cov90, mean_w, med_w = coverage_and_width(f_te, draws, 0.9)
        cov50, _, _ = coverage_and_width(f_te, draws, 0.5)
        print(f"  fit {elapsed:.0f}s (wall {time.time()-t0:.0f}s)", flush=True)
        print(f"  cov50={cov50:.4f}  cov90={cov90:.4f}  "
              f"mean_w90={mean_w:.4f}", flush=True)


if __name__ == "__main__":
    main()

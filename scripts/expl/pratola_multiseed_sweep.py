"""Multi-seed bartz-vs-OpenBT calibration sweep on matched Friedman data.

Phases (run via --phase):
  gen       — generate Friedman data for every seed (gen_data.py RNG order)
  bartz     — fit bartz 3 cells per seed (GPU; sequential), save draws
  openbt    — run OpenBT 3 cells per seed (CPU; via run_pipeline_pratola.py)
  aggregate — per-seed coverage metrics, mean±std table, plots

bartz (GPU) and openbt (CPU) phases are independent and can run concurrently.

Config matches the openbt-golden refs: n_train=1500, n_test=5000, ntree=200,
nskip=2000, ndpost=2000, Pratola HPs. Cell A grow/prune, B +rotate, C +rotate+pcv.

Usage:
  python scripts/expl/pratola_multiseed_sweep.py --phase gen
  PYTHONPATH=src python scripts/expl/pratola_multiseed_sweep.py --phase bartz
  python scripts/expl/pratola_multiseed_sweep.py --phase openbt
  python scripts/expl/pratola_multiseed_sweep.py --phase aggregate
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("/var/home/tim/projects/pytyche/runs/pratola-multiseed-2026-05-15")
DATA = ROOT / "data"
GOLDEN = Path("/var/home/tim/projects/pytyche/runs/openbt-golden")
PIPELINE = GOLDEN / "run_pipeline_pratola.py"

SEEDS = [20260513, 20260514, 20260515, 20260516, 20260517,
         20260518, 20260519, 20260520, 20260521, 20260522]

N_TRAIN = 1500
N_GEN = 5000   # gen_data.py generates 5000; pipeline takes first N_TRAIN
N_TEST = 5000
P = 10
SIGMA2 = 0.1
SIGMA = float(np.sqrt(SIGMA2))
NTREE = 200
NSKIP = 2000
NDPOST = 2000
SIGEST = 2.4049  # matches OpenBT-Pratola-HP; recomputed per-seed by OpenBT

# (label, bartz_rotate_prob, bartz_pcv_prob)
CELLS = [("a", 0.0, 0.0), ("b", 0.2, 0.0), ("c", 0.2, 0.2)]
COVERAGE_LEVELS = [0.10, 0.25, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]


def friedman(X):
    return (10.0 * np.sin(np.pi * X[:, 0] * X[:, 1])
            + 20.0 * (X[:, 2] - 0.5) ** 2
            + 10.0 * X[:, 3] + 5.0 * X[:, 4])


# --------------------------------------------------------------------------
def phase_gen():
    """Generate Friedman data per seed (gen_data.py RNG order: X_tr, X_te,
    f_tr, f_te, eps_tr, eps_te)."""
    DATA.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        d = DATA / f"seed_{seed}"
        d.mkdir(exist_ok=True)
        rng = np.random.default_rng(seed)
        X_tr = rng.uniform(0.0, 1.0, size=(N_GEN, P))
        X_te = rng.uniform(0.0, 1.0, size=(N_TEST, P))
        f_tr = friedman(X_tr)
        f_te = friedman(X_te)
        eps_tr = rng.normal(0.0, SIGMA, size=N_GEN)
        eps_te = rng.normal(0.0, SIGMA, size=N_TEST)
        y_tr = f_tr + eps_tr
        y_te = f_te + eps_te
        np.savetxt(d / "x_train.txt", X_tr, fmt="%.10g")
        np.savetxt(d / "y_train.txt", y_tr, fmt="%.10g")
        np.savetxt(d / "x_test.txt", X_te, fmt="%.10g")
        np.savetxt(d / "y_test.txt", y_te, fmt="%.10g")
        np.savetxt(d / "f_test.txt", f_te, fmt="%.10g")
        print(f"  seed {seed}: wrote data ({N_GEN} train / {N_TEST} test)")
    print(f"phase gen done — {len(SEEDS)} seeds in {DATA}")


# --------------------------------------------------------------------------
def phase_bartz():
    """Fit bartz 3 cells per seed on first N_TRAIN points; save draws."""
    sys.path.insert(0, "/var/home/tim/projects/pytyche/src")
    sys.path.insert(0, str(Path(__file__).parent))
    from pratola_friedman_replication import fit_bartz_nonlocal

    for seed in SEEDS:
        d = DATA / f"seed_{seed}"
        outdir = ROOT / f"seed_{seed}" / "bartz"
        outdir.mkdir(parents=True, exist_ok=True)
        X_tr = np.loadtxt(d / "x_train.txt")[:N_TRAIN]
        y_tr = np.loadtxt(d / "y_train.txt")[:N_TRAIN]
        X_te = np.loadtxt(d / "x_test.txt")
        for lbl, rot, pcv in CELLS:
            done_marker = outdir / f"cell_{lbl}.npy"
            if done_marker.exists():
                print(f"  seed {seed} cell {lbl}: already done, skip")
                continue
            t0 = time.time()
            draws, elapsed, _ = fit_bartz_nonlocal(
                X_tr, y_tr, X_te,
                ntree=NTREE, ndpost=NDPOST, nskip=NSKIP, seed=seed,
                rotate_prob=rot, perturb_cv_prob=pcv, sigest=SIGEST,
            )
            np.save(done_marker, draws.astype(np.float32))
            print(f"  seed {seed} cell {lbl}: bartz fit {elapsed:.0f}s "
                  f"(wall {time.time()-t0:.0f}s)", flush=True)
    print("phase bartz done")


# --------------------------------------------------------------------------
def phase_openbt():
    """Run OpenBT pipeline per seed via run_pipeline_pratola.py."""
    tmp_data = Path("/tmp/openbt_friedman")
    tmp_runs = Path("/tmp/openbt_runs")
    for seed in SEEDS:
        d = DATA / f"seed_{seed}"
        outdir = ROOT / f"seed_{seed}" / "openbt"
        outdir.mkdir(parents=True, exist_ok=True)
        if all((outdir / f"cell_{lbl}.mdraws").exists() for lbl, _, _ in CELLS):
            print(f"  seed {seed}: openbt already done, skip")
            continue
        # Stage data where the pipeline expects it.
        tmp_data.mkdir(parents=True, exist_ok=True)
        for fn in ["x_train.txt", "y_train.txt", "x_test.txt",
                   "y_test.txt", "f_test.txt"]:
            shutil.copy(d / fn, tmp_data / fn)
        tag = f"ms{seed}"
        env = os.environ.copy()
        env["OBT_TAG"] = tag
        env["OBT_NTRAIN"] = str(N_TRAIN)
        env["OBT_NSKIP"] = str(NSKIP)
        env["OBT_NDPOST"] = str(NDPOST)
        t0 = time.time()
        log = outdir / "pipeline.log"
        with log.open("w") as lf:
            proc = subprocess.run(
                [sys.executable, str(PIPELINE)],
                stdout=lf, stderr=subprocess.STDOUT, env=env,
            )
        if proc.returncode != 0:
            print(f"  !! seed {seed}: pipeline exited {proc.returncode} "
                  f"(see {log})", flush=True)
            continue
        # Collect mdraws.
        for lbl, _, _ in CELLS:
            src = tmp_runs / f"cell_{lbl}_{tag}" / "model.mdraws0"
            if src.exists():
                shutil.copy(src, outdir / f"cell_{lbl}.mdraws")
            else:
                print(f"  !! seed {seed} cell {lbl}: missing {src}", flush=True)
        print(f"  seed {seed}: openbt done ({time.time()-t0:.0f}s)", flush=True)
    print("phase openbt done")


# --------------------------------------------------------------------------
def coverage_curve(f, d):
    cov, mw = [], []
    for lv in COVERAGE_LEVELS:
        lo, hi = (1 - lv) / 2, 1 - (1 - lv) / 2
        ql, qh = np.quantile(d, lo, axis=0), np.quantile(d, hi, axis=0)
        cov.append(float(((f >= ql) & (f <= qh)).mean()))
        mw.append(float(np.mean(qh - ql)))
    return cov, mw


def phase_aggregate():
    """Per-seed coverage; mean±std across seeds; table + plots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    per_seed = {"bartz": {c: [] for c, _, _ in CELLS},
                "openbt": {c: [] for c, _, _ in CELLS}}
    cov_curves = {"bartz": {c: [] for c, _, _ in CELLS},
                  "openbt": {c: [] for c, _, _ in CELLS}}
    seeds_used = []
    for seed in SEEDS:
        d = DATA / f"seed_{seed}"
        f_test = friedman(np.loadtxt(d / "x_test.txt"))
        bdir = ROOT / f"seed_{seed}" / "bartz"
        odir = ROOT / f"seed_{seed}" / "openbt"
        ok = True
        seed_cov = {"bartz": {}, "openbt": {}}
        for lbl, _, _ in CELLS:
            bf = bdir / f"cell_{lbl}.npy"
            of = odir / f"cell_{lbl}.mdraws"
            if not (bf.exists() and of.exists()):
                ok = False
                break
            bd = np.load(bf).astype(np.float64)
            # bartz fit on raw (uncentered) y → draws already in friedman scale
            bcov, _ = coverage_curve(f_test, bd)
            od = np.loadtxt(of)
            ocov, _ = coverage_curve(f_test, od)
            seed_cov["bartz"][lbl] = bcov
            seed_cov["openbt"][lbl] = ocov
        if not ok:
            print(f"  seed {seed}: incomplete, skipping")
            continue
        seeds_used.append(seed)
        for sysn in ["bartz", "openbt"]:
            for lbl, _, _ in CELLS:
                per_seed[sysn][lbl].append(seed_cov[sysn][lbl][7])  # cov90
                cov_curves[sysn][lbl].append(seed_cov[sysn][lbl])

    print(f"\n=== Multi-seed summary ({len(seeds_used)} seeds: {seeds_used}) ===\n")
    print(f"  {'system':<8} {'cell A':>14} {'cell B':>14} {'cell C':>14} "
          f"{'ΔB-A':>14} {'ΔC-A':>14}")
    summary = {}
    for sysn in ["bartz", "openbt"]:
        a = np.array(per_seed[sysn]["a"])
        b = np.array(per_seed[sysn]["b"])
        c = np.array(per_seed[sysn]["c"])
        summary[sysn] = {
            "cov90_a": [float(a.mean()), float(a.std())],
            "cov90_b": [float(b.mean()), float(b.std())],
            "cov90_c": [float(c.mean()), float(c.std())],
            "delta_b_a": [float((b - a).mean()), float((b - a).std())],
            "delta_c_a": [float((c - a).mean()), float((c - a).std())],
            "per_seed": {"a": a.tolist(), "b": b.tolist(), "c": c.tolist()},
        }
        print(f"  {sysn:<8} "
              f"{a.mean():>7.3f}±{a.std():<6.3f} "
              f"{b.mean():>7.3f}±{b.std():<6.3f} "
              f"{c.mean():>7.3f}±{c.std():<6.3f} "
              f"{(b-a).mean():>+7.3f}±{(b-a).std():<6.3f} "
              f"{(c-a).mean():>+7.3f}±{(c-a).std():<6.3f}")

    (ROOT / "summary.json").write_text(json.dumps(
        {"seeds": seeds_used, "summary": summary}, indent=2))

    # Plot: per-cell cov90 with seed scatter + mean.
    fig, ax = plt.subplots(figsize=(9, 6))
    cell_x = {"a": 0, "b": 1, "c": 2}
    for sysn, off, col in [("bartz", -0.12, "tab:blue"),
                           ("openbt", 0.12, "tab:green")]:
        for lbl, _, _ in CELLS:
            vals = per_seed[sysn][lbl]
            x = cell_x[lbl] + off
            ax.scatter([x] * len(vals), vals, color=col, alpha=0.4, s=25)
            ax.plot([x - 0.06, x + 0.06],
                    [np.mean(vals)] * 2, color=col, lw=3)
        ax.plot([], [], color=col, lw=3, label=sysn)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["A: grow/prune", "B: +rotate", "C: +rotate+pcv"])
    ax.axhline(0.9, color="black", ls=":", lw=1, label="nominal 90%")
    ax.set_ylabel("cov90")
    ax.set_title(f"cov90 across {len(seeds_used)} seeds — bartz vs OpenBT "
                 f"(Friedman n=1500, matched data)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(ROOT / "plot_cov90_multiseed.png", dpi=110)
    plt.close(fig)

    # Plot: mean calibration curves.
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    ax.plot([0, 1], [0, 1], "k:", lw=1, label="nominal")
    cc = {"a": "tab:gray", "b": "tab:orange", "c": "tab:red"}
    ss = {"bartz": "-", "openbt": "--"}
    for sysn in ["bartz", "openbt"]:
        for lbl, _, _ in CELLS:
            curves = np.array(cov_curves[sysn][lbl])
            mean_curve = curves.mean(axis=0)
            ax.plot(COVERAGE_LEVELS, mean_curve, ss[sysn], marker="o",
                    color=cc[lbl], lw=2, ms=5, alpha=0.85,
                    label=f"{sysn} {lbl}")
    ax.set_xlabel("Nominal coverage"); ax.set_ylabel("Empirical coverage")
    ax.set_title(f"Mean calibration curve across {len(seeds_used)} seeds")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9, ncol=2)
    fig.tight_layout(); fig.savefig(ROOT / "plot_calibration_multiseed.png", dpi=110)
    plt.close(fig)
    print(f"\nPlots + summary.json in {ROOT}")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True,
                    choices=["gen", "bartz", "openbt", "aggregate"])
    args = ap.parse_args()
    {"gen": phase_gen, "bartz": phase_bartz,
     "openbt": phase_openbt, "aggregate": phase_aggregate}[args.phase]()


if __name__ == "__main__":
    main()

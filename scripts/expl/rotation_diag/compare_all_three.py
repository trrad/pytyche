"""Compare cov90 across all three matched-config pilots: pre-fix, post-same-var-fix, post-prior-fix."""
import json
from pathlib import Path
import numpy as np

DIRS = {
    "pre-fix":            Path("/var/home/tim/projects/pytyche/runs/pratola-friedman-2026-05-14-multiseed"),
    "post-same-var":      Path("/var/home/tim/projects/pytyche/runs/pratola-friedman-2026-05-14-after-samevar-fix-matched"),
    "post-prior":         Path("/var/home/tim/projects/pytyche/runs/pratola-friedman-2026-05-14-after-prior-fix"),
}
SEEDS = [20260513, 20260514, 20260515, 20260516, 20260517]
CELLS = ["a", "b", "c"]
NTREE = 100


def load(run_dir, seed, cell):
    p = run_dir / f"seed{seed}_cell{cell}.json"
    if not p.exists():
        return None
    d = json.load(open(p))
    for k, v in d["results"].items():
        if k.startswith("bartz_grow_prune__") or k.startswith("bartz_rotate"):
            return v
    return None


def summary(run_dir, label):
    print(f"\n===== {label} ({run_dir.name}) =====")
    print(f"{'cell':<6} {'mean cov90':>10} {'std cov90':>10} {'mean width':>12} {'rot acc':>10} {'pcv acc':>10}")
    for cell in CELLS:
        cov90s, widths, rots, pcvs = [], [], [], []
        for seed in SEEDS:
            r = load(run_dir, seed, cell)
            if r is None:
                continue
            cov90s.append(r["cov90"])
            widths.append(r["mean_width"])
            acc = r.get("accept", {})
            rots.append(acc.get("main_mean_rotate_acc_per_step", 0) / NTREE)
            pcvs.append(acc.get("main_mean_perturb_cv_acc_per_step", 0) / NTREE)
        if not cov90s:
            continue
        print(f"{cell:<6} {np.mean(cov90s):>10.4f} {np.std(cov90s):>10.4f} {np.mean(widths):>12.4f} {np.mean(rots):>10.4f} {np.mean(pcvs):>10.4f}")


def delta():
    print("\n===== Δ_from_A across versions =====")
    print(f"{'cell':<6} {'pre':>10} {'+samevar':>10} {'+prior':>10}")
    for cell in CELLS:
        row = [cell]
        for label, run_dir in DIRS.items():
            cov_cell = np.mean([r["cov90"] for s in SEEDS if (r := load(run_dir, s, cell))])
            cov_a = np.mean([r["cov90"] for s in SEEDS if (r := load(run_dir, s, "a"))])
            row.append(f"{cov_cell - cov_a:+.4f}")
        print(f"{row[0]:<6} {row[1]:>10} {row[2]:>10} {row[3]:>10}")

    print("\nOpenBT cell B Δ from A: +0.055   (target direction)")
    print("OpenBT cell C Δ from A: +0.195")


for label, d in DIRS.items():
    summary(d, label)
delta()

"""Compare cov90 means/stds across cells, pre-fix vs post-same-var-fix."""
import json
from pathlib import Path
import numpy as np

PRE_DIR = Path("/var/home/tim/projects/pytyche/runs/pratola-friedman-2026-05-14-multiseed")
POST_DIR = Path("/var/home/tim/projects/pytyche/runs/pratola-friedman-2026-05-14-after-prior-fix")
SEEDS = [20260513, 20260514, 20260515, 20260516, 20260517]
CELLS = ["a", "b", "c"]


def load(run_dir, seed, cell):
    p = run_dir / f"seed{seed}_cell{cell}.json"
    if not p.exists():
        return None
    d = json.load(open(p))
    # find the bartz result key (may have label suffix)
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
            # accept rates per kind (mean_*_acc_per_step / ntree where applicable)
            rots.append(acc.get("main_mean_rotate_acc_per_step", 0) / 200.0)
            pcvs.append(acc.get("main_mean_perturb_cv_acc_per_step", 0) / 200.0)
        if not cov90s:
            continue
        print(f"{cell:<6} {np.mean(cov90s):>10.4f} {np.std(cov90s):>10.4f} {np.mean(widths):>12.4f} {np.mean(rots):>10.4f} {np.mean(pcvs):>10.4f}")


def delta_table():
    print("\n===== Δ_from_A comparison =====")
    print(f"{'cell':<6} {'Δ pre':>10} {'Δ post':>10} {'change':>10}")
    pre_a = np.mean([load(PRE_DIR, s, "a")["cov90"] for s in SEEDS if load(PRE_DIR, s, "a")])
    post_a = np.mean([load(POST_DIR, s, "a")["cov90"] for s in SEEDS if load(POST_DIR, s, "a")])
    for cell in CELLS:
        pre_v = [load(PRE_DIR, s, cell) for s in SEEDS]
        post_v = [load(POST_DIR, s, cell) for s in SEEDS]
        pre_mean = np.mean([r["cov90"] for r in pre_v if r])
        post_mean = np.mean([r["cov90"] for r in post_v if r])
        d_pre = pre_mean - pre_a
        d_post = post_mean - post_a
        print(f"{cell:<6} {d_pre:>+10.4f} {d_post:>+10.4f} {d_post - d_pre:>+10.4f}")
    print(f"\n  baseline pre cell A:  {pre_a:.4f}")
    print(f"  baseline post cell A: {post_a:.4f}")


summary(PRE_DIR,  "PRE-FIX  (pilot scale)")
summary(POST_DIR, "POST-FIX (pilot scale)")
delta_table()

"""Decompose coverage by channel and transformation step.

Loads a saved BCFDiagnosticData pickle and analyzes where in the
RPV CATE composition the interval calibration breaks down:

  probit tau_b → Phi() → p1-p0 → severity → RPV CATE

Usage:
  python scripts/diag_channel_coverage.py runs/diag_250k_es050_br005.pkl
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.table import Table
from scipy.stats import norm, spearmanr

from pytyche.v2.bcf_diagnostics import BCFDiagnosticData

console = Console(stderr=True)


def load_diag(path: Path) -> BCFDiagnosticData:
    with open(path, "rb") as f:
        diag = pickle.load(f)
    n, s = diag.rpv_cate_samples.shape
    console.print(f"Loaded: {path} ({n:,d} visitors, {s} samples)")
    return diag


def coverage(samples: np.ndarray, truth: np.ndarray, level: float) -> float:
    alpha = 1 - level
    lo = np.percentile(samples, 100 * alpha / 2, axis=1)
    hi = np.percentile(samples, 100 * (1 - alpha / 2), axis=1)
    return float(np.mean((truth >= lo) & (truth <= hi)))


def med_width(samples: np.ndarray, level: float) -> float:
    alpha = 1 - level
    lo = np.percentile(samples, 100 * alpha / 2, axis=1)
    hi = np.percentile(samples, 100 * (1 - alpha / 2), axis=1)
    return float(np.median(hi - lo))


def rho(est: np.ndarray, truth: np.ndarray) -> float:
    return float(spearmanr(est, truth).statistic)


def analyze(diag: BCFDiagnosticData) -> None:
    b0, b1 = -0.5, 0.5

    if diag.p0_samples is None or diag.p1_samples is None:
        print("Channel coverage analysis requires full posterior samples "
              "(not available in GPU summary mode).")
        return

    mu_b = diag.mu_binary_samples
    tau_b = diag.tau_binary_samples
    mu_c = diag.mu_cont_samples
    tau_c = diag.tau_cont_samples
    s2 = diag.sigma2_samples
    p0 = diag.p0_samples
    p1 = diag.p1_samples

    # --- True values ---
    true_p0 = diag.true_p0
    true_p1 = diag.true_p1
    true_m0 = diag.true_m0
    true_m1 = diag.true_m1

    # Probit-scale truth
    true_probit_p0 = norm.ppf(np.clip(true_p0, 1e-8, 1 - 1e-8))
    true_probit_p1 = norm.ppf(np.clip(true_p1, 1e-8, 1 - 1e-8))
    true_tau_probit = true_probit_p1 - true_probit_p0

    # Conversion difference
    true_dp = true_p1 - true_p0
    dp_samples = p1 - p0

    # Log-severity truth
    true_tau_log_sev = np.log(true_m1) - np.log(true_m0)

    # Severity on $ scale
    sev0 = np.exp(mu_c + b0 * tau_c + s2[np.newaxis, :] / 2.0)
    sev1 = np.exp(mu_c + b1 * tau_c + s2[np.newaxis, :] / 2.0)
    dsev = sev1 - sev0
    true_dsev = true_m1 - true_m0

    # RPV CATE
    rpv_cate = diag.rpv_cate_samples
    true_rpv_cate = diag.true_rpv_cate

    # === Table 1: Coverage decomposition ===
    levels = [0.50, 0.80, 0.90, 0.95]
    quantities = [
        ("tau_b (probit scale)", tau_b, true_tau_probit),
        ("p1-p0 (prob scale)", dp_samples, true_dp),
        ("tau_c (log-sev scale)", tau_c, true_tau_log_sev),
        ("m1-m0 ($ severity)", dsev, true_dsev),
        ("RPV CATE ($/visitor)", rpv_cate, true_rpv_cate),
    ]

    console.print("\n[bold]═══ Coverage by Transformation Step ═══[/]")
    t = Table(show_header=True, header_style="bold", border_style="dim", show_lines=True)
    t.add_column("Quantity", style="bold")
    for lev in levels:
        t.add_column(f"{lev:.0%}", justify="right")
    t.add_column("Width(95%)", justify="right")
    t.add_column("Rank ρ", justify="right")

    for name, samp, truth_arr in quantities:
        row = [name]
        for lev in levels:
            c = coverage(samp, truth_arr, lev)
            diff = abs(c - lev)
            style = "green" if diff <= 0.05 else ("yellow" if diff <= 0.10 else "red")
            row.append(f"[bold {style}]{c:.1%}[/bold {style}]")
        row.append(f"{med_width(samp, 0.95):.4f}")
        row.append(f"{rho(samp.mean(axis=1), truth_arr):.3f}")
        t.add_row(*row)
    console.print(t)

    # === Table 2: RPV CATE coverage by baseline conversion quintile ===
    console.print("\n[bold]═══ RPV CATE 95% Coverage by P(convert) Quintile ═══[/]")
    quintile_edges = np.percentile(true_p0, [20, 40, 60, 80])
    bins = np.digitize(true_p0, quintile_edges)
    q_labels = ["Q1 (low p)", "Q2", "Q3", "Q4", "Q5 (high p)"]

    t2 = Table(show_header=True, header_style="bold", border_style="dim")
    t2.add_column("Quintile", style="bold")
    t2.add_column("Mean p0", justify="right")
    t2.add_column("n", justify="right")
    t2.add_column("95% cov", justify="right")
    t2.add_column("Width", justify="right")
    t2.add_column("Rank ρ", justify="right")

    for qi in range(5):
        mask = bins == qi
        n_q = int(mask.sum())
        if n_q == 0:
            continue
        mp = float(true_p0[mask].mean())
        c = coverage(rpv_cate[mask], true_rpv_cate[mask], 0.95)
        w = med_width(rpv_cate[mask], 0.95)
        r = rho(rpv_cate[mask].mean(axis=1), true_rpv_cate[mask])
        style = "green" if c >= 0.90 else ("yellow" if c >= 0.80 else "red")
        t2.add_row(q_labels[qi], f"{mp:.3f}", f"{n_q:,d}",
                   f"[bold {style}]{c:.1%}[/bold {style}]", f"{w:.4f}", f"{r:.3f}")
    console.print(t2)

    # === Table 3: Per-channel coverage by conversion quintile ===
    console.print("\n[bold]═══ Per-Channel 95% Coverage by P(convert) Quintile ═══[/]")
    t3 = Table(show_header=True, header_style="bold", border_style="dim")
    t3.add_column("Quintile", style="bold")
    t3.add_column("tau_b (probit)", justify="right")
    t3.add_column("p1-p0 (prob)", justify="right")
    t3.add_column("tau_c (log-sev)", justify="right")
    t3.add_column("RPV CATE", justify="right")

    for qi in range(5):
        mask = bins == qi
        if mask.sum() == 0:
            continue
        row = [q_labels[qi]]
        for samp, truth_arr in [
            (tau_b, true_tau_probit),
            (dp_samples, true_dp),
            (tau_c, true_tau_log_sev),
            (rpv_cate, true_rpv_cate),
        ]:
            c = coverage(samp[mask], truth_arr[mask], 0.95)
            style = "green" if c >= 0.90 else ("yellow" if c >= 0.80 else "red")
            row.append(f"[bold {style}]{c:.1%}[/bold {style}]")
        t3.add_row(*row)
    console.print(t3)


def main():
    if len(sys.argv) < 2:
        console.print("[red]Usage: python scripts/diag_channel_coverage.py <path.pkl>[/red]")
        sys.exit(1)
    diag = load_diag(Path(sys.argv[1]))
    analyze(diag)


if __name__ == "__main__":
    main()

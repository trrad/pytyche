"""Generate test fits from 3 structurally distinct DGP templates.

For each (template, seed): build V2GeneratorConfig via the named TEMPLATE,
generate data, fit joint hurdle BCF, save rpv_cate_samples.npy + true_cate.npy
+ summary.json under runs/template_test_<sha>/<template>_<seed>/.

The downstream scale_kernel_layered evaluator can then point at this output
the same way it points at cal_sweep_v2_20260528_150251.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pytyche.generators.core import (  # noqa: E402
    compute_potential_outcomes,
    sample_features,
)
from pytyche.generators.scenarios import TEMPLATES  # noqa: E402

TEMPLATES_TO_RUN = ["clustered_realistic", "monotone_gradient", "sparse_benefit"]
SEEDS_PER_TEMPLATE = 5
FIXED_N_VISITORS = 250_000
FIXED_EFFECT_SCALE = 1.0
FIXED_BASELINE_RATE = 0.07
FIXED_HTE_SCALE = 0.5
FIXED_N_NUISANCE = 5
NUM_BURNIN = 100
NUM_MCMC = 200
NUM_GFR_SWEEPS = 5
NUM_CHAINS = 4


def _short_sha() -> str:
    out = subprocess.run(
        ["git", "-C", "/var/home/tim/projects/pytyche", "rev-parse", "--short=7", "HEAD"],
        capture_output=True, text=True, check=True,
    )
    return out.stdout.strip()


def run_one(template_name: str, seed: int, out_root: Path) -> dict:
    """Generate data, fit BCF, save artifacts. Return summary dict."""
    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.hurdle.model import _fit_joint_hurdle_bcf

    t0 = time.perf_counter()
    tmpl_fn = TEMPLATES[template_name]
    gen_config, _meta = tmpl_fn(
        metric_id="revenue_per_visitor",
        effect_scale=FIXED_EFFECT_SCALE,
        n_visitors=FIXED_N_VISITORS,
        n_nuisance=FIXED_N_NUISANCE,
        seed=seed,
        baseline_rate=FIXED_BASELINE_RATE,
        hte_scale=FIXED_HTE_SCALE,
    )

    rng = np.random.default_rng(seed + 1)
    features_df = sample_features(gen_config.feature_sampler, rng, FIXED_N_VISITORS)
    truth = compute_potential_outcomes(
        features_df, gen_config.metric_mode, gen_config.revenue_model,
    )
    if (truth.p0_values is None or truth.p1_values is None
            or truth.m0_values is None or truth.m1_values is None
            or truth.sigma0_values is None or truth.sigma1_values is None):
        raise RuntimeError(
            f"Template {template_name} produced truth with missing fields."
        )
    p0, p1 = truth.p0_values, truth.p1_values
    m0, m1 = truth.m0_values, truth.m1_values
    sigma0, sigma1 = truth.sigma0_values, truth.sigma1_values
    rpv0 = p0 * m0
    rpv1 = p1 * m1
    true_tau = rpv1 - rpv0

    features_df = features_df.drop(columns=["cluster_id"], errors="ignore")
    features_encoded = pd.get_dummies(features_df, drop_first=True)
    features_encoded = features_encoded.reindex(sorted(features_encoded.columns), axis=1)
    X = features_encoded.values.astype(float)

    Z = rng.integers(0, 2, size=len(X)).astype(float)
    p_convert = np.where(Z, p1, p0)
    converted = rng.random(len(Z)) < p_convert
    m_z = np.where(Z, m1, m0)
    sigma_z = np.where(Z, sigma1, sigma0)
    log_mu = np.log(m_z) - sigma_z**2 / 2
    severity = np.exp(rng.normal(log_mu, sigma_z))
    Y_rev = np.where(converted, severity, 0.0)

    data_gen_time = time.perf_counter() - t0
    print(f"  [{template_name} seed={seed}] data gen {data_gen_time:.1f}s "
          f"n={FIXED_N_VISITORS:,d} conv={converted.mean():.1%}", flush=True)

    pi = np.full(len(X), 0.5)
    gpu_config = GPUBCFConfig(
        num_burnin=NUM_BURNIN,
        num_mcmc=NUM_MCMC,
        num_gfr_sweeps=NUM_GFR_SWEEPS,
        num_chains=NUM_CHAINS,
    )

    result = _fit_joint_hurdle_bcf(X, Z, Y_rev, pi, gpu_config)
    fit_time = time.perf_counter() - t0 - data_gen_time

    # Save artifacts. Mirror calibration_sweep_v2's layout so the existing
    # scale_kernel_layered evaluator can consume this dir.
    cfg_dir = out_root / f"{template_name}_{seed:04d}"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    np.save(cfg_dir / "rpv_cate_samples.npy", np.asarray(result.rpv_cate_samples))
    np.save(cfg_dir / "true_cate.npy", true_tau)

    summary = {
        "config_id": f"{template_name}_{seed:04d}",
        "template": template_name,
        "seed": seed,
        "n_visitors": FIXED_N_VISITORS,
        "effect_scale": FIXED_EFFECT_SCALE,
        "baseline_rate": FIXED_BASELINE_RATE,
        "hte_scale": FIXED_HTE_SCALE,
        "n_nuisance": FIXED_N_NUISANCE,
        "data_gen_seconds": round(data_gen_time, 2),
        "fit_seconds": round(fit_time, 2),
        "conv_rate": float(converted.mean()),
    }
    (cfg_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"  [{template_name} seed={seed}] fit {fit_time:.1f}s "
          f"true_tau range=[{true_tau.min():.4f}, {true_tau.max():.4f}]", flush=True)
    return summary


def main() -> None:
    sha = _short_sha()
    out_root = Path("/var/home/tim/projects/pytyche/runs") / f"template_test_{sha}"
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"output: {out_root}")
    print(f"templates: {TEMPLATES_TO_RUN}")
    print(f"seeds/template: {SEEDS_PER_TEMPLATE} (offset 100000)")
    print()

    summaries: list[dict] = []
    t_sweep = time.perf_counter()
    for template_name in TEMPLATES_TO_RUN:
        for s_idx in range(SEEDS_PER_TEMPLATE):
            seed = 100000 + s_idx
            try:
                summary = run_one(template_name, seed, out_root)
                summaries.append(summary)
            except Exception as e:  # noqa: BLE001
                print(f"  [{template_name} seed={seed}] FAILED: {e}", flush=True)
                cfg_dir = out_root / f"{template_name}_{seed:04d}"
                cfg_dir.mkdir(parents=True, exist_ok=True)
                (cfg_dir / "error.json").write_text(
                    json.dumps({"error": str(e), "template": template_name,
                                "seed": seed}, indent=2) + "\n"
                )

    df = pd.DataFrame(summaries)
    df.to_csv(out_root / "aggregate.csv", index=False)
    print()
    print(f"Sweep complete: {len(summaries)} ok in {(time.perf_counter() - t_sweep)/60:.1f} min")
    print(f"Wrote {out_root / 'aggregate.csv'}")


if __name__ == "__main__":
    main()

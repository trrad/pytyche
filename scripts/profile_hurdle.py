"""Profile HurdleBCFModel iteration breakdown with py-spy.

Usage:
  py-spy record -o profile.svg --native -- python scripts/profile_hurdle.py
  py-spy record -o profile.json --format speedscope --native -- python scripts/profile_hurdle.py
"""
import numpy as np
from pytyche.v2.generate_core import compute_potential_outcomes, sample_features
from pytyche.v2.generate_scenarios import TEMPLATES
from stochtree.hurdle_bcf import HurdleBCFModel

N = 50_000
NUM_GFR = 5
NUM_MCMC = 50

# --- Generate data ---
gen_config, _ = TEMPLATES["clustered_realistic"](
    metric_id="revenue_per_visitor",
    effect_scale=0.50, baseline_rate=0.05,
    hte_scale=1.0, seed=42, n_visitors=N,
    n_nuisance=15, n_correlated=20,
)
rng = np.random.default_rng(43)
features_df = sample_features(gen_config.feature_sampler, rng, N)
truth = compute_potential_outcomes(
    features_df, gen_config.metric_mode, gen_config.revenue_model,
)
import pandas as pd
features_df = features_df.drop(columns=["cluster_id"], errors="ignore")
features_encoded = pd.get_dummies(features_df, drop_first=True)
features_encoded = features_encoded.reindex(sorted(features_encoded.columns), axis=1)
X = features_encoded.values.astype(float)
Z = rng.integers(0, 2, size=N).astype(float)
p_convert = np.where(Z, truth.p1_values, truth.p0_values)
converted = rng.random(N) < p_convert
m_z = np.where(Z, truth.m1_values, truth.m0_values)
sigma_z = np.where(Z, truth.sigma1_values, truth.sigma0_values)
log_mu = np.log(m_z) - sigma_z**2 / 2
severity = np.exp(rng.normal(log_mu, sigma_z))
Y = np.where(converted, severity, 0.0)
pi = np.full(N, 0.5)

print(f"Data: n={N}, p={X.shape[1]}, conv={converted.mean():.1%}")

# --- Profile: single chain, GFR + MCMC ---
model = HurdleBCFModel()
model.sample_gfr(
    X, Z, Y, pi_train=pi,
    num_trees_mu=200, num_trees_tau=50,
    num_gfr=NUM_GFR, expected_mcmc=NUM_MCMC,
    random_seed=123,
)
print(f"GFR done ({NUM_GFR} iters)")

def progress(cur, total, sigma2):
    if cur % 10 == 0:
        print(f"  MCMC {cur}/{total} σ²={sigma2:.4f}")

model.run_mcmc(NUM_MCMC, on_progress=progress, progress_every=10)
print(f"MCMC done ({NUM_MCMC} iters)")

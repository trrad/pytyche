"""
HurdleLogNormal model for revenue-per-visitor experiments.

fit_revenue(data, comparison_method, prior, **sample_kwargs) -> InferenceData

Builds a PyMC model with per-variant hurdle log-normal likelihoods,
in-model deterministics for severity (E[revenue | converted]), RPV
(revenue per visitor), and comparison deterministics for relative
uplift, expected loss, and frequency/severity decomposition.
"""

from __future__ import annotations

from typing import Any

import arviz as az
import pymc as pm
import pytensor.tensor as pt

from pytyche.contracts import ExperimentData, RevenuePrior


def fit_revenue(
    data: ExperimentData,
    comparison_method: str = "compare_to_control",
    prior: RevenuePrior | None = None,
    **sample_kwargs: Any,
) -> az.InferenceData:
    """Fit a HurdleLogNormal model to per-visitor revenue data.

    Args:
        data: Experiment data with per-variant visitor DataFrames containing
            a ``revenue`` column (0.0 for non-converters).
        comparison_method: How to compare variants. One of:
            - ``"compare_to_control"``: compare each non-control variant to
              the first variant (assumed to be control).
            - ``"best_of_rest"``: compare each variant to the best of all
              other variants.
        prior: Prior distribution parameters. Defaults to
            ``RevenuePrior(psi_a=1, psi_b=1, mu_mean=3.0, mu_sd=2.0, sigma_sd=1.5)``.
        **sample_kwargs: Passed to ``pm.sample()``. Useful overrides:
            draws, tune, cores, random_seed.

    Returns:
        ArviZ InferenceData with posterior samples including per-variant
        parameters and comparison deterministics.

    Raises:
        ValueError: If *comparison_method* is not recognised.
        ValueError: If *data.variants* is empty.
    """
    if comparison_method not in ("compare_to_control", "best_of_rest"):
        raise ValueError(
            f"Unknown comparison_method {comparison_method!r}. "
            f"Expected 'compare_to_control' or 'best_of_rest'."
        )

    if not data.variants:
        raise ValueError("ExperimentData must have at least one variant.")

    if prior is None:
        prior = RevenuePrior(psi_a=1, psi_b=1, mu_mean=3.0, mu_sd=2.0, sigma_sd=1.5)

    # Default sampling parameters
    defaults: dict[str, Any] = {
        "draws": 1000,
        "tune": 500,
        "cores": 1,
        "random_seed": 42,
    }
    defaults.update(sample_kwargs)

    with pm.Model():
        # Per-variant priors, likelihoods, and derived quantities
        psi_vars: dict[str, pm.Distribution] = {}
        severity_vars: dict[str, pm.Distribution] = {}
        rpv_vars: dict[str, pm.Distribution] = {}

        for variant in data.variants:
            name = variant.name
            revenue_array = variant.visitors["revenue"].values

            # Priors
            psi = pm.Beta(f"psi_{name}", alpha=prior.psi_a, beta=prior.psi_b)
            mu = pm.Normal(f"mu_{name}", mu=prior.mu_mean, sigma=prior.mu_sd)
            sigma = pm.HalfNormal(f"sigma_{name}", sigma=prior.sigma_sd)

            # Likelihood
            pm.HurdleLogNormal(
                f"y_{name}",
                psi=psi,
                mu=mu,
                sigma=sigma,
                observed=revenue_array,
            )

            # Derived deterministics
            severity = pm.Deterministic(
                f"severity_{name}", pt.exp(mu + sigma**2 / 2)
            )
            rpv = pm.Deterministic(f"rpv_{name}", psi * severity)

            psi_vars[name] = psi
            severity_vars[name] = severity
            rpv_vars[name] = rpv

        # Comparison deterministics
        variant_names = list(rpv_vars.keys())

        if len(variant_names) >= 2:
            if comparison_method == "compare_to_control":
                _add_compare_to_control(
                    psi_vars, severity_vars, rpv_vars, variant_names
                )
            else:
                _add_best_of_rest(rpv_vars, variant_names)

        idata = pm.sample(**defaults)

    return idata


def _add_compare_to_control(
    psi_vars: dict[str, pm.Distribution],
    severity_vars: dict[str, pm.Distribution],
    rpv_vars: dict[str, pm.Distribution],
    variant_names: list[str],
) -> None:
    """Add deterministics comparing each non-control variant to control.

    Control is the first variant in the list.
    """
    control_name = variant_names[0]
    rpv_control = rpv_vars[control_name]
    psi_control = psi_vars[control_name]
    severity_control = severity_vars[control_name]

    for name in variant_names[1:]:
        rpv_treat = rpv_vars[name]
        psi_treat = psi_vars[name]
        severity_treat = severity_vars[name]

        # Relative uplift on RPV
        pm.Deterministic(
            f"reluplift_{name}_vs_{control_name}",
            (rpv_treat - rpv_control) / rpv_control,
        )

        # Frequency effect: relative lift in conversion rate
        pm.Deterministic(
            f"frequency_effect_{name}_vs_{control_name}",
            (psi_treat - psi_control) / psi_control,
        )

        # Severity effect: relative lift in AOV (E[revenue | converted])
        pm.Deterministic(
            f"severity_effect_{name}_vs_{control_name}",
            (severity_treat - severity_control) / severity_control,
        )

    # Expected loss for each variant
    for name in variant_names:
        rpv_self = rpv_vars[name]
        others = [rpv_vars[n] for n in variant_names if n != name]
        rpv_best_other = others[0]
        for other in others[1:]:
            rpv_best_other = pm.math.maximum(rpv_best_other, other)
        pm.Deterministic(
            f"expected_loss_{name}",
            pm.math.maximum(rpv_best_other - rpv_self, 0),
        )


def _add_best_of_rest(
    rpv_vars: dict[str, pm.Distribution],
    variant_names: list[str],
) -> None:
    """Add deterministics comparing each variant to the best of all others."""
    for name in variant_names:
        rpv_self = rpv_vars[name]
        others = [rpv_vars[n] for n in variant_names if n != name]
        rpv_best_other = others[0]
        for other in others[1:]:
            rpv_best_other = pm.math.maximum(rpv_best_other, other)

        # Relative uplift: (rpv_self - rpv_best_other) / rpv_best_other
        pm.Deterministic(
            f"reluplift_{name}_vs_best_of_rest",
            (rpv_self - rpv_best_other) / rpv_best_other,
        )

        # Expected loss of choosing this variant
        pm.Deterministic(
            f"expected_loss_{name}",
            pm.math.maximum(rpv_best_other - rpv_self, 0),
        )

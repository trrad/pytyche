"""
Beta-Binomial model for binary conversion rate experiments.

fit_binary(data, comparison_method, prior, **sample_kwargs) -> InferenceData

Builds a PyMC model with per-variant Beta priors on conversion rates,
Binomial likelihoods, and in-model deterministics for relative uplift
and expected loss across variant pairs.
"""

from __future__ import annotations

from typing import Any

import arviz as az
import pymc as pm

from pytyche.contracts import BetaPrior, ExperimentData


def fit_binary(
    data: ExperimentData,
    comparison_method: str = "compare_to_control",
    prior: BetaPrior | None = None,
    **sample_kwargs: Any,
) -> az.InferenceData:
    """Fit a Beta-Binomial model to binary conversion data.

    Args:
        data: Experiment data with per-variant visitor counts and conversions.
        comparison_method: How to compare variants. One of:
            - ``"compare_to_control"``: compare each non-control variant to
              the first variant (assumed to be control).
            - ``"best_of_rest"``: compare each variant to the best of all
              other variants.
        prior: Beta prior for each variant's conversion rate.
            Defaults to ``BetaPrior(a=1, b=1)`` (uniform).
        **sample_kwargs: Passed to ``pm.sample()``. Useful overrides:
            draws, tune, cores, random_seed.

    Returns:
        ArviZ InferenceData with posterior samples including per-variant
        ``p_<name>`` parameters and comparison deterministics.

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
        prior = BetaPrior(a=1, b=1)

    # Default sampling parameters
    defaults: dict[str, Any] = {
        "draws": 1000,
        "tune": 500,
        "cores": 1,
        "random_seed": 42,
    }
    defaults.update(sample_kwargs)

    with pm.Model() as model:
        # Per-variant priors and likelihoods
        p_vars: dict[str, pm.Distribution] = {}
        for variant in data.variants:
            p = pm.Beta(
                f"p_{variant.name}",
                alpha=prior.a,
                beta=prior.b,
            )
            pm.Binomial(
                f"y_{variant.name}",
                n=variant.n_visitors,
                p=p,
                observed=variant.n_conversions,
            )
            p_vars[variant.name] = p

        # Comparison deterministics
        variant_names = list(p_vars.keys())

        if len(variant_names) >= 2:
            if comparison_method == "compare_to_control":
                _add_compare_to_control(p_vars, variant_names)
            else:
                _add_best_of_rest(p_vars, variant_names)

        idata = pm.sample(**defaults)

    return idata


def _add_compare_to_control(
    p_vars: dict[str, pm.Distribution],
    variant_names: list[str],
) -> None:
    """Add deterministics comparing each non-control variant to control.

    Control is the first variant in the list.
    """
    control_name = variant_names[0]
    p_control = p_vars[control_name]

    for name in variant_names[1:]:
        p_treat = p_vars[name]

        # Relative uplift: (p_treat - p_control) / p_control
        pm.Deterministic(
            f"reluplift_{name}_vs_{control_name}",
            (p_treat - p_control) / p_control,
        )

    # Expected loss for each variant
    for name in variant_names:
        p_self = p_vars[name]
        others = [p_vars[n] for n in variant_names if n != name]
        p_best_other = others[0]
        for other in others[1:]:
            p_best_other = pm.math.maximum(p_best_other, other)
        pm.Deterministic(
            f"expected_loss_{name}",
            pm.math.maximum(p_best_other - p_self, 0),
        )


def _add_best_of_rest(
    p_vars: dict[str, pm.Distribution],
    variant_names: list[str],
) -> None:
    """Add deterministics comparing each variant to the best of all others."""
    for name in variant_names:
        p_self = p_vars[name]
        others = [p_vars[n] for n in variant_names if n != name]
        p_best_other = others[0]
        for other in others[1:]:
            p_best_other = pm.math.maximum(p_best_other, other)

        # Relative uplift: (p_self - p_best_other) / p_best_other
        pm.Deterministic(
            f"reluplift_{name}_vs_best_of_rest",
            (p_self - p_best_other) / p_best_other,
        )

        # Expected loss of choosing this variant
        pm.Deterministic(
            f"expected_loss_{name}",
            pm.math.maximum(p_best_other - p_self, 0),
        )
